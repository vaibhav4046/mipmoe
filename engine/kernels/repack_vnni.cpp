// Repack of IQ2_XXS weights into a GEMV-friendly layout plus AVX-VNNI/AVX2
// int8 GEMV kernels.
//
// Repacked layout (one row = K/256 blocks of 102 bytes, row stride padded to 64):
//   each 256-value block:
//     [ 0..63]  2-bit magnitude codes, 4 values per byte, natural value order
//               (value t in byte t/4, bits 2*(t%4))
//     [64..95]  sign bits (bit set = negative, value t in byte t/8, bit t%8)
//     [96..97]  fp16 block scale d
//     [98..101] eight 4-bit sub-scales, low nibble first
//   The IQ2_XXS grid uses only the byte magnitudes {8, 25, 43}; the repack maps
//   them to codes 0..2 (VnniMatrix::mags) and the kernels build 16-entry
//   vpshufb LUTs from that mapping. The scale of a 32-value group is
//   d * (0.5 + sub) * 0.25, exactly as in ggml.
//
// The kernels walk a row in 128-value chunks: the 2-bit codes are split into
// four stride-4 byte planes, expanded through the LUT and consumed by
// vpdpbusd (VNNI) or vpmaddubsw + vpmaddwd (AVX2). Sign bits become byte masks
// with one vpshufb + and + cmpeq per plane. Activations are permuted once per
// token into the same stride-4 order.

#include "repack_vnni.h"

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include <algorithm>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "ggml.h"

namespace apex {
namespace {

constexpr int kBlk = 256;           // values per IQ2_XXS block
constexpr int kSub = 32;            // values per scale group
constexpr int kSubs = kBlk / kSub;  // scale groups per block
constexpr int kBlockBytes = 102;    // repacked bytes per 256 values

#if defined(_MSC_VER)
#define APEX_FORCEINLINE __forceinline
#else
#define APEX_FORCEINLINE inline __attribute__((always_inline))
#endif

// One row kernel uses AVX-VNNI in a file that is built for AVX2; vnni_cpu_supported() decides at run time. MSVC needs no mark.
#if defined(__GNUC__) || defined(__clang__)
#define APEX_TARGET_AVXVNNI __attribute__((target("avxvnni")))
#else
#define APEX_TARGET_AVXVNNI
#endif

APEX_FORCEINLINE float fp16_to_fp32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t o;
    if (e == 0) {
        if (m == 0) {
            o = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++shift;
            }
            o = s | ((uint32_t)(127 - 15 - shift) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        o = s | 0x7F800000u | (m << 13);
    } else {
        o = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &o, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Per-token activation preparation
// ---------------------------------------------------------------------------

struct XPrep {
    std::vector<int8_t> xp;    // K, stride-4 order: xp[c*128 + p*32 + i] = xq[c*128 + 4i + p]
    std::vector<float> xs;     // K/32, activation scale per 32 values
    std::vector<int32_t> corr; // K/16, 64 * block sum of xq per lane (VNNI bias)
};

void prep_x(const int8_t* xq, const float* xs, int K, XPrep& o) {
    const int nchunk = K / 128;
    o.xp.resize(K);
    for (int c = 0; c < nchunk; ++c) {
        for (int p = 0; p < 4; ++p) {
            for (int i = 0; i < 32; ++i) {
                o.xp[c * 128 + p * 32 + i] = xq[c * 128 + 4 * i + p];
            }
        }
    }
    o.xs.assign(xs, xs + K / 32);
    o.corr.resize(2 * (K / 32));
    for (int b = 0; b < K / 32; ++b) {
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) s += xq[b * 32 + j];
        // 128 * sum(x) per 32-value block, split over the two accumulator lanes
        // that cover the block.
        o.corr[2 * b] = 64 * s;
        o.corr[2 * b + 1] = 64 * s;
    }
}

// ---------------------------------------------------------------------------
// Kernel constants
// ---------------------------------------------------------------------------

struct Ctx {
    __m256i lut_signed;    // code -> signed magnitude
    __m256i lut_unsigned;  // code -> magnitude
    
    __m256i sign_idx;    // 0,0,1,1,...,15,15
    __m256i bitmask[4];  // per plane: [1<<p, 1<<(p+4)] alternating
    __m256i idx0011, idx2233;                    // VNNI scale duplication
};

Ctx make_ctx(const VnniMatrix& w) {
    Ctx c;
    // vpshufb indexes the 16-byte table of each 128-bit lane, so both lanes
    // must hold the same LUT.
    alignas(32) int8_t ls[32] = {0};
    alignas(32) uint8_t lb[32] = {0};
    for (int i = 0; i < w.n_values && i < 3; ++i) {
        ls[i] = (int8_t)w.mags[i];
        ls[4 + i] = (int8_t)-w.mags[i];
        lb[i] = w.mags[i];
        lb[4 + i] = (uint8_t)(128 - (int)w.mags[i]);
    }
    for (int i = 0; i < 16; ++i) {
        ls[16 + i] = ls[i];
        lb[16 + i] = lb[i];
    }
    c.lut_signed = _mm256_load_si256((const __m256i*)ls);

    c.lut_unsigned = _mm256_load_si256((const __m256i*)lb);
    alignas(32) uint8_t si[32];
    for (int i = 0; i < 32; ++i) si[i] = (uint8_t)(i / 2);
    c.sign_idx = _mm256_load_si256((const __m256i*)si);
    for (int p = 0; p < 4; ++p) {
        alignas(32) uint8_t bm[32];
        for (int i = 0; i < 32; ++i) bm[i] = (uint8_t)((i & 1) ? (0x10 << p) : (1 << p));
        c.bitmask[p] = _mm256_load_si256((const __m256i*)bm);
    }
    c.idx0011 = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    c.idx2233 = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
    return c;
}

// 8 floats: d * 0.25 * (0.5 + sub_i) * xs_i
APEX_FORCEINLINE __m256 block_scales(const uint8_t* p, const float* xs8) {
    uint16_t d16;
    std::memcpy(&d16, p + 96, 2);
    const float d = fp16_to_fp32(d16);
    uint32_t sub;
    std::memcpy(&sub, p + 98, 4);
    const __m128i s4 = _mm_cvtsi32_si128((int)sub);
    const __m128i lo = _mm_and_si128(s4, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(s4, 4), _mm_set1_epi8(0x0F));
    const __m128i nib = _mm_unpacklo_epi8(lo, hi);
    const __m256i subi = _mm256_cvtepu8_epi32(nib);
    __m256 t = _mm256_add_ps(_mm256_cvtepi32_ps(subi), _mm256_set1_ps(0.5f));
    t = _mm256_mul_ps(t, _mm256_set1_ps(d * 0.25f));
    return _mm256_mul_ps(t, _mm256_loadu_ps(xs8));
}

APEX_FORCEINLINE float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ---------------------------------------------------------------------------
// Row kernels
// ---------------------------------------------------------------------------

APEX_TARGET_AVXVNNI float gemv_row_vnni(const uint8_t* row, int nblk, const Ctx& c, const XPrep& x) {
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i cones = _mm256_set1_epi8(1);
    const __m256i c80 = _mm256_set1_epi8((char)0x80);
    __m256 accf = _mm256_setzero_ps();
    const int8_t* xp = x.xp.data();
    const int32_t* corr = x.corr.data();
    const float* xs = x.xs.data();

    for (int b = 0; b < nblk; ++b) {
        const uint8_t* p = row + (size_t)b * kBlockBytes;
        const __m256 s = block_scales(p, xs + 8 * b);
        for (int cc = 0; cc < 2; ++cc) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(p + 32 * cc));
            const __m256i sb =
                _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(p + 64 + 16 * cc)));
            const int8_t* xq = xp + 128 * (2 * b + cc);
            __m256i acc = _mm256_setzero_si256();
#define VNNI_PASS(SHIFT, XP)                                                                  \
    {                                                                                         \
        const __m256i ap = _mm256_and_si256(_mm256_srli_epi16(v, SHIFT), c3);                  \
        __m256i m = _mm256_shuffle_epi8(c.lut_signed, ap);                                     \
        const __m256i sv = _mm256_shuffle_epi8(sb, c.sign_idx);                                \
        const __m256i sm = _mm256_cmpeq_epi8(_mm256_and_si256(sv, c.bitmask[SHIFT / 2]),        \
                                            c.bitmask[SHIFT / 2]);                             \
        m = _mm256_sign_epi8(m, _mm256_or_si256(sm, cones));                                                           \
        m = _mm256_xor_si256(m, c80);                                                          \
        acc = _mm256_dpbusd_epi32(acc, m, _mm256_loadu_si256((const __m256i*)(xq + XP)));       \
    }
            VNNI_PASS(0, 0)
            VNNI_PASS(2, 32)
            VNNI_PASS(4, 64)
            VNNI_PASS(6, 96)
#undef VNNI_PASS
            acc = _mm256_sub_epi32(acc, _mm256_loadu_si256((const __m256i*)(corr + 16 * b + 8 * cc)));
            const __m256 sv = _mm256_permutevar8x32_ps(s, cc ? c.idx2233 : c.idx0011);
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), sv, accf);
        }
    }
    return hsum(accf);
}

float gemv_row_avx2(const uint8_t* row, int nblk, const Ctx& c, const XPrep& x) {
    const __m256i c3 = _mm256_set1_epi8(3);
    const __m256i cones = _mm256_set1_epi8(1);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 accf = _mm256_setzero_ps();
    const int8_t* xp = x.xp.data();
    const float* xs = x.xs.data();

    for (int b = 0; b < nblk; ++b) {
        const uint8_t* p = row + (size_t)b * kBlockBytes;
        const __m256 s = block_scales(p, xs + 8 * b);
        for (int cc = 0; cc < 2; ++cc) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(p + 32 * cc));
            const __m256i sb =
                _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(p + 64 + 16 * cc)));
            const int8_t* xq = xp + 128 * (2 * b + cc);
            const __m256i sv = _mm256_shuffle_epi8(sb, c.sign_idx);
            __m256i t0, t1, t2, t3;
            // Magnitudes are unsigned (<= 43) so vpmaddubsw takes them as the
            // u8 operand; the sign is applied to the activation instead.
#define AVX2_PASS(SHIFT, XP, T)                                                               \
    {                                                                                         \
        const __m256i ap = _mm256_and_si256(_mm256_srli_epi16(v, SHIFT), c3);                  \
        const __m256i m = _mm256_shuffle_epi8(c.lut_unsigned, ap);                             \
        const __m256i sm = _mm256_cmpeq_epi8(_mm256_and_si256(sv, c.bitmask[SHIFT / 2]),        \
                                            c.bitmask[SHIFT / 2]);                             \
        const __m256i xv = _mm256_sign_epi8(                                                   \
            _mm256_loadu_si256((const __m256i*)(xq + XP)), _mm256_or_si256(sm, cones));         \
        T = _mm256_maddubs_epi16(m, xv);                                                       \
    }
            AVX2_PASS(0, 0, t0)
            AVX2_PASS(2, 32, t1)
            AVX2_PASS(4, 64, t2)
            AVX2_PASS(6, 96, t3)
#undef AVX2_PASS
            __m256i acc = _mm256_madd_epi16(_mm256_add_epi16(t0, t1), ones);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_add_epi16(t2, t3), ones));
            const __m256 svf = _mm256_permutevar8x32_ps(s, cc ? c.idx2233 : c.idx0011);
            accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), svf, accf);
        }
    }
    return hsum(accf);
}

// ---------------------------------------------------------------------------
// Worker pool
// ---------------------------------------------------------------------------

// Pin one of our own worker threads to a logical CPU. Failures are ignored:
// if the process is restricted to a CPU subset the affinity is left unchanged.
void pin_worker(int cpu) {
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << (cpu & 63));
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu;
#endif
}

class Pool {
public:
    explicit Pool(int n) : n_(n) {
        for (int i = 1; i < n_; ++i) {
            workers_.emplace_back([this, i] {
                pin_worker(i);
                loop(i);
            });
        }
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) t.join();
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    void run(const std::function<void(int)>& f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = f;
            active_ = n_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();
        // The caller works too; pin it to CPU 0 for the call so the n threads
        // map one-to-one onto CPUs 0..n-1, then restore.
#if defined(_WIN32)
        const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1);
#elif defined(__linux__)
        cpu_set_t old_set, new_set;
        const bool have_old = pthread_getaffinity_np(pthread_self(), sizeof(old_set), &old_set) == 0;
        CPU_ZERO(&new_set);
        CPU_SET(0, &new_set);
        pthread_setaffinity_np(pthread_self(), sizeof(new_set), &new_set);
#endif
        f(0);
#if defined(_WIN32)
        if (prev) SetThreadAffinityMask(GetCurrentThread(), prev);
#elif defined(__linux__)
        if (have_old) pthread_setaffinity_np(pthread_self(), sizeof(old_set), &old_set);
#endif
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return active_ == 0; });
    }

private:
    void loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int)> f;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                f = job_;
            }
            f(id);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_ == 0) cv_done_.notify_one();
            }
        }
    }

    int n_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_, cv_done_;
    std::function<void(int)> job_;
    uint64_t gen_ = 0;
    int active_ = 0;
    bool stop_ = false;
};

std::mutex g_pool_mu;
std::unique_ptr<Pool> g_pool;
int g_pool_n = 0;

void parallel_rows(int nthreads, int M, const std::function<void(int, int)>& fn) {
    if (nthreads <= 1 || M < 64) {
        fn(0, M);
        return;
    }
    std::lock_guard<std::mutex> lk(g_pool_mu);
    if (!g_pool || g_pool_n != nthreads) {
        g_pool.reset(new Pool(nthreads));
        g_pool_n = nthreads;
    }
    // Dynamic row chunks: the CPU mixes P and E cores, so a static split
    // would make the slowest core the tail.
    std::atomic<int> next(0);
    const int chunk = 16;
    g_pool->run([&](int) {
        for (;;) {
            const int r0 = next.fetch_add(chunk, std::memory_order_relaxed);
            if (r0 >= M) break;
            fn(r0, std::min(r0 + chunk, M));
        }
    });
}

// ---------------------------------------------------------------------------
// GEMV drivers
// ---------------------------------------------------------------------------

template <bool VNNI>
void gemv_impl(const VnniMatrix& w, int row0, int row1, const int8_t* xq, const float* xs, float* y, int nthreads) {
    if (w.M <= 0 || w.K <= 0 || (w.K % kBlk) != 0) return;
    row0 = std::max(row0, 0);
    row1 = std::min(row1, w.M);
    if (row1 <= row0) return;
    XPrep x;
    prep_x(xq, xs, w.K, x);
    const Ctx c = make_ctx(w);
    const int nblk = w.K / kBlk;
    parallel_rows(nthreads, row1 - row0, [&](int a0, int a1) {
        for (int a = a0; a < a1; ++a) {
            const int r = row0 + a;
            // Stream two rows ahead into L1/L2: the kernel is DRAM-latency
            // bound with many worker streams otherwise.
            if (r + 2 < row1) {
                const uint8_t* pf = w.data.data() + (size_t)(r + 2) * w.stride;
                for (int off = 0; off < w.stride; off += 64) {
                    _mm_prefetch((const char*)pf + off, _MM_HINT_T0);
                }
            }
            const uint8_t* row = w.data.data() + (size_t)r * w.stride;
            y[a] = VNNI ? gemv_row_vnni(row, nblk, c, x) : gemv_row_avx2(row, nblk, c, x);
        }
    });
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

static void read_cpuid(int regs[4], int leaf, int subleaf) {
#if defined(_MSC_VER)
    __cpuidex(regs, leaf, subleaf);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

bool vnni_cpu_supported() {
    int regs[4] = {0, 0, 0, 0};
    read_cpuid(regs, 0, 0);
    if (regs[0] < 7) return false;
    read_cpuid(regs, 7, 0);
    const bool avx512_vnni = (regs[2] & (1 << 11)) != 0;
    const bool avx512_vl = (regs[1] & (1u << 31)) != 0;
    if (regs[0] < 1) return false;  // no leaf 7 subleaf 1
    read_cpuid(regs, 7, 1);
    // EAX bit 4: AVX-VNNI (VEX vpdpbusd). This is NOT leaf 7.0 ECX bit 4:
    // on an i5-12450HX the VEX instruction executes while that bit reads 0,
    // and ggml's cpu-feats checks f_7_1_eax[4] as well.
    const bool avx_vnni = (regs[0] & (1 << 4)) != 0;
#if defined(_MSC_VER)
    // MSVC compiles _mm256_dpbusd_epi32 to EVEX.vpdpbusd under every /arch
    // flag (verified on this host), and EVEX needs AVX512_VNNI + AVX512VL
    // plus OS ZMM/opmask state. Executing the VEX form under SEH succeeded
    // on this CPU while the EVEX form faulted with 0xC000001D, so gate on
    // what the compiled kernel actually executes.
    int r1[4] = {0, 0, 0, 0};
    read_cpuid(r1, 1, 0);
    const bool osxsave = ((r1[2] >> 27) & 1) != 0;
    const unsigned long long xcr0 = osxsave ? _xgetbv(0) : 0;
    return avx_vnni && avx512_vnni && avx512_vl && (xcr0 & 0xE6) == 0xE6;
#else
    // GCC/Clang with -mavxvnni emit the VEX form, which AVX-VNNI alone covers.
    return avx_vnni;
#endif
}

bool vnni_repack(VnniMatrix& out, const void* iq2, int M, int K) {
    if (!iq2 || M <= 0 || K <= 0 || (K % kBlk) != 0) return false;
    const int nblk = K / kBlk;
    out.M = M;
    out.K = K;
    out.stride = (nblk * kBlockBytes + 63) & ~63;
    out.data.assign((size_t)M * (size_t)out.stride, 0);

    const ggml_type_traits* tt = ggml_get_type_traits(GGML_TYPE_IQ2_XXS);
    if (!tt || !tt->to_float) return false;

    const uint8_t* src = (const uint8_t*)iq2;
    const size_t src_row = (size_t)nblk * 66;

    // The IQ2_XXS grid only contains these magnitudes; map them to codes 0..2.
    static const uint8_t kMags[3] = {8, 25, 43};
    uint8_t code_of_mag[256];
    std::memset(code_of_mag, 0xFF, sizeof(code_of_mag));
    for (int i = 0; i < 3; ++i) {
        code_of_mag[kMags[i]] = (uint8_t)i;
        out.mags[i] = kMags[i];
    }
    out.n_values = 3;

    std::vector<float> ytmp(kBlk);
    for (int r = 0; r < M; ++r) {
        uint8_t* dst = out.data.data() + (size_t)r * out.stride;
        const uint8_t* srow = src + (size_t)r * src_row;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* sblk = srow + (size_t)b * 66;
            uint8_t* dblk = dst + (size_t)b * kBlockBytes;
            uint16_t d16;
            std::memcpy(&d16, sblk, 2);
            const float d = fp16_to_fp32(d16);
            const uint16_t* qs = (const uint16_t*)(sblk + 2);
            tt->to_float(sblk, ytmp.data(), kBlk);
            for (int g = 0; g < kSubs; ++g) {
                const uint32_t sub = qs[4 * g + 3] >> 12;
                const float db = d * (0.5f + (float)sub) * 0.25f;
                dblk[98 + g / 2] |= (uint8_t)((g & 1) ? (sub << 4) : sub);
                for (int j = 0; j < kSub; ++j) {
                    const int t = g * kSub + j;
                    const float yv = ytmp[t];
                    int m = 0;
                    int neg = 0;
                    if (db != 0.0f) {
                        m = (int)lrintf(fabsf(yv) / db);
                        neg = yv < 0.0f;
                        if (m < 0 || m > 255 || fabsf(yv) != db * (float)m) return false;
                    }
                    const uint8_t code = code_of_mag[m];
                    if (code == 0xFF) return false;
                    dblk[t / 4] |= (uint8_t)(code << (2 * (t % 4)));
                    if (neg) dblk[64 + t / 8] |= (uint8_t)(1u << (t % 8));
                }
            }
            std::memcpy(dblk + 96, &d16, 2);
        }
    }
    return true;
}

void vnni_quantize_x(const float* x, int K, int8_t* xq, float* xs) {
    for (int b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, fabsf(x[b * 32 + j]));
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        xs[b] = scale;
        for (int j = 0; j < 32; ++j) {
            int q = scale > 0.0f ? (int)lrintf(x[b * 32 + j] / scale) : 0;
            q = std::max(-127, std::min(127, q));
            xq[b * 32 + j] = (int8_t)q;
        }
    }
}

void vnni_gemv(const VnniMatrix& w, const int8_t* xq, const float* xs, float* y, int nthreads) {
    if (vnni_cpu_supported()) {
        vnni_gemv_vnni(w, xq, xs, y, nthreads);
    } else {
        vnni_gemv_avx2(w, xq, xs, y, nthreads);
    }
}

void vnni_gemv_rows(const VnniMatrix& w, int r0, int r1, const int8_t* xq, const float* xs, float* y, int nthreads) {
    if (vnni_cpu_supported()) {
        gemv_impl<true>(w, r0, r1, xq, xs, y, nthreads);
    } else {
        gemv_impl<false>(w, r0, r1, xq, xs, y, nthreads);
    }
}

void vnni_gemv_avx2(const VnniMatrix& w, const int8_t* xq, const float* xs, float* y, int nthreads) {
    gemv_impl<false>(w, 0, w.M, xq, xs, y, nthreads);
}

void vnni_gemv_vnni(const VnniMatrix& w, const int8_t* xq, const float* xs, float* y, int nthreads) {
    gemv_impl<true>(w, 0, w.M, xq, xs, y, nthreads);
}

}  // namespace apex
