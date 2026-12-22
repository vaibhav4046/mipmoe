// MipMoE CPU bit-plane GEMV: portable float scalar oracle + Q8_1/VPMADDUBSW
// integer AVX2 kernel. Activations are quantized once per call to int8 with a
// per-128-element scale; 2-bit/4-bit weights are unpacked into unsigned bytes
// and multiplied with _mm256_maddubs_epi16 / _mm256_madd_epi16. Scale and
// zero-point are applied once per group. Four rows are tiled per OpenMP thread.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

struct Shard {
    int M = 0;
    int K = 0;
    int G = 0;
    int group_size = 0;
    std::vector<float> scales;      // [M * G]
    std::vector<float> zero_points; // [M * G]
    std::vector<std::uint8_t> lod0; // [M * K / 4]
    std::vector<std::uint8_t> lod1; // [M * K / 4]
};

inline float decode_weight(const Shard& s, int row, int k, bool use_lod1) {
    const int packed = s.K >> 2;
    const int byte_index = k >> 2;
    const int shift = (k & 3) * 2;
    const int msb = (s.lod0[static_cast<std::size_t>(row) * packed + byte_index] >> shift) & 0x3;
    float q;
    if (use_lod1) {
        const int lsb =
            (s.lod1[static_cast<std::size_t>(row) * packed + byte_index] >> shift) & 0x3;
        q = static_cast<float>((msb << 2) | lsb);
    } else {
        q = static_cast<float>(msb) * 4.0f + 1.5f;
    }
    const int g = k / s.group_size;
    const std::size_t meta = static_cast<std::size_t>(row) * s.G + g;
    return s.zero_points[meta] + s.scales[meta] * q;
}

// Double-precision float oracle used by --verify and --parity.
void cpu_lod_gemv_scalar(
    const Shard& s, const float* x, float* y, bool use_lod1) {
#pragma omp parallel for schedule(static)
    for (int row = 0; row < s.M; ++row) {
        double acc = 0.0;
        for (int k = 0; k < s.K; ++k) {
            acc += static_cast<double>(decode_weight(s, row, k, use_lod1))
                 * static_cast<double>(x[k]);
        }
        y[row] = static_cast<float>(acc);
    }
}

struct XQuant {
    std::vector<std::int8_t> q;  // [K], phase-interleaved per group
    std::vector<float> scale;   // [G]
    std::vector<float> sum;     // [G], float sum of original x
};

XQuant quantize_x_q8_1(const Shard& s, const float* x) {
    XQuant out;
    out.q.resize(s.K);
    out.scale.resize(s.G);
    out.sum.resize(s.G);
    for (int g = 0; g < s.G; ++g) {
        const int base = g * s.group_size;
        float amax = 1e-8f;
        float total = 0.0f;
        for (int i = 0; i < s.group_size; ++i) {
            const float v = x[base + i];
            amax = std::fmax(amax, std::fabs(v));
            total += v;
        }
        const float xscale = amax / 127.0f;
        out.scale[g] = xscale;
        out.sum[g] = total;
        for (int phase = 0; phase < 4; ++phase) {
            for (int i = 0; i < 32; ++i) {
                const float v = x[base + i * 4 + phase];
                int q = static_cast<int>(std::lround(v / xscale));
                q = std::max(-128, std::min(127, q));
                out.q[static_cast<std::size_t>(g) * 128 + phase * 32 + i] =
                    static_cast<std::int8_t>(q);
            }
        }
    }
    return out;
}

#if defined(__AVX2__)
inline void unpack_phase_codes(__m256i packed, int shift, __m128i out[2]) {
    const __m256i codes = _mm256_and_si256(
        _mm256_srli_epi32(packed, shift), _mm256_set1_epi8(0x03));
    out[0] = _mm256_castsi256_si128(codes);
    out[1] = _mm256_extracti128_si256(codes, 1);
}

inline long long horizontal_sum_i32(__m256i value) {
    std::int32_t lanes[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), value);
    long long total = 0;
    for (int i = 0; i < 8; ++i) total += lanes[i];
    return total;
}

void cpu_lod_gemv_avx2(
    const Shard& s, const float* x, float* y, bool use_lod1) {
    if (s.group_size != 128 || s.K % 128 != 0) {
        cpu_lod_gemv_scalar(s, x, y, use_lod1);
        return;
    }
    const int packed = s.K >> 2;
    const int bytes_per_group = 32;
    const XQuant xq = quantize_x_q8_1(s, x);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i three = _mm256_set1_epi8(3);  // unused by madd path, kept explicit

#pragma omp parallel for schedule(static)
    for (int row0 = 0; row0 < s.M; row0 += 4) {
        const int rows = (s.M - row0) < 4 ? (s.M - row0) : 4;
        float* out = y + row0;
        for (int r = 0; r < rows; ++r) out[r] = 0.0f;

        const std::uint8_t* p0[4];
        const std::uint8_t* p1[4];
        const float* meta_s[4];
        const float* meta_z[4];
        for (int r = 0; r < rows; ++r) {
            const std::size_t row = static_cast<std::size_t>(row0 + r);
            p0[r] = s.lod0.data() + row * packed;
            p1[r] = use_lod1 ? (s.lod1.data() + row * packed) : nullptr;
            meta_s[r] = s.scales.data() + row * s.G;
            meta_z[r] = s.zero_points.data() + row * s.G;
        }

        for (int g = 0; g < s.G; ++g) {
            __m256i acc[4] = {
                _mm256_setzero_si256(), _mm256_setzero_si256(),
                _mm256_setzero_si256(), _mm256_setzero_si256()
            };

            for (int phase = 0; phase < 4; ++phase) {
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(
                        xq.q.data() + static_cast<std::size_t>(g) * 128 + phase * 32));
                const int shift = phase * 2;
                for (int r = 0; r < rows; ++r) {
                    const __m256i b0 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(p0[r] + g * bytes_per_group));
                    __m128i msb[2];
                    unpack_phase_codes(b0, shift, msb);

                    __m128i code[2];
                    if (use_lod1) {
                        const __m256i b1 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(p1[r] + g * bytes_per_group));
                        __m128i lsb[2];
                        unpack_phase_codes(b1, shift, lsb);
                        code[0] = _mm_add_epi8(_mm_slli_epi16(msb[0], 2), lsb[0]);
                        code[1] = _mm_add_epi8(_mm_slli_epi16(msb[1], 2), lsb[1]);
                    } else {
                        // q_float = msb*4 + 1.5 -> integer q2 = msb*8 + 3 (=2*q_float)
                        code[0] = _mm_add_epi8(_mm_slli_epi16(msb[0], 3),
                                               _mm_set1_epi8(3));
                        code[1] = _mm_add_epi8(_mm_slli_epi16(msb[1], 3),
                                               _mm_set1_epi8(3));
                    }
                    const __m256i codes = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(code[0]), code[1], 1);
                    const __m256i pairs = _mm256_maddubs_epi16(codes, xv);
                    const __m256i dots = _mm256_madd_epi16(pairs, ones);
                    acc[r] = _mm256_add_epi32(acc[r], dots);
                }
            }

            const float xscale = xq.scale[g];
            const float gx = xq.sum[g];
            for (int r = 0; r < rows; ++r) {
                const long long integer_dot = horizontal_sum_i32(acc[r]);
                const float qx_dot = use_lod1
                    ? static_cast<float>(integer_dot) * xscale
                    : static_cast<float>(integer_dot) * 0.5f * xscale;
                out[r] += meta_s[r][g] * qx_dot + meta_z[r][g] * gx;
            }
        }
    }
}
#else
void cpu_lod_gemv_avx2(
    const Shard& s, const float* x, float* y, bool use_lod1) {
    std::fprintf(stderr, "[WARN] __AVX2__ not defined; integer kernel falls back to scalar.\n");
    cpu_lod_gemv_scalar(s, x, y, use_lod1);
}
#endif

Shard make_random_shard(int M, int K, int group_size, std::uint32_t seed) {
    Shard s;
    s.M = M;
    s.K = K;
    s.group_size = group_size;
    s.G = K / group_size;

    std::mt19937 rng(seed);
    std::normal_distribution<float> scale_dist(0.02f, 0.008f);
    std::normal_distribution<float> zp_dist(0.0f, 0.01f);
    s.scales.resize(static_cast<std::size_t>(M) * s.G);
    s.zero_points.resize(static_cast<std::size_t>(M) * s.G);
    for (auto& v : s.scales) v = std::fmax(1e-6f, scale_dist(rng));
    for (auto& v : s.zero_points) v = zp_dist(rng);

    const std::size_t packed = static_cast<std::size_t>(M) * (K / 4);
    s.lod0.resize(packed);
    s.lod1.resize(packed);
    for (std::size_t i = 0; i < packed; ++i) {
        s.lod0[i] = static_cast<std::uint8_t>(rng() & 0xFF);
        s.lod1[i] = static_cast<std::uint8_t>(rng() & 0xFF);
    }
    return s;
}

std::vector<float> make_random_x(int K, std::uint32_t seed) {
    std::mt19937 rng(seed ^ 0xA5A5A5A5u);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<float> x(K);
    for (auto& v : x) v = dist(rng);
    return x;
}

double max_abs_error(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::fmax(worst, std::fabs(static_cast<double>(a[i] - b[i])));
    }
    return worst;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0 || nb <= 0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double relative_l2_error(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}

double shard_bytes(const Shard& s, bool use_lod1) {
    return static_cast<double>(s.M * (s.K / 4)) * (use_lod1 ? 2.0 : 1.0)
         + static_cast<double>(s.K + 2 * s.M * s.G) * sizeof(float);
}

// OpenMP STREAM-style copy, >=256 MB working set (L3-inflation guarded).
double run_stream(int size_mb = 256, int iters = 10, bool verbose = true) {
    const std::size_t floats = static_cast<std::size_t>(size_mb) * 1024 * 1024 / sizeof(float);
    std::vector<float> src(floats), dst(floats, 0.0f);
    for (std::size_t i = 0; i < floats; ++i) src[i] = static_cast<float>(i % 17);
    const std::int64_t count = static_cast<std::int64_t>(floats);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
        dst[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)];
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
#pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < count; ++i) {
            dst[static_cast<std::size_t>(i)] = src[static_cast<std::size_t>(i)];
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();
    const double gbps = (2.0 * static_cast<double>(floats) * sizeof(float) * iters / 1e9) / seconds;
    if (verbose) {
        std::printf("[CPU STREAM OpenMP] buffer=%.1f MB | %d iters | %.2f ms | "
                    "%.2f GB/s | checksum=%.1f\n",
                    static_cast<double>(floats * sizeof(float)) / (1024.0 * 1024.0),
                    iters, seconds * 1000.0, gbps, dst[floats / 2]);
    }
    return gbps;
}

bool load_fixture(const std::string& path, Shard& s, std::vector<float>& x,
                  std::vector<float>& y2, std::vector<float>& y4) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "[ERROR] cannot open fixture: %s\n", path.c_str());
        return false;
    }
    char magic[8];
    std::uint32_t header[4];
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (std::memcmp(magic, "MIPMOE1\0", 8) != 0) {
        std::fprintf(stderr, "[ERROR] bad fixture magic\n");
        return false;
    }
    s.M = static_cast<int>(header[0]);
    s.K = static_cast<int>(header[1]);
    s.G = static_cast<int>(header[2]);
    s.group_size = static_cast<int>(header[3]);
    if (s.M <= 0 || s.K <= 0 || s.G <= 0 || s.group_size <= 0) return false;

    const std::size_t meta = static_cast<std::size_t>(s.M) * s.G;
    const std::size_t packed = static_cast<std::size_t>(s.M) * (s.K / 4);
    s.scales.resize(meta);
    s.zero_points.resize(meta);
    s.lod0.resize(packed);
    s.lod1.resize(packed);
    x.resize(s.K);
    y2.resize(s.M);
    y4.resize(s.M);
    auto read_into = [&](void* dst, std::size_t bytes) -> bool {
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        return static_cast<std::size_t>(in.gcount()) == bytes;
    };
    bool ok = read_into(s.scales.data(), meta * sizeof(float))
           && read_into(s.zero_points.data(), meta * sizeof(float))
           && read_into(s.lod0.data(), packed)
           && read_into(s.lod1.data(), packed)
           && read_into(x.data(), static_cast<std::size_t>(s.K) * sizeof(float))
           && read_into(y2.data(), static_cast<std::size_t>(s.M) * sizeof(float))
           && read_into(y4.data(), static_cast<std::size_t>(s.M) * sizeof(float));
    if (!ok) std::fprintf(stderr, "[ERROR] truncated fixture\n");
    return ok;
}

bool accurate_enough(const std::vector<float>& ref, const std::vector<float>& got,
                     const char* label) {
    const double cos = cosine_similarity(ref, got);
    const double rel = relative_l2_error(ref, got);
    const double mx = max_abs_error(ref, got);
    std::printf("[%s] cosine=%.6f rel_l2=%.6f max_abs_err=%.6e\n", label, cos, rel, mx);
    return cos > 0.995 && rel < 0.02;
}

int verify_mode() {
    const int M = 2048, K = 4096, group_size = 128;
    const Shard s = make_random_shard(M, K, group_size, 0x1234);
    const std::vector<float> x = make_random_x(K, 0x1234);
    std::vector<float> ys(M), ya(M);
    bool ok = true;
    for (bool use_lod1 : {false, true}) {
        cpu_lod_gemv_scalar(s, x.data(), ys.data(), use_lod1);
        cpu_lod_gemv_avx2(s, x.data(), ya.data(), use_lod1);
        const char* label = use_lod1 ? "VERIFY 4bit" : "VERIFY 2bit";
        if (!accurate_enough(ys, ya, label)) ok = false;
    }
    std::printf(ok ? "[VERIFY] PASS\n" : "[VERIFY] FAIL\n");
    return ok ? 0 : 1;
}

int parity_mode(const std::string& path) {
    Shard s;
    std::vector<float> x, y2_ref, y4_ref;
    if (!load_fixture(path, s, x, y2_ref, y4_ref)) return 1;
    std::vector<float> ya(s.M);
    bool ok = true;
    for (bool use_lod1 : {false, true}) {
        const std::vector<float>& ref = use_lod1 ? y4_ref : y2_ref;
        cpu_lod_gemv_avx2(s, x.data(), ya.data(), use_lod1);
        const char* label = use_lod1 ? "PARITY 4bit" : "PARITY 2bit";
        if (!accurate_enough(ref, ya, label)) ok = false;
    }
    std::printf(ok ? "[PARITY] PASS\n" : "[PARITY] FAIL\n");
    return ok ? 0 : 1;
}

void bench_once(const Shard& s, const std::vector<float>& x, bool use_lod1,
                void (*kernel)(const Shard&, const float*, float*, bool),
                const char* label, double stream_gbps, int iters,
                double& out_ms, double& out_gbps) {
    std::vector<float> y(s.M);
    kernel(s, x.data(), y.data(), use_lod1);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) kernel(s, x.data(), y.data(), use_lod1);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double gbps = (shard_bytes(s, use_lod1) / 1e9) / (ms / 1000.0);
    std::printf("[BENCH %-16s] %s | %8.3f ms | %7.2f GB/s | %5.1f%% of STREAM (y0=%.3f)\n",
                label, use_lod1 ? "LOD-0+1 (4-bit)" : "LOD-0 (2-bit)  ",
                ms, gbps, stream_gbps > 0 ? (100.0 * gbps / stream_gbps) : 0.0, y[0]);
    out_ms = ms;
    out_gbps = gbps;
}

int bench_mode() {
    const double stream = run_stream(256, 8, true);
    struct Case { const char* name; int M; int K; int iters; };
    const Case cases[] = {
        {"L3-warm", 4096, 4096, 30},       // 4-8 MB working set
        {"RAM-cold", 49152, 4096, 6},      // ~108 MB working set
    };
    for (const Case& c : cases) {
        const Shard s = make_random_shard(c.M, c.K, 128, 0xBEEF);
        const std::vector<float> x = make_random_x(c.K, 0xBEEF);
        std::printf("[BENCH %s] M=%d K=%d group_size=128 | working set %.1f MB\n",
                    c.name, c.M, c.K, shard_bytes(s, true) / (1024.0 * 1024.0));
        for (bool use_lod1 : {false, true}) {
            double ms_s = 0, gb_s = 0, ms_a = 0, gb_a = 0;
            bench_once(s, x, use_lod1, cpu_lod_gemv_scalar, "scalar-float", stream,
                       c.iters, ms_s, gb_s);
            bench_once(s, x, use_lod1, cpu_lod_gemv_avx2, "vpmaddubsw", stream,
                       c.iters, ms_a, gb_a);
            std::printf("[BENCH speedup %s %s] %.2fx (%.2f -> %.2f GB/s)\n",
                        c.name, use_lod1 ? "4bit" : "2bit",
                        gb_s > 0 ? gb_a / gb_s : 0.0, gb_s, gb_a);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool did_work = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--verify") {
            did_work = true;
            if (verify_mode() != 0) return 1;
        } else if (arg == "--parity") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[ERROR] --parity needs a fixture path\n");
                return 1;
            }
            did_work = true;
            if (parity_mode(argv[++i]) != 0) return 1;
        } else if (arg == "--bench") {
            did_work = true;
            bench_mode();
        } else if (arg == "--stream") {
            did_work = true;
            run_stream(256, 10, true);
        } else {
            std::fprintf(stderr, "Usage: cpu_avx2_lod_bench [--verify] [--parity FILE] "
                                 "[--bench] [--stream]\n");
            return 1;
        }
    }
    if (!did_work) {
        std::printf("Usage: cpu_avx2_lod_bench [--verify] [--parity FILE] [--bench] [--stream]\n");
    }
    return 0;
}
