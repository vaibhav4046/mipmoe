// Native packed ternary GEMV, AVX2 CPU path. See ternary_lut_gemv.h for the format.
// ternary multiply = vpsignb(x, w): negate where w<0, zero where w==0, keep where w>0.
// Build (MSVC):  cl /O2 /arch:AVX2 /EHsc /openmp /DTERNARY_BENCH ternary_lut_gemv.cpp
// Build (gcc):   g++ -O3 -mavx2 -fopenmp -DTERNARY_BENCH ternary_lut_gemv.cpp
#include "ternary_lut_gemv.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>

void ternary_pack(const int8_t * w, int n, int k, const float * scale, TernaryMatrix & out) {
    out.n = n; out.k = k; out.row_bytes = (size_t) k / 4;
    out.packed.assign((size_t) n * out.row_bytes, 0);
    out.scale.assign(scale, scale + n);
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k / TERNARY_BLOCK; ++b) {
            uint8_t * dst = out.packed.data() + (size_t) r * out.row_bytes + (size_t) b * 32;
            const int8_t * src = w + (size_t) r * k + (size_t) b * TERNARY_BLOCK;
            for (int j = 0; j < 32; ++j) {
                int v = 0;
                for (int s = 0; s < 4; ++s) v |= (src[32 * s + j] + 1) << (2 * s);
                dst[j] = (uint8_t) v;
            }
        }
    }
}

void ternary_quantize_act(const float * x, int k, int8_t * q, float * scale) {
    float amax = 0.f;
    for (int i = 0; i < k; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float s = amax > 0.f ? amax / 127.f : 1.f;
    for (int i = 0; i < k; ++i) {
        int v = (int) std::lrintf(x[i] / s);
        q[i] = (int8_t) std::max(-127, std::min(127, v));
    }
    *scale = s;
}

void ternary_gemv_ref_int(const int8_t * w, int n, int k, const int8_t * x, int32_t * y_int) {
    for (int r = 0; r < n; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) acc += (int32_t) w[(size_t) r * k + i] * x[i];
        y_int[r] = acc;
    }
}

static inline int32_t hsum_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

template <bool USE_LUT>
static inline int32_t row_dot(const uint8_t * p, const int8_t * x, int k) {
    const __m256i m3   = _mm256_set1_epi8(0x03);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    // register LUT: code 0 -> -1, 1 -> 0, 2 -> +1, 3 (unused) -> 0; same in both 128-bit lanes
    const __m256i lut = _mm256_setr_epi8(-1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i acc = _mm256_setzero_si256();
    for (int b = 0; b < k / TERNARY_BLOCK; ++b) {
        const __m256i v = _mm256_loadu_si256((const __m256i *) (p + (size_t) b * 32));
        const __m256i c0 = _mm256_and_si256(v, m3);
        const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
        const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
        __m256i w0, w1, w2, w3;
        if (USE_LUT) {
            w0 = _mm256_shuffle_epi8(lut, c0); w1 = _mm256_shuffle_epi8(lut, c1);
            w2 = _mm256_shuffle_epi8(lut, c2); w3 = _mm256_shuffle_epi8(lut, c3);
        } else {
            w0 = _mm256_sub_epi8(c0, ones8); w1 = _mm256_sub_epi8(c1, ones8);
            w2 = _mm256_sub_epi8(c2, ones8); w3 = _mm256_sub_epi8(c3, ones8);
        }
        const int8_t * xb = x + (size_t) b * TERNARY_BLOCK;
        const __m256i p0 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (xb +  0)), w0);
        const __m256i p1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (xb + 32)), w1);
        const __m256i p2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (xb + 64)), w2);
        const __m256i p3 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (xb + 96)), w3);
        // |p| <= 127: each int16 lane of 4 maddubs sums <= 4*254, no overflow
        __m256i s = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, p0), _mm256_maddubs_epi16(ones8, p1));
        s = _mm256_add_epi16(s, _mm256_add_epi16(_mm256_maddubs_epi16(ones8, p2), _mm256_maddubs_epi16(ones8, p3)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s, ones16));
    }
    return hsum_epi32(acc);
}

void ternary_gemv_lut_int(const TernaryMatrix & m, const int8_t * x, int32_t * y_int) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m.n; ++r) y_int[r] = row_dot<true>(m.packed.data() + (size_t) r * m.row_bytes, x, m.k);
}

void ternary_gemv_sub_int(const TernaryMatrix & m, const int8_t * x, int32_t * y_int) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < m.n; ++r) y_int[r] = row_dot<false>(m.packed.data() + (size_t) r * m.row_bytes, x, m.k);
}

uint64_t ternary_stream_sum(const TernaryMatrix & m) {
    uint64_t total = 0;
    #pragma omp parallel for schedule(static) reduction(+ : total)
    for (int r = 0; r < m.n; ++r) {
        const uint8_t * p = m.packed.data() + (size_t) r * m.row_bytes;
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i < m.row_bytes; i += 32)
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *) (p + i)), _mm256_setzero_si256()));
        total += (uint64_t) _mm256_extract_epi64(acc, 0) + _mm256_extract_epi64(acc, 1) +
                 _mm256_extract_epi64(acc, 2) + _mm256_extract_epi64(acc, 3);
    }
    return total;
}

void ternary_finish(const int32_t * y_int, const float * scale, float xs, int n, float * y) {
    for (int r = 0; r < n; ++r) y[r] = (float) y_int[r] * (scale[r] * xs);
}

#ifdef TERNARY_BENCH
typedef std::chrono::steady_clock Clock;
template <class F> static double median_ms(F && f, int iters) {
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
        auto a = Clock::now(); f(); auto b = Clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char ** argv) {
    // usage: ternary_bench [threads] ; prints one JSON object per line
    const int threads = argc > 1 ? std::atoi(argv[1]) : 8;
    omp_set_num_threads(threads);
    struct Shape { int n, k; const char * tag; };
    const Shape shapes[] = {{1024, 2048, "0.5 MiB (cache)"}, {4096, 4096, "4 MiB (cache)"}, {8192, 8192, "16 MiB (L3/DRAM)"},
                            {32768, 8192, "64 MiB (DRAM)"}, {65536, 8192, "128 MiB (DRAM)"}};
    unsigned seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    bool all_exact = true;
    for (const Shape & s : shapes) {
        std::vector<int8_t> w((size_t) s.n * s.k), x(s.k);
        std::vector<float> scale(s.n), xf(s.k);
        for (auto & v : w) v = (int8_t) ((int) (rnd() % 3) - 1);
        for (auto & v : xf) v = ((int) (rnd() % 2001) - 1000) / 100.0f;
        for (auto & v : scale) v = 0.01f + (rnd() % 100) / 1000.0f;
        float xs; ternary_quantize_act(xf.data(), s.k, x.data(), &xs);
        TernaryMatrix m; ternary_pack(w.data(), s.n, s.k, scale.data(), m);
        std::vector<int32_t> ref(s.n), a(s.n), b(s.n);
        std::vector<float> yref(s.n), ya(s.n), yb(s.n);
        ternary_gemv_ref_int(w.data(), s.n, s.k, x.data(), ref.data());
        ternary_gemv_lut_int(m, x.data(), a.data());
        ternary_gemv_sub_int(m, x.data(), b.data());
        ternary_finish(ref.data(), scale.data(), xs, s.n, yref.data());
        ternary_finish(a.data(), scale.data(), xs, s.n, ya.data());
        ternary_finish(b.data(), scale.data(), xs, s.n, yb.data());
        const bool exact = std::memcmp(ref.data(), a.data(), s.n * 4) == 0 && std::memcmp(ref.data(), b.data(), s.n * 4) == 0 &&
                           std::memcmp(yref.data(), ya.data(), s.n * 4) == 0 && std::memcmp(yref.data(), yb.data(), s.n * 4) == 0;
        all_exact &= exact;
        const int iters = s.n * (size_t) s.k > (64u << 20) ? 15 : 41;
        for (int i = 0; i < 3; ++i) ternary_gemv_lut_int(m, x.data(), a.data());   // warm
        const double bytes = (double) m.packed.size();
        const double t_lut = median_ms([&] { ternary_gemv_lut_int(m, x.data(), a.data()); }, iters);
        const double t_sub = median_ms([&] { ternary_gemv_sub_int(m, x.data(), b.data()); }, iters);
        volatile uint64_t sink = 0;
        const double t_str = median_ms([&] { sink = ternary_stream_sum(m); }, iters);
        std::printf("{\"threads\":%d,\"n\":%d,\"k\":%d,\"tag\":\"%s\",\"packed_mib\":%.2f,\"bit_exact\":%s,"
                    "\"lut_ms\":%.4f,\"lut_gbs\":%.2f,\"sub_ms\":%.4f,\"sub_gbs\":%.2f,\"stream_sum_ms\":%.4f,\"stream_sum_gbs\":%.2f}\n",
                    threads, s.n, s.k, s.tag, bytes / 1048576.0, exact ? "true" : "false",
                    t_lut, bytes / (t_lut * 1e6), t_sub, bytes / (t_sub * 1e6), t_str, bytes / (t_str * 1e6));
        std::fflush(stdout);
    }
    return all_exact ? 0 : 3;
}
#endif
