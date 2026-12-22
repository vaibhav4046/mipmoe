// 1-bit packed-weight AVX2 GEMV bandwidth probe (Windows MSVC).
// Packs 8 weights per byte, expands to uint8 0/1 codes and multiplies with
// Q8_1 activations using _mm256_maddubs_epi16 / _mm256_madd_epi16.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

struct Bench {
    int rows = 49152;
    int K = 4096;
    std::vector<std::uint8_t> packed;  // [rows * K/8]
    std::vector<std::int8_t> x;        // [K]
};

Bench make_bench(std::uint32_t seed) {
    Bench b;
    std::mt19937 rng(seed);
    const std::size_t n = static_cast<std::size_t>(b.rows) * (b.K / 8);
    b.packed.resize(n);
    for (auto& v : b.packed) v = static_cast<std::uint8_t>(rng() & 0xFF);
    std::uniform_int_distribution<int> dist(-127, 127);
    b.x.resize(b.K);
    for (auto& v : b.x) v = static_cast<std::int8_t>(dist(rng));
    return b;
}

std::vector<std::int32_t> scalar_gemv(const Bench& b) {
    std::vector<std::int32_t> y(b.rows, 0);
#pragma omp parallel for schedule(static)
    for (int row = 0; row < b.rows; ++row) {
        int acc = 0;
        for (int k = 0; k < b.K; ++k) {
            const int bit = (b.packed[static_cast<std::size_t>(row) * (b.K / 8) + (k >> 3)]
                             >> (k & 7)) & 1;
            acc += bit * static_cast<int>(b.x[k]);
        }
        y[row] = acc;
    }
    return y;
}

#if defined(__AVX2__)
std::vector<std::int32_t> avx2_gemv(const Bench& b) {
    std::vector<std::int32_t> y(b.rows, 0);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i mask01 = _mm256_set1_epi8(0x01);
    const __m256i mask0F = _mm256_set1_epi8(0x0F);
    // lut[j][n] = (n >> j) & 1; shuffle_epi8 selects by low nibble of each index.
    __m256i lut[4];
    lut[0] = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1));
    lut[1] = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1));
    lut[2] = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1));
    lut[3] = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1));
    // Pre-expand activations once: xph[phase][byte] = x[byte*8 + phase].
    const int bytes_per_row = b.K / 8;
    std::vector<std::int8_t> xph(8 * bytes_per_row);
    for (int phase = 0; phase < 8; ++phase)
        for (int byte = 0; byte < bytes_per_row; ++byte)
            xph[phase * bytes_per_row + byte] = b.x[byte * 8 + phase];

#pragma omp parallel for schedule(static)
    for (int row = 0; row < b.rows; ++row) {
        const std::uint8_t* p = b.packed.data() + static_cast<std::size_t>(row) * bytes_per_row;
        __m256i acc = _mm256_setzero_si256();
        for (int byte = 0; byte < bytes_per_row; byte += 32) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + byte));
            __m256i lo = _mm256_and_si256(raw, mask0F);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0F);
            for (int j = 0; j < 4; ++j) {
                const __m256i c_lo = _mm256_shuffle_epi8(lut[j], lo);
                const __m256i c_hi = _mm256_shuffle_epi8(lut[j], hi);
                __m256i xv_lo = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xph.data() + j * bytes_per_row + byte));
                __m256i xv_hi = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xph.data() + (j + 4) * bytes_per_row + byte));
                acc = _mm256_add_epi32(
                    acc, _mm256_madd_epi16(_mm256_maddubs_epi16(c_lo, xv_lo), ones));
                acc = _mm256_add_epi32(
                    acc, _mm256_madd_epi16(_mm256_maddubs_epi16(c_hi, xv_hi), ones));
            }
        }
        std::int32_t lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), acc);
        int total = 0;
        for (int i = 0; i < 8; ++i) total += lanes[i];
        y[row] = total;
    }
    return y;
}
#else
std::vector<std::int32_t> avx2_gemv(const Bench& b) { return scalar_gemv(b); }
#endif

struct RunResult { double gb_s; double ms; };

RunResult run(const Bench& b, std::vector<std::int32_t> (*fn)(const Bench&), int iters) {
    fn(b);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn(b);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double bytes = static_cast<double>(b.packed.size());
    return RunResult{(bytes / 1e9) / (ms / 1000.0), ms};
}

}  // namespace

int main(int argc, char** argv) {
    Bench b = make_bench(0x1B17);
    if (argc > 1) {
        const int rows = std::atoi(argv[1]);
        if (rows > 0) b.rows = rows;
        b.packed.resize(static_cast<std::size_t>(b.rows) * (b.K / 8));
        std::mt19937 rng(0x1B17);
        for (auto& v : b.packed) v = static_cast<std::uint8_t>(rng() & 0xFF);
    }
    // Full scalar verification only on the small reference set.
    if (b.rows <= 49152) {
    const auto ref = scalar_gemv(b);
    const auto got = avx2_gemv(b);
    std::size_t mismatch = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) if (ref[i] != got[i]) ++mismatch;
    std::printf("[1bit verify] rows=%d K=%d packed_bytes=%zu mismatches=%zu\n",
                b.rows, b.K, b.packed.size(), mismatch);
    if (mismatch != 0) return 1;
    } else {
        avx2_gemv(b);  // warm up; skip O(rows*K) scalar reference for huge sets
        std::printf("[1bit verify] skipped (rows=%d > 49152)\n", b.rows);
    }
    const int iters = b.rows > 49152 ? 3 : 6;
    const auto [gb_s, ms] = run(b, avx2_gemv, iters);
    const double working_mb = static_cast<double>(b.packed.size()) / 1e6;
    std::printf("[1bit bench ] rows=%d working=%.0f MB %.3f ms | %.2f GB/s\n",
                b.rows, working_mb, ms, gb_s);
    std::printf("[1bit roof  ] at %.2f GB/s, 1-bit 3B active (0.375 GB/tok) -> %.1f tok/s ceiling\n",
                gb_s, gb_s / 0.375);
    return 0;
}
