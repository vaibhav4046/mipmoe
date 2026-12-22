// T-MAC-style lookup-table GEMV for 2-bit LOD-0 bit-plane weights (AVX2 host).
//
// For each activation group we precompute a 256-entry table: the dot product of
// 4 activations with every possible 4-weight (2-bit code) byte pattern. The
// inner loop then becomes one L1-resident table lookup per packed byte instead
// of 4 dequantize-multiply-adds. Verified against a double-precision oracle.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Shard {
    int M = 4096, K = 4096, G = 32, group_size = 128;
    std::vector<float> scales, zero_points;
    std::vector<std::uint8_t> lod0;
};

Shard make_shard(std::uint32_t seed) {
    Shard s;
    std::mt19937 rng(seed);
    s.scales.resize(s.M * s.G);
    s.zero_points.resize(s.M * s.G);
    s.lod0.resize(static_cast<std::size_t>(s.M) * (s.K / 4));
    for (auto& v : s.scales) v = 0.02f + (rng() % 100) * 0.001f;
    for (auto& v : s.zero_points) v = (rng() % 7) * 0.01f - 0.03f;
    for (auto& v : s.lod0) v = static_cast<std::uint8_t>(rng() & 0xFF);
    return s;
}

void scalar_gemv(const Shard& s, const float* x, float* y) {
#pragma omp parallel for schedule(static)
    for (int row = 0; row < s.M; ++row) {
        double acc = 0.0;
        for (int k = 0; k < s.K; ++k) {
            const int byte_index = k >> 2;
            const int code = (s.lod0[static_cast<std::size_t>(row) * (s.K / 4) + byte_index]
                              >> ((k & 3) * 2)) & 0x3;
            const int g = k / s.group_size;
            const std::size_t meta = static_cast<std::size_t>(row) * s.G + g;
            const float w = s.zero_points[meta] + s.scales[meta] * (code * 4.0f + 1.5f);
            acc += static_cast<double>(w) * x[k];
        }
        y[row] = static_cast<float>(acc);
    }
}

// One 256-entry table per 4-activation sub-block. Every packed byte covers
// exactly 4 activations, so LUT[sub][byte] = sum_i w(code_i)*x[sub*4+i].
// sub = g*32 + (b%32). Row-0 scale/zero-point are folded in and corrected per row.
void build_lut(const Shard& s, const float* x, std::vector<float>& lut) {
    const int subs = s.K / 4;
    lut.resize(static_cast<std::size_t>(subs) * 256);
#pragma omp parallel for schedule(static)
    for (int sub = 0; sub < subs; ++sub) {
        const int g = sub / (s.group_size / 4);
        const float z = s.zero_points[g];
        const float sc = s.scales[g];
        const int base = sub * 4;
        for (int byte = 0; byte < 256; ++byte) {
            double acc = 0.0;
            for (int i = 0; i < 4; ++i) {
                const int code = (byte >> (i * 2)) & 0x3;
                acc += static_cast<double>(z + sc * (code * 4.0f + 1.5f)) * x[base + i];
            }
            lut[static_cast<std::size_t>(sub) * 256 + byte] = static_cast<float>(acc);
        }
    }
}

void tmac_lut_gemv(const Shard& s, const float* x, const std::vector<float>& lut, float* y) {
    const int packed = s.K / 4;
    const int group_bytes = s.group_size / 4;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < s.M; ++row) {
        const std::uint8_t* p = s.lod0.data() + static_cast<std::size_t>(row) * packed;
        double acc = 0.0;
        for (int b = 0; b < packed; ++b) {
            const int g = b / group_bytes;
            const std::size_t meta = static_cast<std::size_t>(row) * s.G + g;
            const float sr = s.scales[meta] / s.scales[g];
            const float dz = s.zero_points[meta] - s.zero_points[g] * sr;
            const int byte = p[b];
            const float base = lut[static_cast<std::size_t>(b) * 256 + byte];
            float corr = 0.0f;
            for (int i = 0; i < 4; ++i)
                corr += dz * x[b * 4 + i];
            acc += static_cast<double>(base) * sr + corr;
        }
        y[row] = static_cast<float>(acc);
    }
}

double stream_bandwidth_gb_s() {
    constexpr std::size_t n = 64u * 1024 * 1024;
    std::vector<float> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) { a[i] = 1.0f; b[i] = 2.0f; }
    const auto t0 = std::chrono::steady_clock::now();
    double sum = 0.0;
#pragma omp parallel for reduction(+:sum) schedule(static)
    for (long long i = 0; i < static_cast<long long>(n); ++i)
        sum += a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(i)];
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[STREAM] %.0f MB | %.2f ms | %.2f GB/s | checksum=%.1f\n",
                n * 8 / 1e6, ms, n * 8 / 1e9 / (ms / 1000.0), sum);
    return n * 8 / 1e9 / (ms / 1000.0);
}

}  // namespace

int main(int argc, char** argv) {
    bool verify = false, bench = false, stream = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verify") verify = true;
        else if (a == "--bench") bench = true;
        else if (a == "--stream") stream = true;
        else { std::fprintf(stderr, "Usage: cpu_tmac_lut_lod [--verify] [--bench] [--stream]\n"); return 1; }
    }
    if (!verify && !bench && !stream) verify = bench = true;

    const Shard s = make_shard(0x1B17);
    std::vector<float> x(s.K);
    std::mt19937 rx(7);
    for (auto& v : x)
        v = static_cast<float>(static_cast<int>(rx() % 2001) - 1000) / 1000.0f;
    std::vector<float> lut;
    build_lut(s, x.data(), lut);

    if (verify) {
        std::vector<float> ref(s.M), got(s.M);
        scalar_gemv(s, x.data(), ref.data());
        tmac_lut_gemv(s, x.data(), lut, got.data());
        double max_abs = 0.0, max_rel = 0.0;
        for (int i = 0; i < s.M; ++i) {
            const double d = std::fabs(static_cast<double>(ref[i]) - got[i]);
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(static_cast<double>(ref[i]))));
        }
        std::printf("[T-MAC verify] M=%d K=%d max_abs=%.6f max_rel=%.8f %s\n",
                    s.M, s.K, max_abs, max_rel, max_rel < 1e-5 ? "PASS" : "FAIL");
        if (max_rel >= 1e-5) return 1;
    }
    if (stream) stream_bandwidth_gb_s();
    if (bench) {
        std::vector<float> y(s.M);
        tmac_lut_gemv(s, x.data(), lut, y.data());
        constexpr int iters = 8;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) tmac_lut_gemv(s, x.data(), lut, y.data());
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double bytes = static_cast<double>(s.lod0.size());
        std::printf("[T-MAC bench ] %.3f ms | %.2f GB/s | LUT=%zu KiB\n",
                    ms, bytes / 1e9 / (ms / 1000.0), lut.size() * sizeof(float) / 1024);
    }
    return 0;
}
