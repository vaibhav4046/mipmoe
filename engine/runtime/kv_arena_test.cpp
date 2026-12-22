// KV rows placed in the NVMe arena, and an NVMe-backed gather overlapped with host
// compute. Geometry is the measured 1M KV: 10 full-attention layers, q4_0 K+V,
// 576 B per layer and position.
#include "arena.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static constexpr uint64_t MiB = 1024ull*1024;

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

struct kv_layout {
    int32_t n_layer   = 10;
    int32_t n_ctx     = 1048576;
    int32_t row_bytes = 576; // q4_0 K+V of one layer for one position

    uint64_t total_bytes() const { return (uint64_t) n_layer * n_ctx * row_bytes; }
    uint64_t offset(int32_t layer, int32_t pos) const { return ((uint64_t) layer * n_ctx + pos) * row_bytes; }
};

static uint64_t fnv1a(const uint8_t * p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main() {
    kv_layout kv;
    const uint64_t kv_bytes = kv.total_bytes();
    std::printf("kv at 1M: %.1f MiB (%lld layers x %lld ctx x %d B)\n", kv_bytes/(double) MiB,
            (long long) kv.n_layer, (long long) kv.n_ctx, kv.row_bytes);
    CHECK(kv_bytes == 5760ull*MiB);

    tier_arena nvme;
    CHECK(nvme.open_file(placement_tier::nvme, kv_bytes, ".mipmoe_work\\kv_arena_test.sparse"));

    // fill a block of rows with a per-row pattern and remember the expected hash
    const int32_t n_pos = 4096;
    std::vector<uint8_t> row((size_t) kv.row_bytes);
    uint64_t expected = 1469598103934665603ull;
    for (int32_t l = 0; l < kv.n_layer; ++l) {
        for (int32_t p = 0; p < n_pos; ++p) {
            for (int i = 0; i < kv.row_bytes; ++i) {
                row[i] = (uint8_t) (l*31 + p*7 + i);
            }
            std::memcpy(nvme.at(kv.offset(l, p)), row.data(), (size_t) kv.row_bytes);
            expected = fnv1a(row.data(), (size_t) kv.row_bytes, expected);
        }
    }

    // gather workload: several passes over the written rows through the arena
    const int passes = 16;
    auto gather = [&]() {
        uint64_t h = 1469598103934665603ull;
        for (int pass = 0; pass < passes; ++pass) {
            for (int32_t l = 0; l < kv.n_layer; ++l) {
                for (int32_t p = 0; p < n_pos; ++p) {
                    h = fnv1a(nvme.at(kv.offset(l, p)), (size_t) kv.row_bytes, h);
                }
            }
        }
        return h;
    };

    // host compute workload, independent of the gather
    auto compute = [](int iters) {
        float acc = 0.5f;
        for (int i = 0; i < iters; ++i) {
            acc = acc * 1.0000001f + 1e-7f;
        }
        return acc;
    };

    auto t0 = std::chrono::steady_clock::now();
    const uint64_t h_serial = gather();
    const float    c_serial = compute(200000000);
    const double   t_serial = ms_since(t0);

    uint64_t h_over = 0;
    float    c_over = 0.0f;
    t0 = std::chrono::steady_clock::now();
    std::thread worker([&] { h_over = gather(); });
    c_over = compute(200000000);
    worker.join();
    const double t_over = ms_since(t0);

    std::printf("serial %.1f ms, overlapped %.1f ms, saved %.1f%%\n", t_serial, t_over, 100.0*(t_serial - t_over)/t_serial);

    // the gather reads the same bytes in both runs
    CHECK(h_serial == h_over);
    CHECK(c_serial == c_over);

    // and the data is the written data: recompute the expected hash over the arena
    uint64_t actual = 1469598103934665603ull;
    for (int32_t l = 0; l < kv.n_layer; ++l) {
        for (int32_t p = 0; p < n_pos; ++p) {
            actual = fnv1a(nvme.at(kv.offset(l, p)), (size_t) kv.row_bytes, actual);
        }
    }
    CHECK(actual == expected);

    CHECK(t_over < t_serial); // the gather and the compute really overlapped

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
