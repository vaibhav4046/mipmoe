// Drives the placed runtime: model tensor in VRAM, KV rows in NVMe, and a
// gather+compute scheduling loop over both.
// usage: runtime_test <inventory.txt> <shard0> [shard1 ...]
#include "runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

static uint64_t fnv1a(const uint8_t * p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static void gemv_f32(const float * W, const float * x, float * y, int n_in, int n_out) {
    for (int o = 0; o < n_out; ++o) {
        const float * row = W + (size_t) o * n_in;
        float acc = 0.0f;
        for (int i = 0; i < n_in; ++i) {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <inventory.txt> <shard0> [shard1 ...]\n", argv[0]);
        return 1;
    }
    std::vector<std::string> shards;
    for (int i = 2; i < argc; ++i) {
        shards.push_back(argv[i]);
    }

    kv_layout kv;

    runtime rt;
    CHECK(rt.open(argv[1], shards, kv));

    // KV rows are part of the plan and sit on NVMe
    CHECK(rt.plan().used.nvme >= kv.total_bytes());

    const uint8_t * W_bytes = rt.load("blk.0.ffn_gate_inp.weight");
    CHECK(W_bytes != nullptr);
    if (W_bytes == nullptr) {
        return 1;
    }
    const int n_in  = 2048;
    const int n_out = 256;
    const float * W = (const float *) W_bytes;

    // KV row addressing
    for (int32_t p = 0; p < 64; ++p) {
        uint8_t * row = rt.kv_row(0, p);
        CHECK(row != nullptr);
        if (row) {
            std::memset(row, (int) (p & 0xFF), (size_t) kv.row_bytes);
        }
    }
    CHECK(rt.kv_row(0, -1) == nullptr);
    CHECK(rt.kv_row(kv.n_layer, 0) == nullptr);

    // scheduling loop: gather KV rows, then GEMV over the placed tensor
    const int steps      = 512;
    const int gather_rows = 512;
    std::vector<float> x((size_t) n_in);
    std::vector<float> y((size_t) n_out);

    auto gather = [&](int step, std::vector<float> & xv) {
        uint64_t h = fnv1a((const uint8_t *) &step, sizeof(step));
        for (int r = 0; r < gather_rows; ++r) {
            const int32_t lay = (step + r) % kv.n_layer;
            const int32_t p   = (step*7 + r) % 64;
            h = fnv1a(rt.kv_row(lay, p), (size_t) kv.row_bytes, h);
        }
        for (int i = 0; i < n_in; ++i) {
            xv[i] = (float) ((h >> (i % 32)) & 0xFF) * 0.001f;
        }
        return h;
    };

    auto t0 = std::chrono::steady_clock::now();
    double serial_acc = 0;
    for (int s = 0; s < steps; ++s) {
        gather(s, x);
        gemv_f32(W, x.data(), y.data(), n_in, n_out/4);
        serial_acc += y[0];
    }
    const double t_serial = ms_since(t0);

    std::vector<float> xs[2] = {std::vector<float>((size_t) n_in), std::vector<float>((size_t) n_in)};
    std::atomic<int> ready[2] = {0, 0};
    double pipe_acc = 0;
    t0 = std::chrono::steady_clock::now();
    std::thread producer([&] {
        for (int s = 0; s < steps; ++s) {
            const int slot = s % 2;
            while (ready[slot].load(std::memory_order_acquire) != 0) {
                std::this_thread::yield();
            }
            gather(s, xs[slot]);
            ready[slot].store(1, std::memory_order_release);
        }
    });
    for (int s = 0; s < steps; ++s) {
        const int slot = s % 2;
        while (ready[slot].load(std::memory_order_acquire) == 0) {
            std::this_thread::yield();
        }
        gemv_f32(W, xs[slot].data(), y.data(), n_in, n_out/4);
        pipe_acc += y[0];
        ready[slot].store(0, std::memory_order_release);
    }
    producer.join();
    const double t_pipe = ms_since(t0);

    std::printf("serial %.1f ms, pipelined %.1f ms, saved %.1f%%\n", t_serial, t_pipe, 100.0*(t_serial - t_pipe)/t_serial);
    CHECK(std::fabs(serial_acc - pipe_acc) <= 1e-3f*std::max(1.0f, (float) std::fabs(serial_acc)));
    CHECK(t_pipe < t_serial);

    // executor: router step on the placed tensor, parity against a double reference
    executor ex(rt);
    std::vector<float> logits((size_t) n_out);
    CHECK(ex.route_step(x.data(), n_in, logits.data(), n_out));
    double max_rel = 0.0;
    for (int o = 0; o < n_out; ++o) {
        double ref = 0.0;
        for (int i = 0; i < n_in; ++i) {
            ref += (double) W[(size_t) o * n_in + i] * (double) x[i];
        }
        max_rel = std::max(max_rel, std::fabs(ref - logits[o])/std::max(1.0, std::fabs(ref)));
    }
    std::printf("router parity max rel err %.3g\n", max_rel);
    CHECK(max_rel < 1e-5);

    // top-k against a full sort
    int32_t ids[8];
    const int32_t n_sel = executor::top_k(logits.data(), n_out, 8, ids);
    CHECK(n_sel == 8);
    std::vector<int32_t> order((size_t) n_out);
    for (int o = 0; o < n_out; ++o) {
        order[o] = o;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    bool top_ok = true;
    for (int i = 0; i < n_sel; ++i) {
        top_ok = top_ok && ids[i] == order[i];
    }
    CHECK(top_ok);

    // q4_0 dequant: a hand-built block, d = 0.5, nibbles 0..15
    {
        uint8_t block[18];
        const uint16_t d_half = 0x3800; // 0.5 in fp16
        std::memcpy(block, &d_half, 2);
        for (int j = 0; j < 16; ++j) {
            block[2 + j] = (uint8_t) ((j & 0xF) | (((15 - j) & 0xF) << 4));
        }
        float out[32];
        dequantize_q4_0_row(block, out, 32);
        bool exact = true;
        for (int j = 0; j < 16; ++j) {
            exact = exact && out[j]      == 0.5f * (float) (j - 8);
            exact = exact && out[j + 16] == 0.5f * (float) ((15 - j) - 8);
        }
        CHECK(exact);
    }

    // and a real KV row through the NVMe arena dequantizes to finite values
    {
        float out[32];
        dequantize_q4_0_row(rt.kv_row(0, 0), out, 32);
        bool finite = true;
        for (int i = 0; i < 32; ++i) {
            finite = finite && std::isfinite(out[i]);
        }
        CHECK(finite);
    }

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
