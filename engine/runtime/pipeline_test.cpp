// Two-stage pipeline over placed tensors: gather KV rows from the NVMe arena while
// the previous step's GEMV runs on a model tensor placed in the VRAM arena.
// usage: pipeline_test <inventory.txt> <shard0> [shard1 ...]
#include "arena.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static constexpr uint64_t MiB = 1024ull*1024;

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

    std::ifstream in(argv[1]);
    struct line_t { std::string name; uint64_t bytes; int shard; uint64_t offset; };
    std::vector<line_t> lines;
    line_t l;
    while (in >> l.name >> l.bytes >> l.shard >> l.offset) {
        lines.push_back(l);
    }

    // the placed model tensor: the f32 router weight of layer 0
    size_t target_i = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].name == "blk.0.ffn_gate_inp.weight") {
            target_i = i;
        }
    }
    CHECK(target_i < lines.size());
    if (target_i >= lines.size()) {
        return 1;
    }
    const int n_in  = 2048;
    const int n_out = (int) (lines[target_i].bytes/(4ull*n_in));

    placement_table policy;
    policy.add("per_layer_token_embd", placement_tier::nvme, 0);
    policy.add("ffn_gate_exps",       placement_tier::host, 0);
    policy.add("ffn_up_exps",         placement_tier::host, 0);
    policy.add("ffn_down_exps",       placement_tier::host, 0);
    policy.add("ffn_gate_inp",        placement_tier::vram, 0);

    placement_table accounting;
    for (const auto & e : lines) {
        accounting.add(e.name, policy.lookup(e.name), e.bytes);
    }
    placement_budget budget;
    budget.vram        = 6144*MiB;
    budget.pinned_host = 2048*MiB;
    budget.host        = 16000*MiB;
    budget.nvme        = 2000000*MiB;
    const placement_plan pl = accounting.plan(256, budget);
    CHECK(pl.fits);

    tier_arena vram;
    CHECK(vram.open_host(placement_tier::vram, pl.used.vram));
    const placement_plan_entry & pe = pl.entries[target_i];
    CHECK(vram.commit(pe.offset, pe.bytes));
    {
        std::ifstream src(shards[lines[target_i].shard], std::ios::binary);
        src.seekg((std::streamoff) lines[target_i].offset);
        src.read((char *) vram.at(pe.offset), (std::streamsize) lines[target_i].bytes);
    }
    const float * W = (const float *) vram.at(pe.offset);

    // KV rows in the NVMe arena
    const int32_t n_layer = 10;
    const int32_t n_ctx   = 1048576;
    const int32_t row_bytes = 576;
    tier_arena nvme;
    CHECK(nvme.open_file(placement_tier::nvme, (uint64_t) n_layer*n_ctx*row_bytes, ".mipmoe_work\\pipeline_test.sparse"));
    const int32_t n_pos = 4096;
    for (int32_t lay = 0; lay < n_layer; ++lay) {
        for (int32_t p = 0; p < n_pos; ++p) {
            uint8_t * dst = nvme.at(((uint64_t) lay*n_ctx + p)*row_bytes);
            for (int i = 0; i < row_bytes; ++i) {
                dst[i] = (uint8_t) (lay*31 + p*7 + i);
            }
        }
    }

    const int steps = 512;
    const int gather_rows = 512; // rows read per step

    // gather one step: read gather_rows rows and expand them into x
    auto gather = [&](int step, std::vector<float> & x) {
        uint64_t h = fnv1a((const uint8_t *) &step, sizeof(step));
        for (int r = 0; r < gather_rows; ++r) {
            const int32_t lay = (step + r) % n_layer;
            const int32_t p   = (step*7 + r) % n_pos;
            const uint8_t * src = nvme.at(((uint64_t) lay*n_ctx + p)*row_bytes);
            h = fnv1a(src, (size_t) row_bytes, h);
        }
        for (int i = 0; i < n_in; ++i) {
            x[i] = (float) ((h >> (i % 32)) & 0xFF) * 0.001f;
        }
        return h;
    };

    std::vector<float> x((size_t) n_in);
    std::vector<float> y((size_t) n_out);

    // serial
    auto t0 = std::chrono::steady_clock::now();
    double serial_acc = 0;
    for (int s = 0; s < steps; ++s) {
        gather(s, x);
        gemv_f32(W, x.data(), y.data(), n_in, n_out/4);
        serial_acc += y[0];
    }
    const double t_serial = ms_since(t0);

    // pipelined: the gather of step s+1 runs during the GEMV of step s
    std::vector<float> xs[2] = {std::vector<float>((size_t) n_in), std::vector<float>((size_t) n_in)};
    std::atomic<int>     ready[2] = {0, 0};
    std::atomic<bool>    done{false};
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
        done.store(true);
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
    (void) done;

    std::printf("serial %.1f ms, pipelined %.1f ms, saved %.1f%%\n", t_serial, t_pipe, 100.0*(t_serial - t_pipe)/t_serial);
    CHECK(std::fabs(serial_acc - pipe_acc) <= 1e-3f*std::max(1.0f, (float) std::fabs(serial_acc)));
    CHECK(t_pipe < t_serial);

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
