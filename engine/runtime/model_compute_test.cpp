// Runs a GEMV over a tensor loaded in its placement arena and checks that the
// result equals the same GEMV over the tensor read straight from the shard file.
// usage: model_compute_test <inventory.txt> <shard0> [shard1 ...]
#include "arena.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr uint64_t MiB = 1024ull*1024;

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

// y[o] = sum_i W[o*n_in + i] * x[i], rows contiguous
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

// the same dot with the loop nest exchanged, as an independent check
static float dot_colmajor(const float * W, const float * x, int n_in, int o) {
    float acc = 0.0f;
    for (int i = 0; i < n_in; ++i) {
        acc = std::fmaf(W[(size_t) o * n_in + i], x[i], acc);
    }
    return acc;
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
    if (!in) {
        return 1;
    }
    struct line_t { std::string name; uint64_t bytes; int shard; uint64_t offset; };
    std::vector<line_t> lines;
    line_t l;
    while (in >> l.name >> l.bytes >> l.shard >> l.offset) {
        lines.push_back(l);
    }

    // the f32 router weight of layer 0: hidden 2048 columns
    const std::string target = "blk.0.ffn_gate_inp.weight";
    size_t target_i = lines.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].name == target) {
            target_i = i;
        }
    }
    CHECK(target_i < lines.size());
    if (target_i >= lines.size()) {
        return 1;
    }
    const line_t & tl = lines[target_i];
    const int n_in = 2048;
    CHECK(tl.bytes % (4ull*n_in) == 0);
    const int n_out = (int) (tl.bytes/(4ull*n_in));

    placement_table policy;
    policy.add("per_layer_token_embd", placement_tier::nvme, 0);
    policy.add("cache_k",             placement_tier::nvme, 0);
    policy.add("cache_v",             placement_tier::nvme, 0);
    policy.add("cache_idx_k",         placement_tier::nvme, 0);
    policy.add("cache_recr",          placement_tier::host, 0);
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
    const placement_plan_entry & pe = pl.entries[target_i];
    CHECK(pe.tier == placement_tier::vram);

    tier_arena vram;
    CHECK(vram.open_host(placement_tier::vram, pl.used.vram));
    CHECK(vram.commit(pe.offset, pe.bytes));

    std::ifstream src(shards[tl.shard], std::ios::binary);
    src.seekg((std::streamoff) tl.offset);
    src.read((char *) vram.at(pe.offset), (std::streamsize) tl.bytes);
    CHECK((uint64_t) src.gcount() == tl.bytes);

    // the same tensor read without the arena
    std::vector<float> ref((size_t) tl.bytes/4);
    src.clear();
    src.seekg((std::streamoff) tl.offset);
    src.read((char *) ref.data(), (std::streamsize) tl.bytes);
    CHECK((uint64_t) src.gcount() == tl.bytes);

    const float * W = (const float *) vram.at(pe.offset);
    std::vector<float> x((size_t) n_in);
    for (int i = 0; i < n_in; ++i) {
        x[i] = std::sin(0.01f*i)*0.5f;
    }
    std::vector<float> y((size_t) n_out);
    std::vector<float> y_ref((size_t) n_out);
    gemv_f32(W,     x.data(), y.data(),     n_in, n_out);
    gemv_f32(ref.data(), x.data(), y_ref.data(), n_in, n_out);

    float max_diff = 0.0f;
    for (int o = 0; o < n_out; ++o) {
        max_diff = std::max(max_diff, std::fabs(y[o] - y_ref[o]));
    }
    std::printf("n_out=%d max|arena-ref|=%.3g\n", n_out, max_diff);
    CHECK(max_diff == 0.0f);

    // independent loop order on three rows
    bool col_matches = true;
    for (int o : {0, 1, n_out/2}) {
        const float d = dot_colmajor(W, x.data(), n_in, o);
        col_matches = col_matches && std::fabs(d - y[o]) <= 1e-4f*std::max(1.0f, std::fabs(d));
    }
    CHECK(col_matches);

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
