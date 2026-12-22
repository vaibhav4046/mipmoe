// Checks the tier arenas against the real model inventory and the placement plan.
// usage: arena_test <inventory.txt> [sparse-file]
#include "arena.h"

#include <cstdio>
#include <fstream>
#include <string>

static constexpr uint64_t MiB = 1024ull*1024;

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <inventory.txt> [sparse-file]\n", argv[0]);
        return 1;
    }
    const std::string sparse_path = argc > 2 ? argv[2] : ".mipmoe_work\\arena_test.sparse";

    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }

    placement_table policy;
    policy.add("per_layer_token_embd", placement_tier::nvme, 0);
    policy.add("cache_k",             placement_tier::nvme, 0);
    policy.add("cache_v",             placement_tier::nvme, 0);
    policy.add("cache_idx_k",         placement_tier::nvme, 0);
    policy.add("cache_recr",          placement_tier::host, 0);
    policy.add("ffn_gate_exps",       placement_tier::host, 0);
    policy.add("ffn_up_exps",         placement_tier::host, 0);
    policy.add("ffn_down_exps",       placement_tier::host, 0);

    placement_table accounting;
    std::string name;
    uint64_t bytes = 0;
    while (in >> name >> bytes) {
        accounting.add(name, policy.lookup(name), bytes);
    }

    placement_budget budget;
    budget.vram        = 6144*MiB;
    budget.pinned_host = 2048*MiB;
    budget.host        = 16000*MiB;
    budget.nvme        = 2000000*MiB;

    const placement_plan pl = accounting.plan(256, budget);
    CHECK(pl.fits);

    tier_arena host;
    CHECK(host.open_host(placement_tier::host, pl.used.host));
    CHECK(host.size() == pl.used.host);

    tier_arena nvme;
    CHECK(nvme.open_file(placement_tier::nvme, pl.used.nvme, sparse_path));
    CHECK(nvme.size() == pl.used.nvme);

    bool aligned = true;
    bool inside  = true;
    bool distinct = true;
    for (size_t i = 0; i < pl.entries.size(); ++i) {
        const auto & e = pl.entries[i];
        aligned = aligned && e.offset % 256 == 0;
        tier_arena & a = e.tier == placement_tier::nvme ? nvme : host;
        inside = inside && e.offset + e.bytes <= a.size();
        for (size_t j = 0; j < i; ++j) {
            const auto & o = pl.entries[j];
            if (o.tier == e.tier) {
                distinct = distinct && (e.offset >= o.offset + o.bytes || o.offset >= e.offset + e.bytes);
            }
        }
    }
    CHECK(aligned);
    CHECK(inside);
    CHECK(distinct);

    // the NVMe arena is backed by the file: write and read back the first byte of every NVMe tensor
    bool rw = true;
    uint64_t n_nvme = 0;
    for (const auto & e : pl.entries) {
        if (e.tier != placement_tier::nvme || e.bytes == 0) {
            continue;
        }
        uint8_t * p = nvme.at(e.offset);
        rw = rw && p != nullptr;
        if (p) {
            p[0] = 0xA5;
            rw = rw && p[0] == 0xA5;
        }
        n_nvme++;
    }
    std::printf("nvme tensors written: %llu\n", (unsigned long long) n_nvme);
    CHECK(rw);
    CHECK(nvme.at(pl.used.nvme) == nullptr); // one past the end

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
