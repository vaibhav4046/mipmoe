// Checks placement_table against the measured inventory of Qwen4-35B-A3B IQ2_XXS
// on 16 GB RAM / 6 GB VRAM (see docs/PHASE0_EXECUTION_LOG.md).
#include "placement.h"

#include <cstdio>
#include <cstring>
#include <map>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

static constexpr uint64_t MiB = 1024ull*1024;

int main() {
    // measured tensor groups
    const uint64_t dense    = 1699*MiB;   // CUDA0 model buffer at 45-token context
    const uint64_t experts  = 8880*MiB;   // host experts, without the nextn block
    const uint64_t ple      = 10987*MiB;  // per_layer_token_embd
    const uint64_t kv_attn  = 5760*MiB;   // 10 full-attention layers, q4_0 K+V
    const uint64_t kv_idx   = 1440*MiB;   // indexer keys
    const uint64_t kv_recr  =   63*MiB;   // recurrent state

    placement_table tab;
    tab.add("blk.",           placement_tier::host, experts);
    tab.add("ple_table",      placement_tier::nvme, ple);
    // current engine: -nkvo keeps the attention KV in host memory
    tab.add("cache_k",        placement_tier::host, kv_attn/2);
    tab.add("cache_v",        placement_tier::host, kv_attn/2);
    tab.add("cache_idx_k",    placement_tier::host, kv_idx);
    tab.add("cache_recr",     placement_tier::host, kv_recr);
    tab.add("output.weight",  placement_tier::vram, 208*MiB);
    tab.add("blk.0.attn_q.weight", placement_tier::vram, 5*MiB);

    // longest match wins
    CHECK(tab.lookup("blk.0.attn_q.weight") == placement_tier::vram);
    CHECK(tab.lookup("blk.12.ffn_gate_exps.weight") == placement_tier::host);
    CHECK(tab.lookup("ple_table") == placement_tier::nvme);
    CHECK(tab.lookup("something_else") == placement_tier::vram);

    // the 1M context does not fit: expert working set plus KV on the host is over 16 GiB
    placement_budget real;
    real.vram        = 6144*MiB;
    real.pinned_host = 2048*MiB;
    real.host        = 16000*MiB;
    real.nvme        = 1000000*MiB;
    placement_report rep = tab.validate(real);
    std::printf("used: vram=%llu MiB host=%llu MiB pinned=%llu MiB nvme=%llu MiB fits=%d\n",
            (unsigned long long) (rep.used.vram/MiB), (unsigned long long) (rep.used.host/MiB),
            (unsigned long long) (rep.used.pinned_host/MiB), (unsigned long long) (rep.used.nvme/MiB), (int) rep.fits);
    CHECK(!rep.fits);
    CHECK(rep.over.size() == 1 && rep.over[0] == placement_tier::host);

    // putting the attention KV on NVMe and keeping the experts on the host fits
    placement_table tab2;
    tab2.add("blk.",        placement_tier::host, experts);
    tab2.add("ple_table",   placement_tier::nvme, ple + kv_attn + kv_idx + kv_recr);
    tab2.add("output.weight", placement_tier::vram, 208*MiB);
    placement_report rep2 = tab2.validate(real);
    std::printf("used: vram=%llu MiB host=%llu MiB nvme=%llu MiB fits=%d\n",
            (unsigned long long) (rep2.used.vram/MiB), (unsigned long long) (rep2.used.host/MiB),
            (unsigned long long) (rep2.used.nvme/MiB), (int) rep2.fits);
    CHECK(rep2.fits);

    // the aligned arena plan is non-overlapping and aligned
    const uint64_t alignment = 256;
    placement_plan pl = tab2.plan(alignment, real);
    CHECK(pl.fits);
    CHECK(pl.entries.size() == 3);

    bool aligned = true;
    for (const auto & e : pl.entries) {
        aligned = aligned && e.offset % alignment == 0 && e.offset + e.bytes <= pl.used.at(e.tier);
    }
    CHECK(aligned);
    // entries of one tier, in plan order, do not overlap
    std::map<placement_tier, uint64_t> end;
    bool disjoint = true;
    for (const auto & e : pl.entries) {
        auto it = end.find(e.tier);
        if (it != end.end()) {
            disjoint = disjoint && e.offset >= it->second;
        }
        end[e.tier] = e.offset + e.bytes;
    }
    CHECK(disjoint);

    // alignment padding is accounted for: the host arena is at least the expert bytes
    CHECK(pl.used.host >= experts);

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
