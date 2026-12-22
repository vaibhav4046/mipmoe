// Applies a placement policy to the real tensor inventory of the model and checks
// the tiers against the device budgets.
// usage: placement_report <inventory.txt>
//   inventory.txt: one "name nbytes" line per tensor (scripts/gguf_tensor_inventory.py)
#include "placement.h"

#include <cstdio>
#include <fstream>
#include <sstream>

static constexpr uint64_t MiB = 1024ull*1024;

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <inventory.txt>\n", argv[0]);
        return 1;
    }
    std::ifstream in(argv[1]);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }

    // the policy: PLE and KV on NVMe, experts on the host, everything else in VRAM
    placement_table tab;
    tab.add("per_layer_token_embd", placement_tier::nvme, 0);
    tab.add("cache_k",             placement_tier::nvme, 0);
    tab.add("cache_v",             placement_tier::nvme, 0);
    tab.add("cache_idx_k",         placement_tier::nvme, 0);
    tab.add("cache_recr",          placement_tier::host, 0);
    tab.add("ffn_gate_exps",       placement_tier::host, 0);
    tab.add("ffn_up_exps",         placement_tier::host, 0);
    tab.add("ffn_down_exps",       placement_tier::host, 0);

    placement_budget budget;
    budget.vram        = 6144*MiB;
    budget.pinned_host = 2048*MiB;
    budget.host        = 16000*MiB;
    budget.nvme        = 2000000*MiB;

    uint64_t n_tensors = 0;
    uint64_t n_total   = 0;
    placement_table accounting;
    std::string name;
    uint64_t bytes = 0;
    while (in >> name >> bytes) {
        accounting.add(name, tab.lookup(name), bytes);
        n_total += bytes;
        n_tensors++;
    }

    const placement_report rep = accounting.validate(budget);
    std::printf("tensors=%llu total=%.1f MiB fits=%d\n", (unsigned long long) n_tensors, n_total/(double) MiB, (int) rep.fits);
    for (placement_tier t : {placement_tier::vram, placement_tier::pinned_host, placement_tier::host, placement_tier::nvme}) {
        std::printf("  %-12s used %8.1f MiB  budget %8.1f MiB%s\n", placement_tier_name(t),
                rep.used.at(t)/(double) MiB, rep.budget.at(t)/(double) MiB, rep.used.at(t) > rep.budget.at(t) ? "  OVER" : "");
    }
    const placement_plan pl = accounting.plan(256, budget);
    std::printf("aligned plan (256 B): fits=%d\n", (int) pl.fits);
    for (placement_tier t : {placement_tier::vram, placement_tier::pinned_host, placement_tier::host, placement_tier::nvme}) {
        std::printf("  %-12s arena %8.1f MiB\n", placement_tier_name(t), pl.used.at(t)/(double) MiB);
    }
    return rep.fits ? 0 : 1;
}
