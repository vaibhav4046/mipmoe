// Loads a sample of the real model's tensors into the placement arenas and
// verifies them against the shard files.
// usage: model_store_test <inventory.txt> <shard0> [shard1 ...]
#include "arena.h"

#include <algorithm>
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

struct tensor_line {
    std::string name;
    uint64_t    bytes;
    int         shard;
    uint64_t    offset;
};

static bool verify(const std::string & path, uint64_t offset, const uint8_t * p, size_t size) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    in.seekg((std::streamoff) offset);
    std::vector<char> buf(1 << 20);
    size_t done = 0;
    while (done < size) {
        const size_t n = std::min(buf.size(), size - done);
        in.read(buf.data(), (std::streamsize) n);
        if ((size_t) in.gcount() != n || std::memcmp(buf.data(), p + done, n) != 0) {
            return false;
        }
        done += n;
    }
    return true;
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
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    std::vector<tensor_line> lines;
    tensor_line t;
    while (in >> t.name >> t.bytes >> t.shard >> t.offset) {
        lines.push_back(t);
    }
    CHECK(!lines.empty());
    CHECK((int) shards.size() >= 1);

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
    for (const auto & l : lines) {
        accounting.add(l.name, policy.lookup(l.name), l.bytes);
    }

    placement_budget budget;
    budget.vram        = 6144*MiB;
    budget.pinned_host = 2048*MiB;
    budget.host        = 16000*MiB;
    budget.nvme        = 2000000*MiB;

    const placement_plan pl = accounting.plan(256, budget);
    CHECK(pl.fits);
    CHECK(pl.entries.size() == lines.size());

    tier_arena host;
    tier_arena nvme;
    CHECK(host.open_host(placement_tier::host, pl.used.host));
    CHECK(nvme.open_file(placement_tier::nvme, pl.used.nvme, ".mipmoe_work\\model_store_test.sparse"));

    // a sample that keeps the run short: 1 KiB to 32 MiB, every 50th
    std::vector<size_t> sel;
    size_t seen = 0;
    uint64_t sel_bytes = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].bytes >= 1024 && lines[i].bytes <= 32*MiB && seen++ % 50 == 0) {
            sel.push_back(i);
            sel_bytes += lines[i].bytes;
        }
    }
    std::printf("selected %llu tensors, %.1f MiB\n", (unsigned long long) sel.size(), sel_bytes/(double) MiB);
    CHECK(sel.size() >= 4);

    size_t loaded = 0;
    for (const size_t i : sel) {
        const tensor_line & l = lines[i];
        const placement_plan_entry & e = pl.entries[i];
        tier_arena & a = e.tier == placement_tier::nvme ? nvme : host;
        uint8_t * p = a.at(e.offset);
        CHECK(p != nullptr);
        if (p == nullptr) {
            continue;
        }
        CHECK(a.commit(e.offset, e.bytes));
        std::ifstream src(shards[l.shard], std::ios::binary);
        src.seekg((std::streamoff) l.offset);
        src.read((char *) p, (std::streamsize) l.bytes);
        if ((uint64_t) src.gcount() == l.bytes) {
            loaded++;
        }
    }
    CHECK(loaded == sel.size());

    // all loaded first, then verified, so overlapping arena offsets would show
    size_t verified = 0;
    for (const size_t i : sel) {
        const tensor_line & l = lines[i];
        const placement_plan_entry & e = pl.entries[i];
        tier_arena & a = e.tier == placement_tier::nvme ? nvme : host;
        if (verify(shards[l.shard], l.offset, a.at(e.offset), (size_t) l.bytes)) {
            verified++;
        }
    }
    CHECK(verified == sel.size());

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
