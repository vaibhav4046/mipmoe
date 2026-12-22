// Explicit tensor placement: every tensor of the runtime gets one memory tier and
// the table checks the tiers against the device budgets.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

enum class placement_tier {
    vram,
    pinned_host,
    host,
    nvme,
};

inline const char * placement_tier_name(placement_tier t) {
    switch (t) {
        case placement_tier::vram:        return "vram";
        case placement_tier::pinned_host: return "pinned_host";
        case placement_tier::host:        return "host";
        case placement_tier::nvme:        return "nvme";
    }
    return "?";
}

struct placement_budget {
    uint64_t vram        = 0;
    uint64_t pinned_host = 0;
    uint64_t host        = 0;
    uint64_t nvme        = 0;

    uint64_t & at(placement_tier t) {
        switch (t) {
            case placement_tier::vram:        return vram;
            case placement_tier::pinned_host: return pinned_host;
            case placement_tier::host:        return host;
            case placement_tier::nvme:        return nvme;
        }
        return nvme;
    }
    uint64_t at(placement_tier t) const {
        return const_cast<placement_budget *>(this)->at(t);
    }
};

struct placement_report {
    placement_budget used;
    placement_budget budget;
    bool             fits = true;
    std::vector<placement_tier> over;
};

struct placement_entry {
    std::string    name;
    placement_tier tier;
    uint64_t       bytes;
};

struct placement_plan_entry {
    std::string    name;
    placement_tier tier;
    uint64_t       offset;
    uint64_t       bytes;
};

struct placement_plan {
    std::vector<placement_plan_entry> entries;
    placement_budget used;   // arena bytes per tier after alignment
    bool             fits = true;
    std::vector<placement_tier> over;
};

// Entries match anywhere in the name, the longest match wins, so "cache_idx_k"
// overrides "cache_k" and "blk.3." overrides "blk.".
class placement_table {
public:
    void add(std::string name, placement_tier tier, uint64_t bytes) {
        entries_.push_back({std::move(name), tier, bytes});
    }

    placement_tier lookup(const std::string & name) const {
        placement_tier res = placement_tier::vram;
        size_t best = 0;
        for (const auto & e : entries_) {
            if (e.name.size() >= best && name.find(e.name) != std::string::npos) {
                best = e.name.size();
                res  = e.tier;
            }
        }
        return res;
    }

    // sums the entries per tier and reports the tiers over budget
    placement_report validate(const placement_budget & budget) const {
        placement_report rep;
        rep.budget = budget;
        for (const auto & e : entries_) {
            rep.used.at(e.tier) += e.bytes;
        }
        for (placement_tier t : {placement_tier::vram, placement_tier::pinned_host, placement_tier::host, placement_tier::nvme}) {
            if (rep.used.at(t) > rep.budget.at(t)) {
                rep.fits = false;
                rep.over.push_back(t);
            }
        }
        return rep;
    }

    // assigns every entry an aligned offset in the arena of its tier
    placement_plan plan(uint64_t align, const placement_budget & budget) const {
        placement_plan p;
        if (align == 0) {
            align = 1;
        }
        for (const auto & e : entries_) {
            uint64_t & off = p.used.at(e.tier);
            off = (off + align - 1) / align * align;
            p.entries.push_back({e.name, e.tier, off, e.bytes});
            off += e.bytes;
        }
        for (placement_tier t : {placement_tier::vram, placement_tier::pinned_host, placement_tier::host, placement_tier::nvme}) {
            if (p.used.at(t) > budget.at(t)) {
                p.fits = false;
                p.over.push_back(t);
            }
        }
        return p;
    }

private:
    std::vector<placement_entry> entries_;
};
