#include "suffix_drafter.h"

#include <algorithm>
#include <array>

namespace {

// Odd 64-bit multiplier for the polynomial rolling hash.
constexpr std::uint64_t kHashBase = 0x9E3779B97F4A7C15ull;

} // namespace

void suffix_drafter::build(const std::vector<int32_t> & tokens) {
    tokens_ = tokens;
    const std::size_t n = tokens_.size();

    // prefix_[i+1] = prefix_[i]*base + token[i], so any n-gram hash is a
    // difference of two prefix hashes times a power of the base.
    prefix_.assign(n + 1, 0);
    for (std::size_t i = 0; i < n; ++i) {
        prefix_[i + 1] = prefix_[i] * kHashBase + (std::uint64_t) (std::uint32_t) tokens_[i];
    }

    std::array<std::uint64_t, max_order + 1> pow{};
    pow[0] = 1;
    for (int k = 1; k <= max_order; ++k) {
        pow[k] = pow[k - 1] * kHashBase;
    }

    // One node per (end position, order) pair.
    std::size_t entries = 0;
    for (std::size_t i = 0; i < n; ++i) {
        entries += std::min<std::size_t>((std::size_t) max_order, i + 1);
    }

    std::size_t cap = 16;
    while (cap < entries * 2) {
        cap <<= 1; // load factor <= 0.5
    }
    mask_ = cap - 1;
    keys_.assign(cap, 0);
    heads_.assign(cap, -1);
    nodes_.clear();
    nodes_.reserve(entries);

    // Positions are inserted in increasing order, so each chain is ordered by
    // decreasing position and its head is the latest occurrence.
    for (std::size_t i = 0; i < n; ++i) {
        const int max_len = (int) std::min<std::size_t>((std::size_t) max_order, i + 1);
        for (int len = 1; len <= max_len; ++len) {
            const std::uint64_t h = prefix_[i + 1] - prefix_[i + 1 - len] * pow[len];
            std::size_t slot = (std::size_t) h & mask_;
            while (heads_[slot] != -1 && keys_[slot] != h) {
                slot = (slot + 1) & mask_;
            }
            keys_[slot] = h;
            nodes_.push_back({(std::uint32_t) i, heads_[slot]});
            heads_[slot] = (std::int32_t) nodes_.size() - 1;
        }
    }
}

std::vector<int32_t> suffix_drafter::draft(const std::vector<int32_t> & tail, int max_draft) const {
    if (max_draft <= 0 || tail.empty() || nodes_.empty()) {
        return {};
    }

    const int max_len = std::min<int>(max_order, (int) tail.size());
    const std::size_t n = tokens_.size();
    const std::size_t t = tail.size();

    // h[len] = hash of the last len tail tokens.
    std::array<std::uint64_t, max_order + 1> pow{};
    std::array<std::uint64_t, max_order + 1> h{};
    pow[0] = 1;
    for (int k = 1; k <= max_len; ++k) {
        pow[k] = pow[k - 1] * kHashBase;
        h[k] = h[k - 1] + (std::uint64_t) (std::uint32_t) tail[t - k] * pow[k - 1];
    }

    // Longest suffix first; a hash hit is verified against the real tokens.
    for (int len = max_len; len >= 1; --len) {
        std::size_t slot = (std::size_t) h[len] & mask_;
        while (heads_[slot] != -1) {
            if (keys_[slot] == h[len]) {
                for (std::int32_t nd = heads_[slot]; nd != -1; nd = nodes_[nd].prev) {
                    const std::uint32_t pos = nodes_[nd].pos;
                    if (pos + 1 >= (std::uint32_t) len && pos + 1 < n &&
                        std::equal(tail.end() - len, tail.end(), tokens_.begin() + (pos + 1 - len))) {
                        const int cnt = (int) std::min<std::size_t>((std::size_t) max_draft, n - 1 - pos);
                        return std::vector<int32_t>(tokens_.begin() + pos + 1,
                                                    tokens_.begin() + pos + 1 + cnt);
                    }
                }
                break; // one slot per key, no other chain to visit
            }
            slot = (slot + 1) & mask_;
        }
    }
    return {};
}

std::size_t suffix_drafter::index_bytes() const {
    return tokens_.capacity() * sizeof(int32_t) + prefix_.capacity() * sizeof(std::uint64_t) +
           keys_.capacity() * sizeof(std::uint64_t) + heads_.capacity() * sizeof(std::int32_t) +
           nodes_.capacity() * sizeof(node);
}
