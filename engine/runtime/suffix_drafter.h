// Zero-VRAM prompt-suffix drafter: a host-RAM index over the active token
// context (n-gram hashes with collision chains) that proposes exact-match
// draft tokens for speculative decoding. No CUDA, no device memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

class suffix_drafter {
public:
    // Longest suffix length considered; also the max n-gram order indexed.
    static constexpr int max_order = 8;

    void build(const std::vector<int32_t> & tokens);

    // Drafts the tokens that followed the longest suffix of tail seen in the
    // context, up to max_draft. Empty when no suffix of tail was seen.
    std::vector<int32_t> draft(const std::vector<int32_t> & tail, int max_draft) const;

    // Host memory held by the index, in bytes.
    std::size_t index_bytes() const;

private:
    struct node {
        std::uint32_t pos;  // end position of the n-gram in the context
        std::int32_t  prev; // previous node on the same hash chain, -1 if none
    };

    std::vector<int32_t>  tokens_;
    std::vector<std::uint64_t> prefix_; // polynomial prefix hashes of tokens_
    std::vector<std::uint64_t> keys_;   // open-addressing slot keys
    std::vector<std::int32_t>  heads_;  // chain head per slot, -1 if empty
    std::vector<node>     nodes_;
    std::size_t           mask_ = 0;
};
