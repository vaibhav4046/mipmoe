// Two-level hierarchical INT4 indexer scan: superblock -> block -> keys.
// Level 1 (block) is the mean + max deviation summary from indexer_scan.h.
// Level 2 (superblock, blocks_per_super blocks) stores the mean of the block
// means, the max deviation of a block mean from it, and the max key
// deviation inside those blocks. For a key k in block b of superblock s:
//   ||k - mean_s|| <= ||k - mean_b|| + ||mean_b - mean_s||
//                 <= max_key_dev_s + max_mean_dev_s
// so dot(q,k) <= dot(q,mean_s) + ||q||*(max_mean_dev_s + max_key_dev_s).
// The scan bounds superblocks first, then blocks, then reads keys only in
// the surviving blocks.
#pragma once

#include "indexer_scan.h"

#include <functional>
#include <queue>

struct indexer_hier {
    indexer_keys base;              // INT4 keys + level-1 block summaries
    int32_t blocks_per_super = 16;
    int32_t n_supers = 0;

    std::vector<float> super_mean;         // [n_supers, dim]
    std::vector<float> super_max_mean_dev; // [n_supers] max ||mean_b - mean_s||
    std::vector<float> super_max_key_dev;  // [n_supers] max max_dev_b

    size_t level1_bytes() const {
        return (base.mean.size() + base.max_dev.size())*sizeof(float);
    }
    size_t level2_bytes() const {
        return (super_mean.size() + super_max_mean_dev.size() + super_max_key_dev.size())*sizeof(float);
    }
};

inline void indexer_hier_build(indexer_hier & h, const float * keys, int32_t n, int32_t dim,
        int32_t block, int32_t blocks_per_super) {
    indexer_build(h.base, keys, n, dim, block);
    h.blocks_per_super = blocks_per_super;
    h.n_supers = (h.base.n_blocks + blocks_per_super - 1)/blocks_per_super;
    h.super_mean.assign((size_t) h.n_supers*dim, 0.0f);
    h.super_max_mean_dev.assign(h.n_supers, 0.0f);
    h.super_max_key_dev.assign(h.n_supers, 0.0f);
    for (int32_t s = 0; s < h.n_supers; ++s) {
        const int32_t b0 = s*blocks_per_super;
        const int32_t b1 = std::min(h.base.n_blocks, b0 + blocks_per_super);
        float * ms = h.super_mean.data() + (size_t) s*dim;
        // mean of the block means, weighted by block length
        int64_t total = 0;
        for (int32_t b = b0; b < b1; ++b) {
            const int32_t len = std::min(h.base.n, (b + 1)*h.base.block) - b*h.base.block;
            const float * mb = h.base.mean.data() + (size_t) b*dim;
            for (int32_t i = 0; i < dim; ++i) {
                ms[i] += (float) len*mb[i];
            }
            total += len;
        }
        for (int32_t i = 0; i < dim; ++i) {
            ms[i] /= (float) total;
        }
        for (int32_t b = b0; b < b1; ++b) {
            const float * mb = h.base.mean.data() + (size_t) b*dim;
            float d2 = 0.0f;
            for (int32_t i = 0; i < dim; ++i) {
                const float d = mb[i] - ms[i];
                d2 += d*d;
            }
            h.super_max_mean_dev[s] = std::max(h.super_max_mean_dev[s], std::sqrt(d2));
            h.super_max_key_dev[s]  = std::max(h.super_max_key_dev[s],  h.base.max_dev[b]);
        }
    }
}

// exact top-k over the hierarchy, returns the bytes of keys read.
// level1_bytes / level2_bytes report the summary bytes touched.
inline uint64_t indexer_scan_hier(const indexer_hier & h, const float * q, int top,
        int32_t * ids, float * scores_out,
        uint64_t * level1_bytes = nullptr, uint64_t * level2_bytes = nullptr) {
    const int32_t dim = h.base.dim;
    float q_norm2 = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        q_norm2 += q[i]*q[i];
    }
    const float q_norm = std::sqrt(q_norm2);

    // min-heap of the best scores, so the k-th best is the root once full
    std::priority_queue<std::pair<float, int32_t>,
            std::vector<std::pair<float, int32_t>>,
            std::greater<std::pair<float, int32_t>>> best;
    auto kth = [&]() { return best.size() >= (size_t) top ? best.top().first : -INFINITY; };

    struct cand { float bound; int32_t idx; };
    std::vector<cand> supers((size_t) h.n_supers);
    for (int32_t s = 0; s < h.n_supers; ++s) {
        const float * m = h.super_mean.data() + (size_t) s*dim;
        float dot = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            dot += q[i]*m[i];
        }
        supers[s] = {dot + q_norm*(h.super_max_mean_dev[s] + h.super_max_key_dev[s]), s};
    }
    std::sort(supers.begin(), supers.end(),
            [](const cand & x, const cand & y) { return x.bound > y.bound; });

    std::vector<cand> blocks((size_t) h.blocks_per_super);
    uint64_t bytes = 0;
    uint64_t l1 = 0;
    for (const cand & cs : supers) {
        if (cs.bound <= kth()) {
            break; // every remaining superblock is bounded below the k-th best
        }
        const int32_t b0 = cs.idx*h.blocks_per_super;
        const int32_t b1 = std::min(h.base.n_blocks, b0 + h.blocks_per_super);
        int32_t nb = 0;
        for (int32_t b = b0; b < b1; ++b) {
            const float * m = h.base.mean.data() + (size_t) b*dim;
            float dot = 0.0f;
            for (int32_t i = 0; i < dim; ++i) {
                dot += q[i]*m[i];
            }
            blocks[nb++] = {dot + q_norm*h.base.max_dev[b], b};
        }
        l1 += (uint64_t) nb*(dim + 1)*sizeof(float);
        std::sort(blocks.begin(), blocks.begin() + nb,
                [](const cand & x, const cand & y) { return x.bound > y.bound; });
        for (int32_t t = 0; t < nb; ++t) {
            if (blocks[t].bound <= kth()) {
                break; // the rest of this superblock cannot beat the k-th best
            }
            const int32_t begin = blocks[t].idx*h.base.block;
            const int32_t end   = std::min(h.base.n, begin + h.base.block);
            for (int32_t p = begin; p < end; ++p) {
                best.emplace(indexer_dot(h.base, p, q), p);
                if (best.size() > (size_t) top) {
                    best.pop();
                }
            }
            bytes += (uint64_t) (end - begin)*dim/2;
        }
    }

    std::vector<std::pair<float, int32_t>> out;
    out.reserve(best.size());
    while (!best.empty()) {
        out.push_back(best.top());
        best.pop();
    }
    std::sort(out.begin(), out.end(),
            [](const auto & x, const auto & y) { return x.first > y.first; });
    for (int i = 0; i < top && i < (int) out.size(); ++i) {
        ids[i] = out[i].second;
        if (scores_out) {
            scores_out[i] = out[i].first;
        }
    }
    if (level1_bytes) { *level1_bytes = l1; }
    if (level2_bytes) { *level2_bytes = (uint64_t) h.n_supers*(dim + 2)*sizeof(float); }
    return bytes;
}
