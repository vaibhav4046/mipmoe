// INT4 indexer keys and a two-level scan: exact top-k with Cauchy-Schwarz
// pruning, so only the promising blocks are read.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct indexer_keys {
    int32_t n     = 0; // positions
    int32_t dim   = 0;
    int32_t block = 0; // positions per block

    std::vector<uint8_t>  q;       // INT4, two values per byte, value - 8
    std::vector<float>    scale;   // one scale per position
    std::vector<float>    mean;     // per block, mean key (dim floats)
    std::vector<float>    max_dev;  // per block, max l2 distance of a key from the mean
    int32_t               n_blocks = 0;

    size_t key_bytes() const { return (size_t) n*dim/2; }
};

inline int8_t indexer_get(const indexer_keys & k, int32_t pos, int32_t i) {
    const uint8_t b = k.q[(size_t) pos*k.dim/2 + i/2];
    const int v = (i & 1) ? (b >> 4) : (b & 0xF);
    return (int8_t) (v - 8);
}

// packs one f32 key row into INT4 with a per-row scale
inline void indexer_row_pack(const float * row, int32_t dim, uint8_t * dst, float & scale) {
    float amax = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        amax = std::max(amax, std::fabs(row[i]));
    }
    scale = amax > 0.0f ? amax/7.0f : 1.0f;
    std::memset(dst, 0, (size_t) dim/2);
    for (int32_t i = 0; i < dim; ++i) {
        int v = (int) std::lround(row[i]/scale);
        v = std::max(-8, std::min(7, v));
        const uint8_t nib = (uint8_t) (v + 8);
        if (i & 1) {
            dst[i/2] |= (uint8_t) (nib << 4);
        } else {
            dst[i/2] |= nib;
        }
    }
}

inline void indexer_row_unpack(const uint8_t * src, float scale, int32_t dim, float * row) {
    for (int32_t i = 0; i < dim; ++i) {
        const int v = (i & 1) ? (src[i/2] >> 4) : (src[i/2] & 0xF);
        row[i] = (float) (v - 8) * scale;
    }
}

// keys: [n, dim] f32, quantized to INT4 with a per-position scale
inline void indexer_build(indexer_keys & k, const float * keys, int32_t n, int32_t dim, int32_t block) {
    k.n = n;
    k.dim = dim;
    k.block = block;
    k.n_blocks = (n + block - 1)/block;
    k.q.resize((size_t) n*dim/2);
    k.scale.resize(n);
    k.mean.resize((size_t) k.n_blocks*dim);
    k.max_dev.assign(k.n_blocks, 0.0f);
    for (int32_t p = 0; p < n; ++p) {
        const float * row = keys + (size_t) p*dim;
        float amax = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            amax = std::max(amax, std::fabs(row[i]));
        }
        const float s = amax > 0.0f ? amax/7.0f : 1.0f;
        k.scale[p] = s;
        for (int32_t i = 0; i < dim; ++i) {
            int v = (int) std::lround(row[i]/s);
            v = std::max(-8, std::min(7, v));
            const uint8_t nib = (uint8_t) (v + 8);
            uint8_t & b = k.q[(size_t) p*dim/2 + i/2];
            if (i & 1) {
                b = (uint8_t) ((b & 0x0F) | (nib << 4));
            } else {
                b = (uint8_t) ((b & 0xF0) | nib);
            }
        }
    }
    // block summaries from the stored (quantized) values, so they bound exactly
    for (int32_t b = 0; b < k.n_blocks; ++b) {
        const int32_t begin = b*k.block;
        const int32_t end   = std::min(n, begin + k.block);
        float * m = k.mean.data() + (size_t) b*dim;
        std::memset(m, 0, sizeof(float)*dim);
        for (int32_t p = begin; p < end; ++p) {
            for (int32_t i = 0; i < dim; ++i) {
                m[i] += (float) indexer_get(k, p, i) * k.scale[p];
            }
        }
        for (int32_t i = 0; i < dim; ++i) {
            m[i] /= (float) (end - begin);
        }
        for (int32_t p = begin; p < end; ++p) {
            float dev = 0.0f;
            for (int32_t i = 0; i < dim; ++i) {
                const float d = (float) indexer_get(k, p, i) * k.scale[p] - m[i];
                dev += d*d;
            }
            k.max_dev[b] = std::max(k.max_dev[b], std::sqrt(dev));
        }
    }
}

inline float indexer_dot(const indexer_keys & k, int32_t pos, const float * q) {
    int32_t acc = 0;
    for (int32_t i = 0; i < k.dim; ++i) {
        acc += indexer_get(k, pos, i) * (int32_t) q[i];
    }
    return (float) acc * k.scale[pos];
}

// exact scores of every position, returns the bytes of keys read
inline uint64_t indexer_scan_full(const indexer_keys & k, const float * q, float * scores) {
    for (int32_t p = 0; p < k.n; ++p) {
        scores[p] = indexer_dot(k, p, q);
    }
    return k.key_bytes();
}

// exact top-k with a block-mean + max-deviation bound:
// dot(q,k) <= dot(q,mean_b) + ||q|| * max_dev_b, so a block is skipped when
// that bound cannot beat the current k-th best
inline uint64_t indexer_scan_two_level(const indexer_keys & k, const float * q, int top,
        int32_t * ids, int32_t * scores_out) {
    float q_norm2 = 0.0f;
    for (int32_t i = 0; i < k.dim; ++i) {
        q_norm2 += q[i]*q[i];
    }
    const float q_norm = std::sqrt(q_norm2);

    struct cand { float bound; int32_t b; };
    std::vector<cand> blocks(k.n_blocks);
    for (int32_t b = 0; b < k.n_blocks; ++b) {
        const float * m = k.mean.data() + (size_t) b*k.dim;
        float dot = 0.0f;
        for (int32_t i = 0; i < k.dim; ++i) {
            dot += q[i]*m[i];
        }
        blocks[b] = {dot + q_norm*k.max_dev[b], b};
    }
    std::sort(blocks.begin(), blocks.end(), [](const cand & x, const cand & y) { return x.bound > y.bound; });

    std::vector<std::pair<float, int32_t>> best;
    uint64_t bytes = 0;
    for (const cand & c : blocks) {
        // the k-th best so far, -inf until k are found
        const float kth = best.size() >= (size_t) top ? best[top - 1].first : -INFINITY;
        if (c.bound <= kth) {
            break; // every remaining block is bounded below the k-th best
        }
        const int32_t begin = c.b*k.block;
        const int32_t end   = std::min(k.n, begin + k.block);
        for (int32_t p = begin; p < end; ++p) {
            best.emplace_back(indexer_dot(k, p, q), p);
        }
        bytes += (uint64_t) (end - begin)*k.dim/2;
        std::partial_sort(best.begin(), best.begin() + std::min<size_t>(top, best.size()), best.end(),
                [](const auto & x, const auto & y) { return x.first > y.first; });
        if (best.size() > (size_t) top) {
            best.resize(top);
        }
    }
    for (int i = 0; i < top && i < (int) best.size(); ++i) {
        ids[i] = best[i].second;
        if (scores_out) {
            scores_out[i] = i;
        }
    }
    return bytes;
}
