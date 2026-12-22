// KVQSA "64 MiB" indexer: a clean-room model of the qsa-glimmer 4-token NoPE
// index block layout, its F16 entry format, and the pinned recent window,
// reconstructed only from the public KVQSA README, engine patch, and GGUF
// packer (see docs/KVQSA_REA.md). Header-only, no engine integration.
//
// Extracted geometry:
//   index dim 128, one KV head, F16, NoPE       -> 256 B per token key
//   block ratio 4: mean of 4 keys, then RMSNorm -> 256 B per 4-token block
//   pooled block index                         -> 0.0625 KiB per token
//   1,048,576 tokens                           -> 64 MiB (+1 guard block)
//   top_k 2048 blocks scored, pin_recent 12288 tokens
//
// The model is independent of any engine code: it is the byte layout plus the
// access split (a pinned ring for the recent window, host storage for older
// entries).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kvqsa {

// ---- extracted constants ------------------------------------------------

inline constexpr int32_t kIndexDim   = 128;   // indexer key length
inline constexpr int32_t kIndexHeads = 4;     // query heads sharing one KV head
inline constexpr int32_t kBlockRatio = 4;     // tokens pooled per index block
inline constexpr int32_t kTopK       = 2048;  // blocks scored by default
inline constexpr int32_t kPinRecent  = 12288; // tokens pinned by default
inline constexpr int32_t kEntryBytes = kIndexDim * 2; // F16

// ---- F16 entry format ---------------------------------------------------

// IEEE 754 binary16, round to nearest even. Finite overflow saturates to the
// largest finite half instead of producing infinity.
inline uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mag  = x & 0x7FFFFFFFu;

    if (mag >= 0x7F800000u) { // inf or nan
        return (uint16_t) (sign | (mag > 0x7F800000u ? 0x7E00u : 0x7C00u));
    }
    if (mag >= 0x47800000u) { // above the half range
        return (uint16_t) (sign | 0x7BFFu);
    }

    const uint32_t exp  = mag >> 23;
    const uint32_t mant = mag & 0x7FFFFFu;
    const int32_t  e16  = (int32_t) exp - 127 + 15;

    if (e16 <= 0) { // subnormal or zero
        if (e16 < -10) {
            return (uint16_t) sign;
        }
        const uint32_t full  = mant | 0x800000u;
        const int32_t  shift = 14 - e16;
        uint32_t       m     = full >> shift;
        const uint32_t rem   = full & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) {
            ++m;
        }
        return (uint16_t) (sign | m);
    }

    // normal: round the 23-bit mantissa down to 10 bits
    uint32_t m   = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t e   = (uint32_t) e16;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) {
            m = 0;
            ++e;
            if (e >= 31u) {
                return (uint16_t) (sign | 0x7BFFu);
            }
        }
    }
    return (uint16_t) (sign | (e << 10) | m);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;

    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else { // subnormal: normalize the 10-bit mantissa
            uint32_t e = 0;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++e;
            }
            m &= 0x3FFu;
            x = sign | ((127u - 15u - e + 1u) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof f);
    return f;
}

// One token's index key entry: 128 f32 values packed as 128 little-endian
// F16 values (256 bytes).
inline void pack_entry(const float * row, uint8_t * dst) {
    for (int32_t i = 0; i < kIndexDim; ++i) {
        const uint16_t h = f32_to_f16_bits(row[i]);
        dst[2 * i]     = (uint8_t) (h & 0xFFu);
        dst[2 * i + 1] = (uint8_t) (h >> 8);
    }
}

inline void unpack_entry(const uint8_t * src, float * row) {
    for (int32_t i = 0; i < kIndexDim; ++i) {
        const uint16_t h = (uint16_t) (src[2 * i] | ((uint16_t) src[2 * i + 1] << 8));
        row[i] = f16_bits_to_f32(h);
    }
}

// ---- block pooling ------------------------------------------------------

// RMSNorm epsilon: the upstream engine patch passes the model's own hparams.f_norm_rms_eps to build_norm.
// Our Qwen4 GGUF stores qwen4exp.attention.layer_norm_rms_epsilon = 1e-6 (read with the gguf reader on
// 2026-12-21); the upstream distillation script trains with RMS_EPS = 1e-5. Default to the model's value.
constexpr float kModelRmsEps = 1e-6f;

// The block key: mean over the block's member token keys, then RMSNorm with
// the indexer k_norm weight (the patch's NoPE pooling step). members is
// [n_members][kIndexDim], rms_weight may be null.
inline void pool_block(const float * members, int32_t n_members, const float * rms_weight,
        float * out, float eps = kModelRmsEps) {
    float acc[kIndexDim] = {};
    for (int32_t p = 0; p < n_members; ++p) {
        for (int32_t i = 0; i < kIndexDim; ++i) {
            acc[i] += members[(size_t) p * kIndexDim + i];
        }
    }
    const float inv = n_members > 0 ? 1.0f / (float) n_members : 0.0f;
    float ms = 0.0f;
    for (int32_t i = 0; i < kIndexDim; ++i) {
        acc[i] *= inv;
        ms += acc[i] * acc[i];
    }
    ms /= (float) kIndexDim;
    const float rstd = 1.0f / std::sqrt(ms + eps);
    for (int32_t i = 0; i < kIndexDim; ++i) {
        out[i] = acc[i] * rstd * (rms_weight ? rms_weight[i] : 1.0f);
    }
}

// ---- layout and footprint ----------------------------------------------

struct layout {
    int64_t n_tokens   = 0;
    int32_t block_ratio = kBlockRatio;
    int32_t pin_recent  = kPinRecent;
    int32_t top_k       = kTopK;

    bool valid() const {
        return block_ratio > 0 && pin_recent >= 0 && top_k > 0 &&
               pin_recent % block_ratio == 0 && top_k % block_ratio == 0;
    }

    int64_t n_blocks() const { return (n_tokens + block_ratio - 1) / block_ratio; }
    // The engine reserves size/ratio + 1 entries (the +1 guards a partial tail block).
    int64_t n_block_entries() const { return n_tokens / block_ratio + 1; }
    int64_t n_selected_blocks() const { return top_k / block_ratio; }
    int64_t n_pinned_blocks() const { return pin_recent / block_ratio; }
    int64_t pinned_first_block() const { return n_blocks() - n_pinned_blocks(); }

    static size_t entry_bytes() { return (size_t) kEntryBytes; }

    size_t gpu_indexer_bytes() const { return (size_t) n_block_entries() * entry_bytes(); }
    size_t gpu_indexer_bytes_padded(int32_t pad_entries = 32) const {
        const int64_t p = pad_entries > 0
                ? (n_block_entries() + pad_entries - 1) / pad_entries * pad_entries
                : n_block_entries();
        return (size_t) p * entry_bytes();
    }
    size_t pinned_token_bytes() const { return (size_t) pin_recent * entry_bytes(); }
    size_t pinned_block_bytes() const { return (size_t) n_pinned_blocks() * entry_bytes(); }
    size_t host_token_bytes() const {
        return (size_t) std::max<int64_t>(0, n_tokens - pin_recent) * entry_bytes();
    }
    double kib_per_token() const {
        return (double) entry_bytes() / (double) block_ratio / 1024.0;
    }
};

// ---- pinning ------------------------------------------------------------

// The per-token pin split from the patch: blocks [0, pin0) are top-k
// eligible, blocks [pin0, own) are pinned, and the own block is appended.
struct pin_plan {
    int64_t own_block  = 0;
    int64_t n_sel      = 0;
    int64_t n_pin      = 0;
    int64_t pin0       = 0; // first pinned block
    int64_t n_tail     = 0; // pinned blocks plus the own block
    int64_t mask_width = 0;// cells per token in the selection mask
};

inline pin_plan make_pin_plan(const layout & l, int64_t pos) {
    pin_plan p;
    p.own_block = pos / l.block_ratio;
    p.n_sel     = l.n_selected_blocks();
    p.n_pin     = l.n_pinned_blocks();
    p.pin0      = p.own_block - p.n_pin;
    p.n_tail    = p.n_pin + 1;
    const int64_t raw    = (p.n_sel + p.n_pin + 1) * l.block_ratio;
    const int64_t padded = (raw + 255) / 256 * 256;
    p.mask_width = padded; // cells, i.e. n_wblk * block_ratio
    return p;
}

// The selection mask: every top-k and pinned cell is visible, and the own
// block exposes the first (pos % r) + 1 cells (causal).
inline bool mask_visible(const layout & l, const pin_plan & p, int64_t pos, int64_t cell) {
    const int64_t full = (p.n_sel + p.n_pin) * l.block_ratio;
    if (cell < 0 || cell >= p.mask_width) {
        return false;
    }
    if (cell < full) {
        return true;
    }
    return cell - full < pos % l.block_ratio + 1;
}

// ---- pinned window accessor --------------------------------------------

// A ring of the most recent `pinned_entries` entries plus host storage for
// everything older. Entry `pos` is served from the ring while
// pos > newest - pinned_entries, and from host storage afterwards. On push,
// the entry that falls out of the ring is copied to host storage first, so no
// data is lost when the window advances.
class pinned_window {
public:
    pinned_window(int64_t total_entries, int64_t pinned_entries, int32_t entry_bytes)
        : total_(total_entries),
          pin_(std::max<int64_t>(1, pinned_entries)),
          bytes_(entry_bytes),
          ring_((size_t) std::max<int64_t>(1, pinned_entries) * entry_bytes, 0),
          host_((size_t) std::max<int64_t>(0, total_entries - std::max<int64_t>(1, pinned_entries)) * entry_bytes, 0) {}

    // Appends the entry for the next position in order (prefill or decode).
    void push(const uint8_t * entry) {
        const int64_t pos = newest_ + 1;
        if (pos >= total_) {
            return;
        }
        if (pos - pin_ >= 0) {
            const int64_t old = pos - pin_;
            std::memcpy(host_.data() + (size_t) old * bytes_,
                        ring_.data() + (size_t) (old % pin_) * bytes_, (size_t) bytes_);
        }
        std::memcpy(ring_.data() + (size_t) (pos % pin_) * bytes_, entry, (size_t) bytes_);
        newest_ = pos;
    }

    const uint8_t * get(int64_t pos) const {
        if (pos < 0 || pos > newest_) {
            return nullptr;
        }
        if (pos > newest_ - pin_) {
            return ring_.data() + (size_t) (pos % pin_) * bytes_;
        }
        return host_.data() + (size_t) pos * bytes_;
    }

    bool is_pinned(int64_t pos) const {
        return pos >= 0 && pos <= newest_ && pos > newest_ - pin_;
    }

    int64_t newest() const { return newest_; }
    int64_t pinned_entries() const { return pin_; }
    int32_t entry_bytes() const { return bytes_; }
    size_t  pinned_bytes() const { return ring_.size(); }
    size_t  host_bytes() const { return host_.size(); }

private:
    int64_t total_;
    int64_t pin_;
    int32_t bytes_;
    int64_t newest_ = -1;
    std::vector<uint8_t> ring_; // pin_ entries, ring slot = pos % pin_
    std::vector<uint8_t> host_; // entries [0, total_ - pin_)
};

} // namespace kvqsa
