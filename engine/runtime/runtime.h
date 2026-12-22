// The placed runtime: one placement plan over the model tensors and the KV rows,
// backed by tier arenas. Tensors load from their shard file into their planned
// offset, KV rows are addressed in the NVMe arena.
#pragma once

#include "arena.h"

#include <cstdint>
#include <string>
#include <vector>

// KV geometry of the model: 10 full-attention layers, q4_0 K+V.
struct kv_layout {
    int32_t n_layer   = 10;
    int32_t n_ctx     = 1048576;
    int32_t row_bytes = 576;

    uint64_t total_bytes() const { return (uint64_t) n_layer*n_ctx*row_bytes; }
    uint64_t offset(int32_t layer, int32_t pos) const { return ((uint64_t) layer*n_ctx + pos)*row_bytes; }
};

class runtime {
public:
    runtime() = default;
    ~runtime() = default;
    // inventory: "name bytes shard offset" lines per tensor, shards in shard order
    bool open(const std::string & inventory, const std::vector<std::string> & shards, const kv_layout & kv,
            const std::string & nvme_path = ".mipmoe_work\\runtime.sparse");

    // loads the tensor into its planned tier, nullptr if unknown or failed
    const uint8_t * load(const std::string & name);

    // the planned address of a KV row, nullptr if outside the layout
    uint8_t * kv_row(int32_t layer, int32_t pos);

    const placement_plan & plan() const { return plan_; }
    tier_arena &           arena(placement_tier t) { return t == placement_tier::nvme ? nvme_ : t == placement_tier::host ? host_ : vram_; }

private:
    struct tensor_ref {
        std::string name;
        uint64_t    bytes;
        int         shard;
        uint64_t    offset;
        size_t      plan_index;
    };

    placement_plan                plan_;
    std::vector<tensor_ref>       tensors_;
    std::vector<std::string>      shards_;
    kv_layout                     kv_;
    uint64_t                      kv_plan_index_ = 0;
    tier_arena                    vram_;
    tier_arena                    host_;
    tier_arena                    nvme_;
};

// Evaluates model steps over the placed tensors of a runtime.
class executor {
public:
    explicit executor(runtime & rt) : rt_(rt) {}

    // the router logits of one token: logits[o] = sum_i W[o,i]*x[i], W placed in VRAM
    bool route_step(const float * x, int n_in, float * logits, int n_out);

    // the top-k experts by logit, descending, ties by lower id
    static int32_t top_k(const float * logits, int n, int k, int32_t * ids);

private:
    runtime & rt_;
};

// dequantization of weight rows, n a multiple of the block size
// q4_0: 32 values per 18-byte block (fp16 scale + 16 nibble bytes)
void dequantize_q4_0_row(const uint8_t * src, float * dst, int32_t n);
// q4_K: 256 values per 144-byte block (fp16 d, fp16 dmin, 12 scale/min bytes, 128 nibbles)
void dequantize_q4_K_row(const uint8_t * src, float * dst, int32_t n);
