// An active slab over the KV arena: a fixed byte budget of resident KV blocks
// with LRU eviction and a prefetch queue that a worker thread drains while the
// caller uses the blocks of the current layer.
#pragma once

#include "arena.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

class kv_slab {
public:
    // arena: backing KV rows, layer-major with n_ctx positions per layer
    kv_slab(tier_arena & arena, int32_t n_ctx, int32_t row_bytes, int32_t block_positions, size_t slab_bytes);
    ~kv_slab();

    kv_slab(const kv_slab &) = delete;
    kv_slab & operator=(const kv_slab &) = delete;

    // the resident data of the block holding (layer, pos), loading or evicting as needed
    const uint8_t * access(int32_t layer, int32_t pos);

    // queues the block of (layer, pos) to be read while the current layer is processed
    void prefetch(int32_t layer, int32_t pos);

    // waits until every queued prefetch completed (call before the blocks are used)
    void drain();

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t prefetched() const { return prefetched_; }
    size_t   slab_bytes() const { return slab_bytes_; }
    int32_t  n_slots() const { return n_slots_; }

private:
    struct key {
        int32_t layer;
        int32_t block;
        bool operator==(const key & o) const { return layer == o.layer && block == o.block; }
    };
    struct key_hash {
        size_t operator()(const key & k) const { return ((size_t) (uint32_t) k.layer << 32) ^ (uint32_t) k.block; }
    };
    struct slot {
        key     k      = {-1, -1};
        uint64_t clock = 0;
    };

    int32_t find_slot(const key & k) const;
    int32_t load_block(const key & k); // the slot holding the block, evicting the LRU
    void    run();

    tier_arena & arena_;
    int32_t      n_ctx_;
    int32_t      row_bytes_;
    int32_t      block_positions_;
    size_t       block_bytes_ = 0;
    size_t       slab_bytes_  = 0;
    int32_t      n_slots_     = 0;

    std::vector<uint8_t> data_;   // the slab, stands in for the VRAM slab
    std::vector<slot>    slots_;
    std::unordered_map<key, int32_t, key_hash> map_;
    uint64_t             clock_ = 0;

    mutable uint64_t hits_ = 0;
    mutable uint64_t misses_ = 0;
    uint64_t         prefetched_ = 0;

    std::deque<key>       queue_;
    std::mutex            mutex_;
    std::condition_variable cv_;
    std::thread           worker_;
    bool                  stop_ = false;
    uint64_t              in_flight_ = 0;
};
