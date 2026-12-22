#include "kv_slab.h"

#include <algorithm>
#include <cstring>

kv_slab::kv_slab(tier_arena & arena, int32_t n_ctx, int32_t row_bytes, int32_t block_positions, size_t slab_bytes) :
        arena_(arena), n_ctx_(n_ctx), row_bytes_(row_bytes), block_positions_(block_positions), slab_bytes_(slab_bytes) {
    block_bytes_ = (size_t) row_bytes_*block_positions_;
    n_slots_     = (int32_t) (slab_bytes_/block_bytes_);
    data_.resize((size_t) n_slots_*block_bytes_);
    slots_.resize(n_slots_);
    worker_ = std::thread([this] { run(); });
}

kv_slab::~kv_slab() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

int32_t kv_slab::find_slot(const key & k) const {
    const auto it = map_.find(k);
    return it == map_.end() ? -1 : it->second;
}

int32_t kv_slab::load_block(const key & k) {
    int32_t slot = -1;
    uint64_t oldest = UINT64_MAX;
    for (int32_t i = 0; i < n_slots_; ++i) {
        if (slots_[i].k.layer < 0) {
            slot = i;
            break;
        }
        if (slots_[i].clock < oldest) {
            oldest = slots_[i].clock;
            slot   = i;
        }
    }
    if (slots_[slot].k.layer >= 0) {
        map_.erase(slots_[slot].k);
    }
    const uint8_t * src = arena_.at(((uint64_t) k.layer*n_ctx_ + (uint64_t) k.block*block_positions_)*row_bytes_);
    std::memcpy(data_.data() + (size_t) slot*block_bytes_, src, block_bytes_);
    slots_[slot].k     = k;
    slots_[slot].clock = ++clock_;
    map_[k] = slot;
    return slot;
}

const uint8_t * kv_slab::access(int32_t layer, int32_t pos) {
    std::lock_guard<std::mutex> lock(mutex_);
    const key k = { layer, pos/block_positions_ };
    int32_t slot = find_slot(k);
    if (slot >= 0) {
        hits_++;
        slots_[slot].clock = ++clock_;
    } else {
        misses_++;
        slot = load_block(k);
    }
    const size_t within = (size_t) (pos % block_positions_)*row_bytes_;
    return data_.data() + (size_t) slot*block_bytes_ + within;
}

void kv_slab::prefetch(int32_t layer, int32_t pos) {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back({ layer, pos/block_positions_ });
    in_flight_++;
    cv_.notify_one();
}

void kv_slab::drain() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return in_flight_ == 0; });
}

void kv_slab::run() {
    for (;;) {
        key k;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) {
                    return;
                }
                continue;
            }
            k = queue_.front();
            queue_.pop_front();
        }
        // the read into the slab happens while the caller uses other blocks
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (find_slot(k) < 0) {
                load_block(k);
            }
            prefetched_++;
            in_flight_--;
        }
        cv_.notify_all();
    }
}
