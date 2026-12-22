// A byte arena for one placement tier: reserved host address space or a sparse
// file mapped into memory. The runtime allocates each tier's plan into one arena.
#pragma once

#include "../placement/placement.h"

#include <cstdint>
#include <string>

class tier_arena {
public:
    tier_arena() = default;
    ~tier_arena();

    tier_arena(const tier_arena &) = delete;
    tier_arena & operator=(const tier_arena &) = delete;

    // reserves address space, no pages are committed
    bool open_host(placement_tier tier, uint64_t size);

    // creates a sparse file and maps it, pages are backed by the file on demand
    bool open_file(placement_tier tier, uint64_t size, const std::string & path);

    // makes [offset, offset+size) writable, no-op for file-backed arenas
    bool commit(uint64_t offset, uint64_t size);

    void close();

    bool                valid() const { return base_ != nullptr; }
    uint64_t            size()  const { return size_; }
    placement_tier      tier()  const { return tier_; }
    uint8_t *           at(uint64_t offset) const { return offset < size_ ? base_ + offset : nullptr; }

private:
    placement_tier tier_ = placement_tier::host;
    uint64_t       size_ = 0;
    uint8_t *      base_ = nullptr;
    void *         handle_ = nullptr; // file mapping / file
    std::string    path_;
    bool           file_backed_ = false;
};
