// Active KV slab over the NVMe KV arena: LRU residency, data correctness and
// layer-ahead prefetch.
#include "kv_slab.h"

#include <cstdio>
#include <cstring>

static constexpr uint64_t MiB = 1024ull*1024;

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

namespace {

constexpr int32_t kNCtx           = 1048576;
constexpr int32_t kNLayers        = 10;
constexpr int32_t kRowBytes       = 576;
constexpr int32_t kBlockPositions = 64;
constexpr int32_t kWindow         = 4096; // positions touched per layer
constexpr size_t  kSlabBytes      = 128ull*MiB;

float pattern(int32_t l, int32_t p, int32_t i) {
    return (float) ((l % 5) - 2)*0.5f + (float) ((p % 31) - 15)*0.0625f + (float) ((i % 17) - 8)*0.03125f;
}

void fill_arena(tier_arena & kv) {
    const int32_t row_floats = kRowBytes/(int32_t) sizeof(float);
    for (int32_t l = 0; l < kNLayers; ++l) {
        for (int32_t p = 0; p < kWindow; ++p) {
            uint8_t * row = kv.at(((uint64_t) l*kNCtx + p)*kRowBytes);
            for (int32_t i = 0; i < row_floats; ++i) {
                const float v = pattern(l, p, i);
                std::memcpy(row + i*sizeof(float), &v, sizeof(float));
            }
        }
    }
}

} // namespace

int main() {
    tier_arena kv;
    CHECK(kv.open_file(placement_tier::nvme, (uint64_t) kNLayers*kNCtx*kRowBytes, ".mipmoe_work\\kv_slab_test.sparse"));
    fill_arena(kv);

    kv_slab slab(kv, kNCtx, kRowBytes, kBlockPositions, kSlabBytes);

    bool exact = true;
    for (int32_t l = 0; l < kNLayers; ++l) {
        for (int32_t p = 0; l + 1 < kNLayers && p < kWindow; p += kBlockPositions) {
            slab.prefetch(l + 1, p);
        }
        for (int32_t p = 0; p < kWindow; ++p) {
            exact = exact && std::memcmp(slab.access(l, p), kv.at(((uint64_t) l*kNCtx + p)*kRowBytes), kRowBytes) == 0;
        }
        slab.drain();
    }

    std::printf("slab %llu MiB, %d slots, hits %llu misses %llu prefetched %llu\n", (unsigned long long) (kSlabBytes/MiB),
            slab.n_slots(), (unsigned long long) slab.hits(), (unsigned long long) slab.misses(),
            (unsigned long long) slab.prefetched());

    CHECK(exact);
    CHECK(slab.hits() > 0);
    CHECK(slab.misses() > 0);
    CHECK(slab.prefetched() > 0);

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
