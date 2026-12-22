// Verifies the KVQSA 64 MiB indexer model: exact byte footprint at 1M tokens,
// F16 pack/unpack round trips, and the pinned-window access split.
#include "kvqsa_64m.h"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace kvqsa;

static int g_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

// A deterministic entry whose first 8 bytes are the position.
static void entry_for_pos(int64_t pos, uint8_t * entry) {
    std::memset(entry, 0, kEntryBytes);
    const uint64_t p = (uint64_t) pos;
    std::memcpy(entry, &p, sizeof p);
    uint32_t h = (uint32_t) (p * 2654435761u);
    for (int32_t i = 8; i < kEntryBytes; ++i) {
        entry[i] = (uint8_t) (h >> ((i & 3) * 8));
        h = h * 1103515245u + 12345u;
    }
}

static int64_t pos_from_entry(const uint8_t * entry) {
    uint64_t p = 0;
    std::memcpy(&p, entry, sizeof p);
    return (int64_t) p;
}

static void test_footprint_1m() {
    layout l;
    l.n_tokens = 1048576;

    check(l.valid(), "layout valid");
    check(l.entry_bytes() == 256, "entry is 256 bytes");
    check(l.n_blocks() == 262144, "1M tokens is 262144 blocks");
    check(l.n_block_entries() == 262145, "size/ratio + 1 reserved entries");
    check(l.kib_per_token() == 0.0625, "0.0625 KiB per token exactly");
    check(l.gpu_indexer_bytes() == (size_t) 67109120, "1M logical block index is 67109120 B");
    check(l.gpu_indexer_bytes() <= ((size_t) 80 << 20), "1M logical block index <= 80 MiB");
    check(l.gpu_indexer_bytes_padded() == (size_t) 67117056, "1M padded block index is 67117056 B");
    check(l.gpu_indexer_bytes_padded() <= ((size_t) 80 << 20), "1M padded block index <= 80 MiB");
    check(l.pinned_token_bytes() == (size_t) 3145728, "pinned token keys are 3 MiB");
    check(l.pinned_block_bytes() == (size_t) 786432, "pinned block keys are 0.75 MiB");

    std::printf("indexer @1M: logical %.4f MiB, padded %.4f MiB (limit 80 MiB)\n",
            (double) l.gpu_indexer_bytes() / 1048576.0,
            (double) l.gpu_indexer_bytes_padded() / 1048576.0);
}

static void test_f16() {
    check(f32_to_f16_bits(0.0f) == 0x0000, "f16 0");
    check(f32_to_f16_bits(-0.0f) == 0x8000, "f16 -0");
    check(f32_to_f16_bits(1.0f) == 0x3C00, "f16 1");
    check(f32_to_f16_bits(0.5f) == 0x3800, "f16 0.5");
    check(f32_to_f16_bits(-2.0f) == 0xC000, "f16 -2");
    check(f32_to_f16_bits(65504.0f) == 0x7BFF, "f16 max finite");
    check(f32_to_f16_bits(1e9f) == 0x7BFF, "f16 overflow saturates");
    check(f32_to_f16_bits(std::ldexp(1.0f, -24)) == 0x0001, "f16 smallest subnormal");
    check(f32_to_f16_bits(std::ldexp(1.0f, -14)) == 0x0400, "f16 smallest normal");
    check(f16_bits_to_f32(0x3C00) == 1.0f, "f32 1");
    check(f16_bits_to_f32(0x0001) == std::ldexp(1.0f, -24), "f32 smallest subnormal");
    check(f16_bits_to_f32(0x0400) == std::ldexp(1.0f, -14), "f32 smallest normal");
    check(f16_bits_to_f32(0x7BFF) == 65504.0f, "f32 max finite");

    // Every finite half pattern must survive a half -> float -> half trip.
    for (uint32_t h = 0; h < 65536; ++h) {
        const bool nan = ((h >> 10) & 0x1F) == 0x1F && (h & 0x3FF) != 0;
        if (!nan && f32_to_f16_bits(f16_bits_to_f32((uint16_t) h)) != (uint16_t) h) {
            check(false, "half round-trip over the full domain");
            break;
        }
    }
}

static void test_pack_unpack() {
    std::vector<float> row(kIndexDim), back(kIndexDim);
    uint8_t entry[kEntryBytes];
    uint32_t s = 12345;

    // Values that are exact in F16 must round-trip bit for bit.
    for (int t = 0; t < 2000; ++t) {
        for (int32_t i = 0; i < kIndexDim; ++i) {
            s = s * 1664525u + 1013904223u;
            row[i] = (float) ((int32_t) (s % 2049u) - 1024); // integers in [-1024, 1024]
        }
        pack_entry(row.data(), entry);
        unpack_entry(entry, back.data());
        if (std::memcmp(row.data(), back.data(), sizeof(float) * kIndexDim) != 0) {
            check(false, "exact f16 round-trip");
            break;
        }
    }

    // Arbitrary values: bounded error and a byte-idempotent pack.
    for (int t = 0; t < 500; ++t) {
        for (int32_t i = 0; i < kIndexDim; ++i) {
            s = s * 1664525u + 1013904223u;
            const float unit = (float) (s >> 8) / 16777216.0f * 2.0f - 1.0f;
            row[i] = unit * 65504.0f;
        }
        uint8_t e1[kEntryBytes], e2[kEntryBytes];
        pack_entry(row.data(), e1);
        unpack_entry(e1, back.data());
        pack_entry(back.data(), e2);
        check(std::memcmp(e1, e2, kEntryBytes) == 0, "pack is idempotent");
        for (int32_t i = 0; i < kIndexDim; ++i) {
            const float x = row[i];
            const float tol = std::max(std::fabs(x) * std::ldexp(1.0f, -11), std::ldexp(1.0f, -24));
            if (std::fabs(x - back[i]) > tol) {
                check(false, "f16 rounding error bound");
                break;
            }
        }
    }
}

static void test_pin_plan() {
    layout l;
    l.n_tokens = 1048576;

    const pin_plan p = make_pin_plan(l, 1000000);
    check(p.own_block == 250000, "own block");
    check(p.n_sel == 512, "selected blocks");
    check(p.n_pin == 3072, "pinned blocks");
    check(p.pin0 == 246928, "first pinned block");
    check(p.n_tail == 3073, "tail ids per token");
    check(p.mask_width == 14592, "mask width");
    check(p.pin0 >= p.n_sel, "selection and pinning never overlap");

    check(mask_visible(l, p, 1000000, 0), "mask first cell visible");
    check(mask_visible(l, p, 1000000, 14335), "mask last full cell visible");
    check(mask_visible(l, p, 1000000, 14336), "own block first cell visible");
    check(!mask_visible(l, p, 1000000, 14337), "own block causal limit");
    check(!mask_visible(l, p, 1000000, 14592), "mask out of range");

    const pin_plan q = make_pin_plan(l, 1000003);
    check(mask_visible(l, q, 1000003, 14339), "own block last cell visible at rem 4");
    check(!mask_visible(l, q, 1000003, 14340), "own block beyond rem 4");
}

static void test_pinned_window() {
    // Token entries: the last 12288 of 20000 positions stay in the ring.
    const int64_t n = 20000;
    pinned_window w(n, kPinRecent, kEntryBytes);
    uint8_t e[kEntryBytes];
    for (int64_t pos = 0; pos < n; ++pos) {
        entry_for_pos(pos, e);
        w.push(e);
    }
    check(w.newest() == n - 1, "window newest");
    check(w.pinned_bytes() == (size_t) kPinRecent * kEntryBytes, "window ring is 3 MiB");
    check(w.host_bytes() == (size_t) (n - kPinRecent) * kEntryBytes, "window host part");
    for (int64_t pos = 0; pos < n; ++pos) {
        const uint8_t * got = w.get(pos);
        check(got != nullptr, "window entry present");
        if (got) {
            check(pos_from_entry(got) == pos, "window entry routed to the right storage");
        }
        check(w.is_pinned(pos) == (pos > n - 1 - kPinRecent), "window pinned predicate");
    }
    check(!w.is_pinned(n - 1 - kPinRecent), "window boundary is host");
    check(w.is_pinned(n - kPinRecent), "window boundary + 1 is pinned");
    check(w.get(n) == nullptr, "window future entry is null");

    // Multiple wraps: 30000 entries reuse ring slots more than twice.
    pinned_window w2(30000, kPinRecent, kEntryBytes);
    for (int64_t pos = 0; pos < 30000; ++pos) {
        entry_for_pos(pos, e);
        w2.push(e);
    }
    for (int64_t pos = 0; pos < 30000; ++pos) {
        const uint8_t * got = w2.get(pos);
        check(got != nullptr && pos_from_entry(got) == pos, "window wraparound keeps data");
    }

    // A window larger than the sequence: everything is pinned, no host part.
    pinned_window w3(100, kPinRecent, kEntryBytes);
    for (int64_t pos = 0; pos < 100; ++pos) {
        entry_for_pos(pos, e);
        w3.push(e);
    }
    check(w3.host_bytes() == 0, "short sequence has no host part");
    for (int64_t pos = 0; pos < 100; ++pos) {
        check(w3.is_pinned(pos), "short sequence fully pinned");
    }

    // Block entries: 3072 pinned pooled blocks out of 5000.
    pinned_window wb(5000, kPinRecent / kBlockRatio, kEntryBytes);
    for (int64_t b = 0; b < 5000; ++b) {
        entry_for_pos(b, e);
        wb.push(e);
    }
    check(!wb.is_pinned(1927), "block boundary is host");
    check(wb.is_pinned(1928), "block boundary + 1 is pinned");
    for (int64_t b = 0; b < 5000; ++b) {
        const uint8_t * got = wb.get(b);
        check(got != nullptr && pos_from_entry(got) == b, "block entry routed");
    }
}

int main() {
    std::printf("kvqsa_64m_test: %d B entry, %.4f KiB/token\n", kEntryBytes, layout().kib_per_token());
    test_footprint_1m();
    test_f16();
    test_pack_unpack();
    test_pin_plan();
    test_pinned_window();
    if (g_fail == 0) {
        std::printf("PASS kvqsa_64m_test\n");
        return 0;
    }
    std::printf("FAIL kvqsa_64m_test (%d checks)\n", g_fail);
    return 1;
}
