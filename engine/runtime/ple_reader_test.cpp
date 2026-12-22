// Reads real PLE rows from the model file with unbuffered I/O and checks them
// against buffered reads of the same bytes.
// usage: ple_reader_test <inventory.txt> <shard_of_ple>
#include "ple_reader.h"
#include "ple_prefetcher.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <inventory.txt> <shard_of_ple>\n", argv[0]);
        return 1;
    }
    std::string ple_name;
    uint64_t ple_bytes = 0;
    uint64_t ple_offset = 0;
    {
        std::ifstream in(argv[1]);
        std::string name;
        uint64_t bytes = 0;
        int shard = 0;
        uint64_t offset = 0;
        while (in >> name >> bytes >> shard >> offset) {
            if (name == "per_layer_token_embd.weight") {
                ple_name   = name;
                ple_bytes  = bytes;
                ple_offset = offset;
            }
        }
    }
    CHECK(!ple_name.empty());
    std::printf("PLE table: %llu MiB at offset %llu\n", (unsigned long long) (ple_bytes >> 20), (unsigned long long) ple_offset);

    ple_reader reader(argv[2]);
    CHECK(reader.valid());

    // iq4_nl: 18 bytes per 32 values, the rows are 128 values = 72 bytes
    const uint32_t row_bytes = 72;
    std::ifstream buffered(argv[2], std::ios::binary);
    CHECK((bool) buffered);

    const int n_rows = 64;
    int mismatches = 0;
    for (int i = 0; i < n_rows; ++i) {
        // rows scattered over the table like the hashed n-gram lookups
        const uint64_t pos  = (uint64_t) i * 160003584ull / n_rows;
        const uint64_t off  = ple_offset + pos*row_bytes;
        std::vector<uint8_t> ref(row_bytes), got(row_bytes);
        buffered.seekg((std::streamoff) off);
        buffered.read((char *) ref.data(), row_bytes);
        if ((size_t) buffered.gcount() != row_bytes) {
            mismatches++;
            continue;
        }
        if (!reader.read(off, got.data(), row_bytes) || std::memcmp(ref.data(), got.data(), row_bytes) != 0) {
            mismatches++;
        }
    }
    std::printf("unbuffered vs buffered: %d/%d rows differ\n", mismatches, n_rows);
    CHECK(mismatches == 0);

    // 16 rows per token is the whole PLE traffic of a token
    auto t0 = std::chrono::steady_clock::now();
    const int n_tok = 64;
    int ok_reads = 0;
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < 16; ++r) {
            uint8_t row[row_bytes];
            const uint64_t pos = (uint64_t) ((t*16 + r) * 104729ull) % 160003584ull;
            if (reader.read(ple_offset + pos*row_bytes, row, row_bytes)) {
                ok_reads++;
            }
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%d/1024 row reads in %.1f ms = %.2f ms/token of PLE traffic\n", ok_reads, ms, ms/n_tok);

    // prefetch: issue a token's 16 reads, compute while they are in flight, then finish
    // the requests are reused across tokens, so buffer and event allocation is amortized
    ple_reader::request reqs[16];
    double t_sync = 0;
    double t_wait = 0;
    int ok_prefetch = 0;
    for (int t = 0; t < 16; ++t) {
        uint8_t rows[16][row_bytes];
        uint64_t offs[16];
        for (int r = 0; r < 16; ++r) {
            const uint64_t pos = (uint64_t) ((t*16 + r) * 104729ull) % 160003584ull;
            offs[r] = ple_offset + pos*row_bytes;
        }
        auto a = std::chrono::steady_clock::now();
        for (int r = 0; r < 16; ++r) {
            if (!reader.start(offs[r], row_bytes, reqs[r])) {
                reqs[r].ov = nullptr;
            }
        }
        // the compute of layers 0-1 that hides the reads
        volatile float acc = 0.5f;
        for (int i = 0; i < 2000000; ++i) {
            acc = acc * 1.0000001f + 1e-7f;
        }
        auto b = std::chrono::steady_clock::now();
        for (int r = 0; r < 16; ++r) {
            if (reqs[r].ov != nullptr && reader.finish(reqs[r], rows[r])) {
                ok_prefetch++;
            }
        }
        auto c = std::chrono::steady_clock::now();
        t_sync += std::chrono::duration<double, std::milli>(b - a).count();
        t_wait += std::chrono::duration<double, std::milli>(c - b).count();
    }
    std::printf("prefetch %d/256 rows ok: issue %.1f ms, wait %.1f ms per 16 tokens\n", ok_prefetch, t_sync, t_wait);
    CHECK(ok_prefetch == 256);

    // background prefetcher: submission never blocks on the disk
    {
        ple_prefetcher pre(reader);
        double t_worker = 0;
        int ok_worker = 0;
        for (int t = 0; t < 16; ++t) {
            auto a = std::chrono::steady_clock::now();
            for (int r = 0; r < 16; ++r) {
                const uint64_t pos = (uint64_t) ((t*16 + r) * 104729ull) % 160003584ull;
                pre.submit(ple_offset + pos*row_bytes, row_bytes);
            }
            volatile float acc = 0.5f;
            for (int i = 0; i < 2000000; ++i) {
                acc = acc * 1.0000001f + 1e-7f;
            }
            uint8_t row[row_bytes];
            for (int r = 0; r < 16; ++r) {
                if (pre.get(row)) {
                    ok_worker++;
                }
            }
            t_worker += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        }
        std::printf("background prefetch %d/256 rows ok in %.1f ms per 16 tokens (%.2f ms/token)\n", ok_worker, t_worker, t_worker/16);
        CHECK(ok_worker == 256);
    }

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
