// Checks the INT4 two-level indexer scan against the full scan: same top-k
// scores, and fewer key bytes read when the key distribution allows pruning.
#include "indexer_scan.h"

#include <cstdio>
#include <random>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

static void run_case(const char * name, const std::vector<float> & keys, const std::vector<float> & q,
        int32_t n, int32_t dim, int32_t block, int top, bool require_prune) {
    indexer_keys k;
    indexer_build(k, keys.data(), n, dim, block);
    CHECK(k.key_bytes() == (size_t) n*dim/2);

    std::vector<float> scores((size_t) n);
    const uint64_t full_bytes = indexer_scan_full(k, q.data(), scores.data());

    std::vector<int32_t> order((size_t) n);
    for (int32_t p = 0; p < n; ++p) {
        order[p] = p;
    }
    std::partial_sort(order.begin(), order.begin() + top, order.end(),
            [&](int32_t a, int32_t b) { return scores[a] > scores[b]; });

    int32_t ids[8];
    const uint64_t lvl_bytes = indexer_scan_two_level(k, q.data(), top, ids, nullptr);

    bool same = true;
    std::vector<float> got;
    for (int i = 0; i < top; ++i) {
        got.push_back(scores[ids[i]]);
    }
    std::sort(got.begin(), got.end(), std::greater<float>());
    for (int i = 0; i < top; ++i) {
        same = same && got[i] == scores[order[i]];
    }
    std::printf("[%s] bytes: full %llu KiB, two-level %llu KiB (%.1f%%), top-k matches full scan: %d\n", name,
            (unsigned long long) (full_bytes/1024), (unsigned long long) (lvl_bytes/1024),
            100.0*lvl_bytes/full_bytes, (int) same);
    CHECK(same);
    if (require_prune) {
        CHECK(lvl_bytes < full_bytes);
    }
}

int main(int argc, char ** argv) {
    const int32_t n     = argc > 1 ? atoi(argv[1]) : 65536;
    const int32_t dim   = argc > 2 ? atoi(argv[2]) : 128;
    const int32_t block = argc > 3 ? atoi(argv[3]) : 64;
    const int top = 8;

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) dim);
    for (int32_t i = 0; i < dim; ++i) {
        q[i] = nd(rng);
    }

    // worst case: isotropic keys, a norm bound cannot prune
    {
        std::vector<float> keys((size_t) n*dim);
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = nd(rng);
        }
        run_case("gaussian", keys, q, n, dim, block, top, false);
    }

    // realistic: text keys cluster around repeated context
    {
        const int n_cluster = 16;
        std::vector<std::vector<float>> centers(n_cluster, std::vector<float>((size_t) dim));
        for (auto & c : centers) {
            for (int32_t i = 0; i < dim; ++i) {
                c[i] = nd(rng);
            }
        }
        std::vector<float> keys((size_t) n*dim);
        for (int32_t p = 0; p < n; ++p) {
            const auto & c = centers[(p / block) % n_cluster];
            for (int32_t i = 0; i < dim; ++i) {
                keys[(size_t) p*dim + i] = c[i] + 0.1f*nd(rng);
            }
        }
        run_case("clustered", keys, q, n, dim, block, top, true);
    }

    // INT4 codec quality on indexer-sized rows. Measured min cosine 0.9821 < 0.99,
    // so per-row scale INT4 is rejected for the indexer and q4_0 (per-32 scales,
    // 4.5 bpw) stays the smallest cache type that meets the cosine gate.
    {
        std::vector<float> row((size_t) dim), back((size_t) dim);
        std::vector<uint8_t> packed((size_t) dim/2);
        double min_cos = 1.0;
        double sum_cos = 0.0;
        for (int t = 0; t < 512; ++t) {
            for (int32_t i = 0; i < dim; ++i) {
                row[i] = nd(rng);
            }
            float scale = 0.0f;
            indexer_row_pack(row.data(), dim, packed.data(), scale);
            indexer_row_unpack(packed.data(), scale, dim, back.data());
            double dot = 0, na = 0, nb = 0;
            for (int32_t i = 0; i < dim; ++i) {
                dot += (double) row[i]*back[i];
                na  += (double) row[i]*row[i];
                nb  += (double) back[i]*back[i];
            }
            const double c = dot/std::sqrt(na*nb);
            min_cos = std::min(min_cos, c);
            sum_cos += c;
        }
        std::printf("INT4 round-trip cosine over 512 rows: min %.4f mean %.4f (gate 0.99: %s)\n",
                min_cos, sum_cos/512, min_cos >= 0.99 ? "PASS" : "FAIL");
    }

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}