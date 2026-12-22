// Checks the two-level hierarchical indexer scan at the model's real shape:
// n = 1M positions, dim = 256, block = 64, top = 2048. For clustered keys
// (repeated text context) and isotropic Gaussian keys (worst case) it
// verifies the selected top-k scores equal a full scan's, and prints the MiB
// read per token plus the summary memory of each level. --sweep adds the
// exact-recall bytes vs summary memory curve over block sizes.
#include "indexer_scan_hier.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

static double mib(uint64_t bytes) {
    return (double) bytes/(1024.0*1024.0);
}

// reference top-k scores, descending
static std::vector<float> full_topk(const std::vector<float> & scores, int top) {
    std::vector<int32_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top, order.end(),
            [&](int32_t a, int32_t b) { return scores[a] > scores[b]; });
    std::vector<float> out((size_t) top);
    for (int i = 0; i < top; ++i) {
        out[i] = scores[order[i]];
    }
    return out;
}

static void run_case(const char * name, const std::vector<float> & keys, const std::vector<float> & q,
        int32_t n, int32_t dim, int32_t block, int32_t bps, int top) {
    indexer_hier h;
    indexer_hier_build(h, keys.data(), n, dim, block, bps);

    std::vector<float> scores((size_t) n);
    const uint64_t full_bytes = indexer_scan_full(h.base, q.data(), scores.data());
    const std::vector<float> ref = full_topk(scores, top);

    // 1-level: block summaries only
    std::vector<int32_t> ids1((size_t) top);
    const uint64_t keys1 = indexer_scan_two_level(h.base, q.data(), top, ids1.data(), nullptr);
    std::vector<float> got1((size_t) top);
    for (int i = 0; i < top; ++i) {
        got1[i] = scores[ids1[i]];
    }
    std::sort(got1.begin(), got1.end(), std::greater<float>());

    // 2-level: superblock -> block -> keys
    std::vector<int32_t> ids2((size_t) top);
    std::vector<float> got2((size_t) top);
    uint64_t l1_touched = 0, l2_touched = 0;
    const uint64_t keys2 = indexer_scan_hier(h, q.data(), top, ids2.data(), got2.data(),
            &l1_touched, &l2_touched);
    std::sort(got2.begin(), got2.end(), std::greater<float>());

    bool same1 = true, same2 = true;
    for (int i = 0; i < top; ++i) {
        same1 = same1 && got1[i] == ref[i];
        same2 = same2 && got2[i] == ref[i];
    }

    const uint64_t l1_all = h.level1_bytes();
    const uint64_t l2_all = h.level2_bytes();

    // diagnostics: the bound is dot(q,mean_b) + ||q||*max_dev_b, so the slack
    // ||q||*max_dev against the score spread sets the floor
    double q_norm = 0.0, q_int_norm = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        const double qi = (int32_t) q[i]; // indexer_dot truncates the query
        q_norm += (double) q[i]*q[i];
        q_int_norm += qi*qi;
    }
    double md_sum = 0.0, md_max = 0.0;
    for (float d : h.base.max_dev) {
        md_sum += d;
        md_max = std::max(md_max, (double) d);
    }
    double sc_mean = 0.0;
    for (int32_t p = 0; p < n; ++p) {
        sc_mean += scores[p];
    }
    sc_mean /= n;
    double sc_var = 0.0;
    for (int32_t p = 0; p < n; ++p) {
        sc_var += ((double) scores[p] - sc_mean)*((double) scores[p] - sc_mean);
    }
    std::printf("  diag: ||q|| %.2f (bound), ||q_int|| %.2f (dot), block max_dev mean %.2f max %.2f,\n"
                "        score std %.2f, top-k threshold %.2f, slack ||q||*max_dev %.2f\n",
            std::sqrt(q_norm), std::sqrt(q_int_norm), md_sum/h.base.n_blocks, md_max,
            std::sqrt(sc_var/n), ref[top - 1], std::sqrt(q_norm)*md_max);

    std::printf("\n[%s] n=%d dim=%d block=%d super=%d top=%d\n", name, n, dim, block, bps, top);
    std::printf("  %-8s %10s %10s %10s %10s\n", "scan", "keys", "lvl1", "lvl2", "total");
    std::printf("  %-8s %10.3f %10.3f %10.3f %10.3f\n", "full", mib(full_bytes), 0.0, 0.0, mib(full_bytes));
    std::printf("  %-8s %10.3f %10.3f %10.3f %10.3f\n", "1-level", mib(keys1), mib(l1_all), 0.0,
            mib(keys1 + l1_all));
    std::printf("  %-8s %10.3f %10.3f %10.3f %10.3f\n", "2-level", mib(keys2), mib(l1_touched),
            mib(l2_touched), mib(keys2 + l1_touched + l2_touched));
    std::printf("  summary memory: level1 %.3f MiB, level2 %.3f MiB\n", mib(l1_all), mib(l2_all));
    std::printf("  top-k exact: 1-level %s, 2-level %s\n", same1 ? "yes" : "NO", same2 ? "yes" : "NO");
    CHECK(same1);
    CHECK(same2);
}

static void sweep_case(const char * name, const std::vector<float> & keys, const std::vector<float> & q,
        int32_t n, int32_t dim, int32_t bps, int top) {
    std::printf("\n[sweep %s] n=%d dim=%d super=%d top=%d\n", name, n, dim, bps, top);
    std::printf("  %6s %10s %10s %10s %8s\n", "block", "lvl1 MiB", "keys 1-lvl", "keys 2-lvl", "2-lvl %");
    for (int32_t b : {16, 32, 64, 128, 256}) {
        indexer_hier h;
        indexer_hier_build(h, keys.data(), n, dim, b, bps);
        std::vector<int32_t> ids((size_t) top);
        const uint64_t k1 = indexer_scan_two_level(h.base, q.data(), top, ids.data(), nullptr);
        uint64_t l1 = 0, l2 = 0;
        const uint64_t k2 = indexer_scan_hier(h, q.data(), top, ids.data(), nullptr, &l1, &l2);
        std::printf("  %6d %10.3f %10.3f %10.3f %8.1f\n", b, mib(h.level1_bytes()), mib(k1), mib(k2),
                100.0*(double) k2/(double) h.base.key_bytes());
    }

    // how the read count depends on top_k itself, at the required block size
    std::printf("\n[sweep %s] block=64 super=%d\n", name, bps);
    std::printf("  %6s %10s %10s %8s\n", "top", "keys 1-lvl", "keys 2-lvl", "2-lvl %");
    indexer_hier h;
    indexer_hier_build(h, keys.data(), n, dim, 64, bps);
    for (int t : {8, 128, 2048}) {
        std::vector<int32_t> ids((size_t) t);
        const uint64_t k1 = indexer_scan_two_level(h.base, q.data(), t, ids.data(), nullptr);
        uint64_t l1 = 0, l2 = 0;
        const uint64_t k2 = indexer_scan_hier(h, q.data(), t, ids.data(), nullptr, &l1, &l2);
        std::printf("  %6d %10.3f %10.3f %8.1f\n", t, mib(k1), mib(k2),
                100.0*(double) k2/(double) h.base.key_bytes());
    }
}

// 64 context centers + noise; a cluster repeats for run positions on average,
// so small runs mix clusters inside a block and large runs make blocks uniform
static void clustered_case(const char * name, std::mt19937 & rng, const std::vector<float> & q,
        int32_t n, int32_t dim, int32_t block, int32_t bps, int top, int run, bool sweep) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const int n_cluster = 64;
    std::vector<std::vector<float>> centers(n_cluster, std::vector<float>((size_t) dim));
    for (auto & c : centers) {
        for (int32_t i = 0; i < dim; ++i) {
            c[i] = nd(rng);
        }
    }
    const float switch_p = 1.0f/(float) run;
    std::vector<float> keys((size_t) n*dim);
    int32_t c = 0;
    for (int32_t p = 0; p < n; ++p) {
        if (p == 0 || u(rng) < switch_p) {
            c = (int32_t) (rng() % n_cluster);
        }
        for (int32_t i = 0; i < dim; ++i) {
            keys[(size_t) p*dim + i] = centers[c][i] + 0.1f*nd(rng);
        }
    }
    run_case(name, keys, q, n, dim, block, bps, top);
    if (sweep) {
        sweep_case(name, keys, q, n, dim, bps, top);
    }
}

int main(int argc, char ** argv) {
    const int32_t n     = 1048576;
    const int32_t dim   = 256;
    const int32_t block = 64;
    const int32_t bps   = 16;
    const int top       = 2048;
    const bool sweep    = argc > 1 && std::string(argv[1]) == "--sweep";

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) dim);
    for (int32_t i = 0; i < dim; ++i) {
        q[i] = nd(rng);
    }

    // realistic: text keys repeat context, from local runs to repeated spans
    clustered_case("clustered-local", rng, q, n, dim, block, bps, top, 20, sweep);
    clustered_case("clustered-span", rng, q, n, dim, block, bps, top, 1024, sweep);

    // worst case: isotropic keys, the bound cannot prune by direction
    {
        std::vector<float> keys((size_t) n*dim);
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = nd(rng);
        }
        run_case("gaussian", keys, q, n, dim, block, bps, top);
        if (sweep) {
            sweep_case("gaussian", keys, q, n, dim, bps, top);
        }
    }

    std::printf("\n%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
