// Suffix drafter test: a 200k-token synthetic context of repeated structured
// blocks plus a unique needle. Checks exact continuations for seen tails,
// empty drafts for unseen tails, determinism, and reports build time, index
// memory and mean draft latency.
#include "suffix_drafter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
    else         { std::printf("[ ok ] %s\n", #cond); } \
} while (0)

namespace {

constexpr int kBlockLen  = 256;
constexpr int kTemplates = 8;
constexpr int kTarget    = 200000;
constexpr int kNeedleLen = 32;
constexpr int kTailLen   = 32;
constexpr int kMaxDraft  = 16;
constexpr int32_t kNeedleBase = 2000;

using gram8 = std::array<int32_t, 8>;

struct splitmix64 {
    std::uint64_t state;
    explicit splitmix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        state += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

gram8 gram_at(const std::vector<int32_t> & t, int i) {
    gram8 g{};
    for (int j = 0; j < 8; ++j) {
        g[j] = t[i + j];
    }
    return g;
}

// Code-like block: lines shaped kw ident lparen op literal rparen tag noise.
// Template t owns tokens [t*64, t*64+64) and each line carries a unique tag,
// so every 8-gram is unique within the block and across templates.
std::vector<int32_t> make_template(int tpl, std::uint64_t seed) {
    splitmix64 rng(seed);
    const int32_t base = tpl * 64;
    std::vector<int32_t> b;
    b.reserve(kBlockLen);
    for (int line = 0; line < kBlockLen / 8; ++line) {
        b.push_back(base + 0);                              // keyword
        b.push_back(base + 1 + (line & 3));                  // identifier
        b.push_back(base + 5);                              // lparen
        b.push_back(base + 6 + (line & 1));                  // operator
        b.push_back(base + 8 + (int32_t) (rng.next() % 16)); // literal
        b.push_back(base + 24);                             // rparen
        b.push_back(base + 32 + line);                       // line tag
        b.push_back(base + 26 + (int32_t) (rng.next() % 4)); // noise
    }
    return b;
}

std::vector<int32_t> make_corpus(int & needle_pos) {
    std::vector<std::vector<int32_t>> tpl;
    for (int t = 0; t < kTemplates; ++t) {
        tpl.push_back(make_template(t, 0x9E3779B97F4A7C15ull * (std::uint64_t) (t + 1)));
    }
    splitmix64 rng(0xC0FFEEull);
    std::vector<int32_t> tokens;
    tokens.reserve(kTarget);
    needle_pos = -1;
    const int needle_at = kTarget / 2;
    while ((int) tokens.size() < kTarget) {
        if (needle_pos < 0 && (int) tokens.size() + kNeedleLen > needle_at) {
            needle_pos = (int) tokens.size();
            for (int i = 0; i < kNeedleLen; ++i) {
                tokens.push_back(kNeedleBase + i);
            }
        }
        const std::vector<int32_t> & b = tpl[rng.next() % kTemplates];
        for (int32_t v : b) {
            if ((int) tokens.size() >= kTarget) {
                break;
            }
            tokens.push_back(v);
        }
    }
    return tokens;
}

// Block-relative offset of position p, or -1 inside the needle. The corpus
// is block copies with the needle inserted at a block boundary.
int block_offset(int p, int needle_pos) {
    if (p >= needle_pos && p < needle_pos + kNeedleLen) {
        return -1;
    }
    const int shifted = p < needle_pos ? p : p - kNeedleLen;
    return shifted % kBlockLen;
}

// Records the latest position of every 8-gram and verifies that repeated
// grams with room for a full continuation inside their block share it, so the
// expected draft is well defined.
bool corpus_is_consistent(const std::vector<int32_t> & tokens, int needle_pos,
                          std::map<gram8, int> & latest) {
    const int n = (int) tokens.size();
    for (int i = 0; i + 8 <= n; ++i) {
        const gram8 g = gram_at(tokens, i);
        const auto it = latest.find(g);
        if (it != latest.end()) {
            const int q = it->second;
            const int oi = block_offset(i, needle_pos);
            const int oq = block_offset(q, needle_pos);
            const bool interior = oi >= 0 && oq >= 0 && oi + 8 + kMaxDraft <= kBlockLen &&
                                  oq + 8 + kMaxDraft <= kBlockLen;
            if (interior && q + 8 + kMaxDraft <= n && i + 8 + kMaxDraft <= n) {
                for (int j = 0; j < kMaxDraft; ++j) {
                    if (tokens[q + 8 + j] != tokens[i + 8 + j]) {
                        return false;
                    }
                }
            }
        }
        latest[g] = i;
    }
    return true;
}

// A continuation start p inside a full block, away from the needle, whose
// 8-gram suffix latest occurrence has a full continuation. -1 if none.
int sample_pos(splitmix64 & rng, const std::vector<int32_t> & tokens,
               const std::map<gram8, int> & latest, int needle_pos) {
    const int n = (int) tokens.size();
    const int n_blocks = n / kBlockLen;
    for (int attempt = 0; attempt < 1000; ++attempt) {
        const int block = 1 + (int) (rng.next() % (std::uint64_t) (n_blocks - 2));
        const int off = kTailLen + (int) (rng.next() % (std::uint64_t) (kBlockLen - kTailLen - kMaxDraft + 1));
        const int p = block * kBlockLen + off;
        if (p < needle_pos - 2 * kBlockLen || p > needle_pos + 2 * kBlockLen) {
            if (p + kMaxDraft <= n) {
                const auto it = latest.find(gram_at(tokens, p - 8));
                if (it != latest.end() && it->second + 8 + kMaxDraft <= n) {
                    return p;
                }
            }
        }
    }
    return -1;
}

} // namespace

int main() {
    int needle_pos = 0;
    const std::vector<int32_t> tokens = make_corpus(needle_pos);
    std::printf("corpus tokens=%d templates=%d block=%d needle_pos=%d\n",
                (int) tokens.size(), kTemplates, kBlockLen, needle_pos);
    CHECK((int) tokens.size() == kTarget);

    std::map<gram8, int> latest;
    CHECK(corpus_is_consistent(tokens, needle_pos, latest));

    suffix_drafter sd;
    const auto t0 = std::chrono::steady_clock::now();
    sd.build(tokens);
    const auto t1 = std::chrono::steady_clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("build_time_ms=%.2f\n", build_ms);
    std::printf("index_memory_mb=%.2f\n", (double) sd.index_bytes() / (1024.0 * 1024.0));

    // Seen tails: draft must equal the true continuation, twice.
    splitmix64 rng(0xD1CE5EEDull);
    std::vector<int> positions;
    for (int tries = 0; tries < 100000 && (int) positions.size() < 128; ++tries) {
        const int p = sample_pos(rng, tokens, latest, needle_pos);
        if (p >= 0) {
            positions.push_back(p);
        }
    }
    CHECK((int) positions.size() == 128);

    int exact = 0;
    int deterministic = 0;
    for (int p : positions) {
        const std::vector<int32_t> tail(tokens.begin() + p - kTailLen, tokens.begin() + p);
        const std::vector<int32_t> expected(tokens.begin() + p, tokens.begin() + p + kMaxDraft);
        const std::vector<int32_t> d1 = sd.draft(tail, kMaxDraft);
        const std::vector<int32_t> d2 = sd.draft(tail, kMaxDraft);
        exact += (d1 == expected);
        deterministic += (d1 == d2);
    }
    CHECK(exact == (int) positions.size());
    CHECK(deterministic == (int) positions.size());

    // Needle: the 8-gram is unique, so the draft is the text after it.
    {
        const int p = needle_pos + kNeedleLen;
        const std::vector<int32_t> tail(tokens.begin() + p - 8, tokens.begin() + p);
        const std::vector<int32_t> expected(tokens.begin() + p, tokens.begin() + p + kMaxDraft);
        const std::vector<int32_t> d = sd.draft(tail, kMaxDraft);
        CHECK(!d.empty());
        CHECK(d == expected);
    }

    // Unseen tails: tokens never present in the context draft nothing.
    {
        splitmix64 r2(0xBAD5EEDull);
        int zeros = 0;
        for (int i = 0; i < 100; ++i) {
            const int len = 1 + (int) (r2.next() % 16);
            std::vector<int32_t> tail((std::size_t) len);
            for (int j = 0; j < len; ++j) {
                tail[j] = (int32_t) (1 << 20) + (int32_t) (r2.next() % 4096);
            }
            zeros += sd.draft(tail, kMaxDraft).empty();
        }
        CHECK(zeros == 100);
    }

    CHECK(sd.draft({}, kMaxDraft).empty());
    CHECK(sd.draft({1, 2, 3}, 0).empty());

    // Latency over 10000 queries on seen tails.
    std::vector<std::vector<int32_t>> perf_tails;
    splitmix64 r3(0x5EEDCAFEull);
    for (int tries = 0; tries < 100000 && (int) perf_tails.size() < 1024; ++tries) {
        const int p = sample_pos(r3, tokens, latest, needle_pos);
        if (p >= 0) {
            perf_tails.emplace_back(tokens.begin() + p - kTailLen, tokens.begin() + p);
        }
    }
    CHECK((int) perf_tails.size() == 1024);

    constexpr int kQueries = 10000;
    std::size_t drafted = 0;
    const auto q0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kQueries; ++i) {
        drafted += sd.draft(perf_tails[i % perf_tails.size()], kMaxDraft).size();
    }
    const auto q1 = std::chrono::steady_clock::now();
    const double mean_us = std::chrono::duration<double, std::micro>(q1 - q0).count() / kQueries;
    std::printf("queries=%d drafted_tokens=%zu mean_draft_latency_us=%.3f\n",
                kQueries, drafted, mean_us);
    CHECK(mean_us < 100.0);

    std::printf("failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
