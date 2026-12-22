// Checks the exact-fallback LM shortlist logic on synthetic weights and hidden
// states: whenever the Cauchy-Schwarz bound decides, the shortlisted argmax must
// equal the full-vocab argmax, and the fallback must trigger when expected.
#include "llama-lm-shortlist.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { std::printf("[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

static constexpr int64_t n_rows = 4096;
static constexpr int64_t n_embd = 64;

// synthetic output head: row r has a target norm and a random direction
struct test_head {
    std::vector<float> w;    // [n_embd, n_rows]
    std::vector<float> norm; // [n_rows]

    explicit test_head(std::mt19937 & rng) : w(n_embd*n_rows), norm(n_rows) {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int64_t r = 0; r < n_rows; ++r) {
            // a long-tailed norm profile like a real embedding table
            const float target = 0.3f + 1.5f*std::pow(std::uniform_real_distribution<float>(0.0f, 1.0f)(rng), 4.0f);
            double acc = 0.0;
            for (int64_t j = 0; j < n_embd; ++j) {
                const float v = dist(rng);
                w[r*n_embd + j] = v;
                acc += (double) v*v;
            }
            const float s = target/(float) std::sqrt(acc);
            acc = 0.0;
            for (int64_t j = 0; j < n_embd; ++j) {
                w[r*n_embd + j] *= s;
                acc += (double) w[r*n_embd + j]*w[r*n_embd + j];
            }
            norm[r] = (float) std::sqrt(acc);
        }
    }

    double dot(const float * h, int64_t r) const {
        double acc = 0.0;
        for (int64_t j = 0; j < n_embd; ++j) {
            acc += (double) w[r*n_embd + j]*h[j];
        }
        return acc;
    }
};

static std::vector<float> random_h(std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h(n_embd);
    for (auto & v : h) {
        v = dist(rng);
    }
    return h;
}

static float h_norm(const std::vector<float> & h) {
    double acc = 0.0;
    for (const float v : h) {
        acc += (double) v*v;
    }
    return (float) std::sqrt(acc);
}

// one shortlist decision: returns true when the bound decided, fills the argmaxes
static bool run_case(const mipmoe_lm_shortlist_core & core, const test_head & head,
        const std::vector<float> & h, const int32_t * tokens, int64_t n_tokens,
        int64_t n_short, int64_t n_inject, int32_t & amax_sub, int32_t & amax_full, float margin) {
    mipmoe_lm_shortlist_core c = core;
    c.build(tokens, n_tokens, n_short, n_inject);

    float best = -INFINITY;
    amax_sub = -1;
    for (int64_t i = 0; i < c.n_ids(); ++i) {
        const float v = (float) head.dot(h.data(), c.ids()[i]);
        if (v > best) {
            best = v;
            amax_sub = c.ids()[i];
        }
    }

    double best_full = -INFINITY;
    amax_full = -1;
    for (int64_t r = 0; r < n_rows; ++r) {
        const double v = head.dot(h.data(), r);
        if (v > best_full) {
            best_full = v;
            amax_full = (int32_t) r;
        }
    }

    if (!mipmoe_lm_shortlist_core::bound_holds(best, h_norm(h), c.max_norm_unselected(), margin)) {
        return false;
    }

    // decided: the shortlisted argmax must be the full-vocab argmax
    CHECK(amax_sub == amax_full);
    return true;
}

int main() {
    std::mt19937 rng(1234);

    test_head head(rng);

    mipmoe_lm_shortlist_core core;
    core.set_norms(head.norm);

    CHECK(core.n_rows() == n_rows);

    // a fake prompt of token ids
    std::vector<int32_t> tokens(300);
    for (auto & t : tokens) {
        t = (int32_t) (rng() % n_rows);
    }

    const int64_t n_short  = 512;
    const int64_t n_inject = 64;

    // shortlist shape: exactly n_short ids, injected prompt ids present, no duplicates
    {
        mipmoe_lm_shortlist_core c = core;
        c.build(tokens.data(), (int64_t) tokens.size(), n_short, n_inject);

        CHECK(c.n_ids() == n_short);

        std::vector<uint8_t> seen(n_rows, 0);
        bool dup = false;
        for (int64_t i = 0; i < c.n_ids(); ++i) {
            CHECK(c.ids()[i] >= 0 && c.ids()[i] < n_rows);
            dup = dup || seen[c.ids()[i]] != 0;
            seen[c.ids()[i]] = 1;
        }
        CHECK(!dup);

        int64_t injected = 0;
        for (int64_t i = (int64_t) tokens.size() - 1; i >= 0 && injected < n_inject; --i) {
            if (seen[tokens[i]]) {
                injected++;
            }
        }
        CHECK(injected == n_inject);
    }

    // random hidden states mostly fall back, states aligned with a shortlisted row
    // mostly decide: every decided case must be exact
    int64_t n_decided  = 0;
    int64_t n_fallback = 0;

    {
        mipmoe_lm_shortlist_core c = core;
        c.build(tokens.data(), (int64_t) tokens.size(), n_short, n_inject);

        for (int trial = 0; trial < 200; ++trial) {
            std::vector<float> h = random_h(rng);

            if (trial % 2 == 1) {
                // align with a shortlisted row, plus noise
                const int32_t r = c.ids()[rng() % c.n_ids()];
                std::normal_distribution<float> noise(0.0f, 0.05f);
                for (int64_t j = 0; j < n_embd; ++j) {
                    h[j] = 3.0f*head.w[r*n_embd + j] + noise(rng);
                }
            } else {
                const float scale = 1.0f + 10.0f*(float) (trial % 10);
                for (auto & v : h) {
                    v *= scale;
                }
            }

            int32_t amax_sub = -1;
            int32_t amax_full = -1;
            if (run_case(core, head, h, tokens.data(), (int64_t) tokens.size(), n_short, n_inject, amax_sub, amax_full, 0.0f)) {
                n_decided++;
            } else {
                n_fallback++;
            }
        }
    }
    std::printf("cases: decided = %lld, fallback = %lld\n", (long long) n_decided, (long long) n_fallback);
    CHECK(n_decided > 0);
    CHECK(n_fallback > 0);
    CHECK(n_decided + n_fallback == 200);

    // guaranteed decide: one dominant row that is selected by the prior
    {
        test_head spike_head = head;
        std::fill(spike_head.w.begin() + 0*n_embd, spike_head.w.begin() + 1*n_embd, 0.0f);
        spike_head.w[0] = 100.0f;
        spike_head.norm[0] = 100.0f;

        mipmoe_lm_shortlist_core spike_core;
        spike_core.set_norms(spike_head.norm);

        std::vector<float> h(n_embd, 0.0f);
        h[0] = 1.0f;

        int32_t amax_sub = -1;
        int32_t amax_full = -1;
        const bool decided = run_case(spike_core, spike_head, h, nullptr, 0, n_short, 0, amax_sub, amax_full, 0.0f);
        CHECK(decided);
        CHECK(amax_sub == 0);
    }

    // guaranteed fallback: h points at the smallest unselected row, its norm is
    // below max_norm_unselected so the bound stays above every shortlisted logit
    {
        mipmoe_lm_shortlist_core c = core;
        c.build(nullptr, 0, n_short, 0);

        std::vector<uint8_t> selected(n_rows, 0);
        for (int64_t i = 0; i < c.n_ids(); ++i) {
            selected[c.ids()[i]] = 1;
        }

        int64_t r_out  = -1;
        float   r_norm = INFINITY;
        for (int64_t r = 0; r < n_rows; ++r) {
            if (!selected[r] && head.norm[r] < r_norm) {
                r_out  = r;
                r_norm = head.norm[r];
            }
        }
        CHECK(r_out >= 0);
        CHECK(r_norm < c.max_norm_unselected());

        std::vector<float> h(n_embd);
        for (int64_t j = 0; j < n_embd; ++j) {
            h[j] = 10.0f*head.w[r_out*n_embd + j];
        }

        int32_t amax_sub = -1;
        int32_t amax_full = -1;
        const bool decided = run_case(core, head, h, nullptr, 0, n_short, 0, amax_sub, amax_full, 0.0f);
        CHECK(!decided);
    }

    // margin: a value exactly at the bound must not decide
    CHECK(!mipmoe_lm_shortlist_core::bound_holds(1.0f, 1.0f, 1.0f, 0.01f));
    CHECK( mipmoe_lm_shortlist_core::bound_holds(1.0f, 1.0f, 1.0f, 0.0f));

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
