#include "runtime.h"

#include <algorithm>
#include <cstdio>
#include <fstream>

static constexpr uint64_t MiB = 1024ull*1024;

bool runtime::open(const std::string & inventory, const std::vector<std::string> & shards, const kv_layout & kv,
        const std::string & nvme_path) {
    shards_ = shards;
    kv_     = kv;

    std::ifstream in(inventory);
    if (!in) {
        std::fprintf(stderr, "runtime: cannot open %s\n", inventory.c_str());
        return false;
    }

    placement_table policy;
    policy.add("per_layer_token_embd", placement_tier::nvme, 0);
    policy.add("ffn_gate_exps",       placement_tier::host, 0);
    policy.add("ffn_up_exps",         placement_tier::host, 0);
    policy.add("ffn_down_exps",       placement_tier::host, 0);
    policy.add("ffn_gate_inp",        placement_tier::vram, 0);

    placement_table accounting;
    tensor_ref t;
    size_t idx = 0;
    while (in >> t.name >> t.bytes >> t.shard >> t.offset) {
        accounting.add(t.name, policy.lookup(t.name), t.bytes);
        t.plan_index = idx++;
        tensors_.push_back(t);
    }
    // the KV rows are part of the same plan
    accounting.add("kv_rows", placement_tier::nvme, kv.total_bytes());
    kv_plan_index_ = idx;

    placement_budget budget;
    budget.vram        = 6144*MiB;
    budget.pinned_host = 2048*MiB;
    budget.host        = 16000*MiB;
    budget.nvme        = 2000000*MiB;

    plan_ = accounting.plan(256, budget);
    if (!plan_.fits) {
        std::fprintf(stderr, "runtime: placement does not fit\n");
        return false;
    }

    if (!vram_.open_host(placement_tier::vram, plan_.used.vram)) {
        return false;
    }
    if (!host_.open_host(placement_tier::host, plan_.used.host)) {
        return false;
    }
    if (!nvme_.open_file(placement_tier::nvme, plan_.used.nvme, nvme_path)) {
        return false;
    }
    return true;
}

const uint8_t * runtime::load(const std::string & name) {
    for (const tensor_ref & t : tensors_) {
        if (t.name != name) {
            continue;
        }
        const placement_plan_entry & e = plan_.entries[t.plan_index];
        tier_arena & a = arena(e.tier);
        uint8_t * p = a.at(e.offset);
        if (p == nullptr || !a.commit(e.offset, e.bytes)) {
            return nullptr;
        }
        std::ifstream src(shards_[t.shard], std::ios::binary);
        if (!src) {
            return nullptr;
        }
        src.seekg((std::streamoff) t.offset);
        src.read((char *) p, (std::streamsize) t.bytes);
        if ((uint64_t) src.gcount() != t.bytes) {
            return nullptr;
        }
        return p;
    }
    return nullptr;
}

uint8_t * runtime::kv_row(int32_t layer, int32_t pos) {
    if (layer < 0 || layer >= kv_.n_layer || pos < 0 || pos >= kv_.n_ctx) {
        return nullptr;
    }
    return nvme_.at(kv_.offset(layer, pos));
}

bool executor::route_step(const float * x, int n_in, float * logits, int n_out) {
    const uint8_t * w = rt_.load("blk.0.ffn_gate_inp.weight");
    if (w == nullptr) {
        return false;
    }
    const float * W = (const float *) w;
    for (int o = 0; o < n_out; ++o) {
        const float * row = W + (size_t) o * n_in;
        float acc = 0.0f;
        for (int i = 0; i < n_in; ++i) {
            acc += row[i] * x[i];
        }
        logits[o] = acc;
    }
    return true;
}

int32_t executor::top_k(const float * logits, int n, int k, int32_t * ids) {
    int32_t n_sel = 0;
    for (int o = 0; o < n; ++o) {
        int32_t pos = n_sel;
        for (int j = 0; j < n_sel; ++j) {
            if (logits[o] > logits[ids[j]] || (logits[o] == logits[ids[j]] && o < ids[j])) {
                pos = j;
                break;
            }
        }
        if (pos >= k) {
            continue; // worse than every kept expert
        }
        for (int32_t j = std::min<int32_t>(n_sel, k - 1); j > pos; --j) {
            ids[j] = ids[j - 1];
        }
        ids[pos] = o;
        if (n_sel < k) {
            n_sel++;
        }
    }
    return n_sel;
}

static float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void dequantize_q4_0_row(const uint8_t * src, float * dst, int32_t n) {
    for (int32_t i = 0; i + 32 <= n; i += 32) {
        uint16_t d_bits;
        memcpy(&d_bits, src, sizeof(d_bits));
        const float d = fp16_to_fp32(d_bits);
        const uint8_t * qs = src + 2;
        for (int j = 0; j < 16; ++j) {
            dst[i + j]      = d * (float) ((int) (qs[j] & 0x0F) - 8);
            dst[i + j + 16] = d * (float) ((int) (qs[j] >>   4) - 8);
        }
        src += 18;
    }
}

static void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>   4) | ((q[j    ] >> 6) << 4);
    }
}

void dequantize_q4_K_row(const uint8_t * src, float * dst, int32_t n) {
    for (int32_t i = 0; i + 256 <= n; i += 256) {
        uint16_t d_bits;
        uint16_t dmin_bits;
        memcpy(&d_bits,    src,      sizeof(d_bits));
        memcpy(&dmin_bits, src + 2,  sizeof(dmin_bits));
        const float d    = fp16_to_fp32(d_bits);
        const float dmin = fp16_to_fp32(dmin_bits);
        const uint8_t * scales = src + 4;
        const uint8_t * q      = src + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = dmin * m;
            for (int l = 0; l < 32; ++l) {
                dst[i + j + l]      = d1 * (q[l] & 0x0F) - m1;
                dst[i + j + 32 + l] = d2 * (q[l] >>   4) - m2;
            }
            q  += 32;
            is += 2;
        }
        src += 144;
    }
}
