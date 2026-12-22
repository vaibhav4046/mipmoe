// Bench and verification for the repacked IQ2_XXS GEMV kernels.
//
// For each shape: quantize random weights to IQ2_XXS with ggml, repack them,
// check the repacked GEMV against a double-precision reference built from the
// ggml dequantizer, then time the ggml CPU baseline, the AVX2 path and the
// AVX-VNNI path. GB/s always counts the original IQ2_XXS matrix bytes, so all
// rows are directly comparable.

#include "repack_vnni.h"

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

typedef std::chrono::steady_clock Clock;

static double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Median of the per-call times: the host runs background services, so a mean
// would be dominated by occasional preemption outliers.
template <class F>
static double median_ms(F&& call, int iters) {
    std::vector<double> ms;
    ms.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        call();
        const auto t1 = Clock::now();
        ms.push_back(ms_since(t0, t1));
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

// ggml CPU baseline, same code path as the reference harness.
static double bench_ggml(const char* name, int64_t M, int64_t K, int n_threads, int iters) {
    ggml_init_params params = {512ull * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ2_XXS, K, M);
    ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, n_threads);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::vector<float> src((size_t)M * K);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (float)((int)(i * 2654435761u) % 1000) / 1000.0f - 0.5f;
    std::vector<float> im((size_t)K, 1.0f);
    ggml_quantize_chunk(GGML_TYPE_IQ2_XXS, src.data(), w->data, 0, M, K, im.data());
    std::vector<float> xv((size_t)K);
    for (int64_t i = 0; i < K; ++i) xv[i] = (float)((int)(i * 40503u) % 100) / 100.0f - 0.5f;
    memcpy(x->data, xv.data(), (size_t)K * sizeof(float));

    ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    double ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) ms = std::min(ms, median_ms([&] { ggml_backend_graph_compute(be, gf); }, iters));
    const double gbs = (double)ggml_nbytes(w) / 1e9 / (ms / 1e3);
    std::printf("[GGML IQ2_XXS %-10s] M=%6lld K=%5lld threads=%2d | %8.3f ms | %6.2f GB/s (y0=%.3f)\n",
            name, (long long)M, (long long)K, n_threads, ms, gbs, ((const float*)y->data)[0]);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return gbs;
}

static void fill_inputs(int M, int K, std::vector<float>& src, std::vector<float>& xv) {
    src.resize((size_t)M * K);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (float)((int)(i * 2654435761u) % 1000) / 1000.0f - 0.5f;
    xv.resize((size_t)K);
    for (int64_t i = 0; i < K; ++i) xv[i] = (float)((int)(i * 40503u) % 100) / 100.0f - 0.5f;
}

static double bench_mipmoe(const char* name, const char* path, const mipmoe::VnniMatrix& w,
                           const int8_t* xq, const float* xs, int nthreads, int iters, bool vnni) {
    std::vector<float> y(w.M);
    const double bytes = (double)w.M * w.K * 66.0 / 256.0;
    auto call = [&] {
        if (vnni) {
            mipmoe::vnni_gemv_vnni(w, xq, xs, y.data(), nthreads);
        } else {
            mipmoe::vnni_gemv_avx2(w, xq, xs, y.data(), nthreads);
        }
    };
    call();  // warmup, also creates the worker pool
    double ms = 1e30;
    for (int rep = 0; rep < 3; ++rep) ms = std::min(ms, median_ms(call, iters));
    const double gbs = bytes / 1e9 / (ms / 1e3);
    std::printf("[MIPMoE %-5s %-10s] M=%6d K=%5d threads=%2d | %8.3f ms | %6.2f GB/s (y0=%.3f)\n", path,
            name, w.M, w.K, nthreads, ms, gbs, y[0]);
    return gbs;
}

// Compares the kernel output with a double-precision dot of the ggml
// dequantized weights and the dequantized int8 activations.
static bool verify(const char* name, const void* iq2, const mipmoe::VnniMatrix& w, const int8_t* xq,
                   const float* xs, bool vnni) {
    std::vector<float> y(w.M);
    if (vnni) {
        mipmoe::vnni_gemv_vnni(w, xq, xs, y.data(), 8);
    } else {
        mipmoe::vnni_gemv_avx2(w, xq, xs, y.data(), 8);
    }
    const ggml_type_traits* tt = ggml_get_type_traits(GGML_TYPE_IQ2_XXS);
    const size_t row_bytes = (size_t)(w.K / 256) * 66;
    std::vector<float> wf(w.K);
    std::vector<double> ref(w.M);
    double max_abs_ref = 0.0;
    for (int r = 0; r < w.M; ++r) {
        tt->to_float((const uint8_t*)iq2 + (size_t)r * row_bytes, wf.data(), w.K);
        double acc = 0.0;
        for (int k = 0; k < w.K; ++k) {
            acc += (double)wf[k] * (double)xq[k] * (double)xs[k / 32];
        }
        ref[r] = acc;
        max_abs_ref = std::max(max_abs_ref, std::fabs(acc));
    }
    // Rows whose value is tiny compared to the matrix scale are dominated by
    // absolute rounding, so the per-row relative error is floored at 1e-3 of
    // the largest row and the global relative error is reported as well.
    const double eps = 1e-3 * max_abs_ref;
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (int r = 0; r < w.M; ++r) {
        const double e = std::fabs((double)y[r] - ref[r]);
        max_abs = std::max(max_abs, e);
        max_rel = std::max(max_rel, e / std::max(std::fabs(ref[r]), eps));
    }
    const bool ok = max_rel <= 1e-4;
    std::printf("[VERIFY %-5s %-10s] rows=%6d max|y-ref|=%9.3e rel(global)=%9.3e rel(row,max)=%9.3e (tol 1e-4) %s\n",
            vnni ? "VNNI" : "AVX2", name, w.M, max_abs, max_abs / max_abs_ref, max_rel, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_case(const char* name, int M, int K, int iters) {
    std::printf("\n== %s: M=%d K=%d ==\n", name, M, K);
    std::vector<float> src, xv;
    fill_inputs(M, K, src, xv);

    const size_t row_size = ggml_row_size(GGML_TYPE_IQ2_XXS, K);
    std::vector<uint8_t> iq2(row_size * M);
    std::vector<float> im(K, 1.0f);
    ggml_quantize_chunk(GGML_TYPE_IQ2_XXS, src.data(), iq2.data(), 0, M, K, im.data());

    mipmoe::VnniMatrix w;
    if (!mipmoe::vnni_repack(w, iq2.data(), M, K)) {
        std::printf("repack failed\n");
        return false;
    }
    std::printf("repacked %zu -> %zu bytes per matrix (%.3fx)\n", iq2.size(), w.data.size(),
            (double)w.data.size() / (double)iq2.size());

    std::vector<int8_t> xq(K);
    std::vector<float> xs(K / 32);
    mipmoe::vnni_quantize_x(xv.data(), K, xq.data(), xs.data());

    bool ok = verify(name, iq2.data(), w, xq.data(), xs.data(), false);
    if (mipmoe::vnni_cpu_supported()) {
        ok = verify(name, iq2.data(), w, xq.data(), xs.data(), true) && ok;
    } else {
        std::printf("[VERIFY VNNI %-10s] skipped: VNNI path not usable on this CPU/build\n", name);
    }

    bench_ggml(name, M, K, 8, iters);
    bench_mipmoe(name, "AVX2", w, xq.data(), xs.data(), 8, iters, false);
    bench_mipmoe(name, "AVX2", w, xq.data(), xs.data(), 10, iters, false);
    bench_mipmoe(name, "AVX2", w, xq.data(), xs.data(), 12, iters, false);
    if (mipmoe::vnni_cpu_supported()) {
        bench_mipmoe(name, "VNNI", w, xq.data(), xs.data(), 8, iters, true);
        bench_mipmoe(name, "VNNI", w, xq.data(), xs.data(), 12, iters, true);
    } else {
        std::printf("[MIPMoE VNNI %-10s] skipped: VNNI path not usable on this CPU/build\n", name);
    }
    return ok;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
    // The host runs background services; raise priority so both the ggml
    // baseline and the MipMoE kernels are measured without preemption noise.
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif
    std::printf("VNNI path: %s\n", mipmoe::vnni_cpu_supported() ? "yes" : "no");
    bool ok = true;
    ok = run_case("L3-warm", 4096, 4096, 20) && ok;
    ok = run_case("RAM-cold", 49152, 4096, 8) && ok;
    std::printf("\noverall: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
