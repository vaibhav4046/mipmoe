// Repacked IQ2_XXS weight matrix and int8 GEMV kernels (AVX-VNNI + AVX2).
//
// The IQ2_XXS block format stores, per 256 values, 32 grid-index bytes, 32
// sign/scale bytes and one fp16 scale. Decoding it in the GEMV is expensive, so
// the weights are repacked once at load time into the layout documented in
// repack_vnni.cpp: 2-bit magnitude codes, 1-bit signs and the per-32 scales.
#pragma once

#include <cstdint>
#include <vector>

namespace apex {

struct VnniMatrix {
    int M = 0;          // rows
    int K = 0;          // columns, multiple of 256
    int stride = 0;     // bytes per row
    int n_values = 0;   // distinct IQ2 magnitudes (<= 3)
    uint8_t mags[3] = {0, 0, 0};
    std::vector<uint8_t> data;
};

// Whether the compiled AVX-VNNI kernel can run on this CPU: AVX-VNNI
// (CPUID leaf 7, subleaf 1, EAX bit 4), plus AVX512_VNNI/AVX512VL for MSVC,
// which compiles the dpbusd intrinsic to EVEX.
bool vnni_cpu_supported();

// Repacks an M x K IQ2_XXS matrix (ggml block layout, 66 bytes per 256 values).
bool vnni_repack(VnniMatrix& out, const void* iq2, int M, int K);

// Quantizes x[K] to int8 with one scale per 32 values (xs has K/32 entries).
void vnni_quantize_x(const float* x, int K, int8_t* xq, float* xs);

// y[M] = W x, one row per thread chunk. nthreads <= 1 runs on the caller thread.
// The worker pool (and its thread pinning) is shared, so calls must not run
// concurrently from several caller threads.
void vnni_gemv(const VnniMatrix& w, const int8_t* xq, const float* xs, float* y, int nthreads);

// y[0..r1-r0) = W[r0..r1) x, same row kernel as vnni_gemv.
void vnni_gemv_rows(const VnniMatrix& w, int r0, int r1, const int8_t* xq, const float* xs, float* y, int nthreads);

// Explicit kernel selection (both consume the same repacked layout).
void vnni_gemv_avx2(const VnniMatrix& w, const int8_t* xq, const float* xs, float* y, int nthreads);
void vnni_gemv_vnni(const VnniMatrix& w, const int8_t* xq, const float* xs, float* y, int nthreads);

}  // namespace apex

// the llama.cpp patch names these by the earlier name of the project
namespace mipmoe = apex;
