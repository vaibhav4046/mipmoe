// Optimized MipMoE bit-plane GEMV (sm_86).
//
// Same group_size=128 / 2-bit LOD-0 / fused 4-bit layout as the reference kernel,
// but removes the three things that capped it at ~11-20% of peak bandwidth:
//
//   1. Runtime `use_lod1` branch inside the unrolled inner loop -> template.
//   2. scales[meta] / zero_points[meta] reloaded for EVERY one of 16 weights
//      -> hoisted once per 32-bit word.
//   3. Per-weight dequant `z + s*q` float op -> algebraic factorization:
//        sum((z + s*q) * x) = z * sum(x) + s * sum(q*x)
//      computed once per word with two FMAs instead of 16 dequant multiplies.
//
// Activation vector x is staged in shared memory (one 16 KB tile, reused by
// every output row) so the inner loop reads no global activation memory.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

// Variant B: vectorized uint4 weight loads + __ldg activation reads (L1/RO cache),
// no shared-memory staging (avoids the 4-way bank conflict of sx[lane*16+j]).
template <bool USE_LOD1>
__global__ void lod_bitplane_gemv_u4(
    const std::uint32_t* __restrict__ lod0_words,
    const std::uint32_t* __restrict__ lod1_words,
    const float* __restrict__ scales, const float* __restrict__ zero_points,
    const float* __restrict__ x, float* __restrict__ y,
    int M, int K, int G, int group_size) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M) return;
    const int words = K >> 4;              // 16 two-bit codes per uint32
    const int vecs = words >> 2;           // 4 words per uint4
    const uint4* p0 = reinterpret_cast<const uint4*>(
        lod0_words + static_cast<std::size_t>(warp_id) * words);
    const uint4* p1 = reinterpret_cast<const uint4*>(
        lod1_words + static_cast<std::size_t>(warp_id) * words);
    float acc = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 q0 = p0[v];
        const uint4 q1 = USE_LOD1 ? p1[v] : uint4{0u, 0u, 0u, 0u};
        const std::uint32_t words4[4] = {q0.x, q0.y, q0.z, q0.w};
        const std::uint32_t words4b[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const int w = (v << 2) + wi;
            const int k0 = w << 4;
            const int g = w / (group_size / 16);
            const std::size_t meta = static_cast<std::size_t>(warp_id) * G + g;
            const float s = scales[meta];
            const float z = zero_points[meta];
            const std::uint32_t b0 = words4[wi];
            const std::uint32_t b1 = words4b[wi];
            float xsum = 0.0f, qx = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float xv = __ldg(&x[k0 + j]);
                const int msb = (b0 >> (j * 2)) & 0x3;
                const int q = USE_LOD1 ? ((msb << 2) | ((b1 >> (j * 2)) & 0x3)) : (msb * 4 + 1);
                xsum += xv;
                qx = fmaf(static_cast<float>(q), xv, qx);
            }
            const float qx_full = USE_LOD1 ? qx : (qx + 0.5f * xsum);
            acc += fmaf(z, xsum, s * qx_full);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffff, acc, offset);
    if (lane == 0) y[warp_id] = acc;
}

// Reference kernel copied verbatim from lod_bitplane_gemv.cu for element-wise
// correctness comparison of the optimized path.
__global__ void lod_bitplane_gemv_ref(
    const std::uint32_t* __restrict__ lod0_words,
    const std::uint32_t* __restrict__ lod1_words,
    const float* __restrict__ scales, const float* __restrict__ zero_points,
    const float* __restrict__ x, float* __restrict__ y,
    int M, int K, int G, int group_size, bool use_lod1) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M) return;
    const int words = K >> 4;
    const std::uint32_t* p0 = lod0_words + static_cast<std::size_t>(warp_id) * words;
    const std::uint32_t* p1 = use_lod1 ? (lod1_words + static_cast<std::size_t>(warp_id) * words) : nullptr;
    float acc = 0.0f;
    for (int w = lane; w < words; w += 32) {
        const std::uint32_t b0 = p0[w];
        const std::uint32_t b1 = use_lod1 ? p1[w] : 0u;
        const int base_k = w << 4;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int msb = (b0 >> (j * 2)) & 0x3;
            const float q = use_lod1
                ? static_cast<float>((msb << 2) | ((b1 >> (j * 2)) & 0x3))
                : (static_cast<float>(msb) * 4.0f + 1.5f);
            const int g = (base_k + j) / group_size;
            const std::size_t meta = static_cast<std::size_t>(warp_id) * G + g;
            const float value = zero_points[meta] + scales[meta] * q;
            acc = fmaf(value, x[base_k + j], acc);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffff, acc, offset);
    if (lane == 0) y[warp_id] = acc;
}

template <bool USE_LOD1>
__global__ void lod_bitplane_gemv_opt(
    const std::uint32_t* __restrict__ lod0_words,
    const std::uint32_t* __restrict__ lod1_words,
    const float* __restrict__ scales,
    const float* __restrict__ zero_points,
    const float* __restrict__ x_global,
    float* __restrict__ y,
    int M, int K, int G, int group_size) {
    // Transposed shared layout: sx_t[j*words + w] instead of sx[w*16 + j].
    // Lane l reads sx_t[j*words + (lane + 32*i)]: consecutive lanes hit
    // consecutive banks, removing the 16-way bank conflict of the row layout.
    extern __shared__ float sx_t[];
    const int words = K >> 4;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const int w = i >> 4;
        const int j = i & 15;
        sx_t[j * words + w] = x_global[i];
    }
    __syncthreads();

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M) return;

    const std::uint32_t* p0 = lod0_words + static_cast<std::size_t>(warp_id) * words;
    const std::uint32_t* p1 =
        USE_LOD1 ? (lod1_words + static_cast<std::size_t>(warp_id) * words) : nullptr;

    float acc = 0.0f;
    for (int w = lane; w < words; w += 32) {
        const int k0 = w << 4;
        const int g = w / (group_size / 16);
        const std::size_t meta = static_cast<std::size_t>(warp_id) * G + g;
        const float s = scales[meta];
        const float z = zero_points[meta];
        const std::uint32_t b0 = p0[w];
        const std::uint32_t b1 = USE_LOD1 ? p1[w] : 0u;

        float xsum = 0.0f;
        float qx = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float xv = sx_t[j * words + w];
            const int msb = (b0 >> (j * 2)) & 0x3;
            const int q = USE_LOD1 ? ((msb << 2) | ((b1 >> (j * 2)) & 0x3))
                                   : (msb * 4 + 1);
            xsum += xv;
            qx = fmaf(static_cast<float>(q), xv, qx);
        }
        // sum((z + s*q)*x) = z*sum(x) + s*sum(q*x). For 2-bit the code layout
        // is q_code*4+1.5; we used q=msb*4+1 above, so restore the +0.5 offset.
        const float qx_full = USE_LOD1 ? qx : (qx + 0.5f * xsum);
        acc += fmaf(z, xsum, s * qx_full);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }
    if (lane == 0) y[warp_id] = acc;
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));  \
            return 1;                                                           \
        }                                                                       \
    } while (0)

int main() {
    const int M = 4096;
    const int K = 4096;
    const int group_size = 128;
    const int G = K / group_size;
    const std::size_t packed_bytes = static_cast<std::size_t>(M) * (K / 4);

    std::uint8_t *d_lod0 = nullptr, *d_lod1 = nullptr;
    float *d_scales = nullptr, *d_zps = nullptr, *d_x = nullptr, *d_y = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lod0, packed_bytes));
    CUDA_CHECK(cudaMalloc(&d_lod1, packed_bytes));
    CUDA_CHECK(cudaMalloc(&d_scales, static_cast<std::size_t>(M) * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zps, static_cast<std::size_t>(M) * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_lod0, 0x55, packed_bytes));
    CUDA_CHECK(cudaMemset(d_lod1, 0xAA, packed_bytes));
    std::vector<float> ones(static_cast<std::size_t>(M) * G, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_scales, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zps, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> x(K, 0.25f);
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (M + 7) / 8;
    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Correctness: element-wise compare optimized vs reference for both modes.
    {
        float *d_ref = nullptr, *d_opt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_opt, M * sizeof(float)));
        for (int mode = 0; mode < 2; ++mode) {
            const bool lod1 = (mode == 1);
            lod_bitplane_gemv_ref<<<blocks, threads>>>(
                reinterpret_cast<const std::uint32_t*>(d_lod0),
                reinterpret_cast<const std::uint32_t*>(d_lod1),
                d_scales, d_zps, d_x, d_ref, M, K, G, group_size, lod1);
            if (lod1)
                lod_bitplane_gemv_opt<true><<<blocks, threads, K * sizeof(float)>>>(
                    reinterpret_cast<const std::uint32_t*>(d_lod0),
                    reinterpret_cast<const std::uint32_t*>(d_lod1),
                    d_scales, d_zps, d_x, d_opt, M, K, G, group_size);
            else
                lod_bitplane_gemv_opt<false><<<blocks, threads, K * sizeof(float)>>>(
                    reinterpret_cast<const std::uint32_t*>(d_lod0),
                    reinterpret_cast<const std::uint32_t*>(d_lod1),
                    d_scales, d_zps, d_x, d_opt, M, K, G, group_size);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hr(M), ho(M);
            CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, M * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ho.data(), d_opt, M * sizeof(float), cudaMemcpyDeviceToHost));
            float max_abs = 0.0f, max_rel = 0.0f;
            int mismatches = 0;
            for (int i = 0; i < M; ++i) {
                const float d = std::fabs(hr[i] - ho[i]);
                max_abs = std::max(max_abs, d);
                max_rel = std::max(max_rel, d / std::max(1.0f, std::fabs(hr[i])));
                if (d > 1e-3f * std::max(1.0f, std::fabs(hr[i]))) ++mismatches;
            }
            std::printf("[opt verify %s] max_abs=%.5f max_rel=%.7f mismatches=%d/%d ref0=%.4f opt0=%.4f\n",
                        lod1 ? "4-bit" : "2-bit", max_abs, max_rel, mismatches, M, hr[0], ho[0]);
        }
        CUDA_CHECK(cudaFree(d_ref));
        CUDA_CHECK(cudaFree(d_opt));
    }

    const int iters = 200;
    // u4 variant timing + correctness (2-bit).
    {
        float* d_u4 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_u4, M * sizeof(float)));
        lod_bitplane_gemv_u4<false><<<blocks, threads>>>(
            reinterpret_cast<const std::uint32_t*>(d_lod0),
            reinterpret_cast<const std::uint32_t*>(d_lod1),
            d_scales, d_zps, d_x, d_u4, M, K, G, group_size);
        CUDA_CHECK(cudaDeviceSynchronize());
        float* d_refv = nullptr;
        CUDA_CHECK(cudaMalloc(&d_refv, M * sizeof(float)));
        lod_bitplane_gemv_ref<<<blocks, threads>>>(
            reinterpret_cast<const std::uint32_t*>(d_lod0),
            reinterpret_cast<const std::uint32_t*>(d_lod1),
            d_scales, d_zps, d_x, d_refv, M, K, G, group_size, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hu(M), hr(M);
        CUDA_CHECK(cudaMemcpy(hu.data(), d_u4, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hr.data(), d_refv, M * sizeof(float), cudaMemcpyDeviceToHost));
        float max_abs = 0.0f;
        for (int i = 0; i < M; ++i) max_abs = std::max(max_abs, std::fabs(hu[i] - hr[i]));
        std::printf("[u4 verify 2-bit] max_abs=%.5f\n", max_abs);
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i)
            lod_bitplane_gemv_u4<false><<<blocks, threads>>>(
                reinterpret_cast<const std::uint32_t*>(d_lod0),
                reinterpret_cast<const std::uint32_t*>(d_lod1),
                d_scales, d_zps, d_x, d_u4, M, K, G, group_size);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        const double avg_s = (ms / 1000.0) / iters;
        const double bytes = static_cast<double>(packed_bytes)
            + static_cast<double>(K + 2 * M * G) * sizeof(float);
        std::printf("[CUDA u4 LOD-0(2-bit) ] M=%d K=%d | %.3f ms | %.2f GB/s\n",
                    M, K, avg_s * 1000.0, (bytes / 1e9) / avg_s);
        CUDA_CHECK(cudaFree(d_u4));
        CUDA_CHECK(cudaFree(d_refv));
    }
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) {
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; ++i)
                lod_bitplane_gemv_opt<false><<<blocks, threads, K * sizeof(float)>>>(
                    reinterpret_cast<const std::uint32_t*>(d_lod0),
                    reinterpret_cast<const std::uint32_t*>(d_lod1),
                    d_scales, d_zps, d_x, d_y, M, K, G, group_size);
        } else {
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; ++i)
                lod_bitplane_gemv_opt<true><<<blocks, threads, K * sizeof(float)>>>(
                    reinterpret_cast<const std::uint32_t*>(d_lod0),
                    reinterpret_cast<const std::uint32_t*>(d_lod1),
                    d_scales, d_zps, d_x, d_y, M, K, G, group_size);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        const double avg_s = (ms / 1000.0) / iters;
        const double bytes =
            (mode == 1 ? 2.0 : 1.0) * static_cast<double>(packed_bytes)
            + static_cast<double>(K + 2 * M * G) * sizeof(float);
        std::printf("[CUDA opt %s] M=%d K=%d | %.3f ms | %.2f GB/s\n",
                    mode == 1 ? "LOD-0+1(4-bit)" : "LOD-0(2-bit)  ",
                    M, K, avg_s * 1000.0, (bytes / 1e9) / avg_s);
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_lod0));
    CUDA_CHECK(cudaFree(d_lod1));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_zps));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    return 0;
}
