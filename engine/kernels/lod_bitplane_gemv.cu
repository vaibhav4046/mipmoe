// MipMoE warp-cooperative fused bit-plane GEMV (CUDA sm_86 / sm_89 / sm_90).
//
// SOURCE-ALIGNED ONLY: this kernel matches the group_size=128 layout of the
// Python repacker and the AVX2 CPU kernel, but no CUDA timing is claimed here.
// On hosts without nvcc it is NOT compiled and remains pending local CUDA
// Toolkit verification (see docs/VERIFICATION_REPORT.md).
//
// Reads LOD-0 (2-bit) or fuses LOD-0 + LOD-1 (4-bit) in registers using 32-bit
// coalesced loads (16 two-bit weights per word) and a __shfl_down_sync warp
// reduction. No dequantized FP16 weight array is written back to VRAM.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

__global__ void lod_bitplane_gemv_warp(
    const std::uint32_t* __restrict__ lod0_words,
    const std::uint32_t* __restrict__ lod1_words,
    const float* __restrict__ scales,       // [M, G]
    const float* __restrict__ zero_points,  // [M, G]
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    int G,
    int group_size,
    bool use_lod1) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= M) return;

    const int words = K >> 4;  // 16 two-bit codes per uint32_t
    const std::uint32_t* p0 = lod0_words + static_cast<std::size_t>(warp_id) * words;
    const std::uint32_t* p1 =
        use_lod1 ? (lod1_words + static_cast<std::size_t>(warp_id) * words) : nullptr;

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
            const int k = base_k + j;
            const int g = k / group_size;
            const std::size_t meta = static_cast<std::size_t>(warp_id) * G + g;
            const float value = zero_points[meta] + scales[meta] * q;
            acc = fmaf(value, x[k], acc);
        }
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
    CUDA_CHECK(cudaMemcpy(d_scales, ones.data(), ones.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zps, ones.data(), ones.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    std::vector<float> x(K, 0.25f);
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 256;  // 8 warps per block
    const int blocks = (M + 7) / 8;

    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (bool use_lod1 : {false, true}) {
        lod_bitplane_gemv_warp<<<blocks, threads>>>(
            reinterpret_cast<const std::uint32_t*>(d_lod0),
            reinterpret_cast<const std::uint32_t*>(d_lod1),
            d_scales, d_zps, d_x, d_y, M, K, G, group_size, use_lod1);
        CUDA_CHECK(cudaDeviceSynchronize());

        const int iters = 200;
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; ++i) {
            lod_bitplane_gemv_warp<<<blocks, threads>>>(
                reinterpret_cast<const std::uint32_t*>(d_lod0),
                reinterpret_cast<const std::uint32_t*>(d_lod1),
                d_scales, d_zps, d_x, d_y, M, K, G, group_size, use_lod1);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        const double avg_s = (ms / 1000.0) / iters;
        const double bytes =
            (use_lod1 ? 2.0 : 1.0) * static_cast<double>(packed_bytes)
            + static_cast<double>(K + 2 * M * G) * sizeof(float);
        std::printf("[CUDA %s] M=%d K=%d group_size=%d | %.3f ms | %.2f GB/s\n",
                    use_lod1 ? "LOD-0+1 (4-bit)" : "LOD-0 (2-bit)  ",
                    M, K, group_size, avg_s * 1000.0, (bytes / 1e9) / avg_s);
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
