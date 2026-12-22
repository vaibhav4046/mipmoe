// MipMoE v3 CUDA bit-plane GEMV + Fused Gate/Up+SwiGLU + Batched MoE + CUDA Graph (sm_86).
//
// Diagnoses and closes the gap vs 163.54 GB/s measured VRAM read peak:
//   1. Combined uint4 (128-bit) coalesced weight loads + zero-bank-conflict sx_t.
//   2. Group-hoisted metadata (1 scale+zp load per 128 weights when group_size=128).
//   3. Algebraic 2-bit hoist: (z + s*(4*msb + 1.5))*x = (z + 1.5*s)*sum(x) + (4*s)*sum(msb*x),
//      removing msb*4+1 integer ops from the inner 64-weight loop.
//   4. Multi-row per warp (ROWS_PER_WARP=2/4) + sub-warp tiling (LANES_PER_ROW=8 for K=512).
//   5. Fused Gate+Up+SwiGLU + Batched multi-expert launch + CUDA Graph capture.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(err));                              \
            return 1;                                                           \
        }                                                                       \
    } while (0)

__global__ void gemv_ref(
    const std::uint32_t* __restrict__ lod0_words,
    const std::uint32_t* __restrict__ lod1_words,
    const float* __restrict__ scales,
    const float* __restrict__ zero_points,
    const float* __restrict__ x,
    float* __restrict__ y,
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
            acc = fmaf(zero_points[meta] + scales[meta] * q, x[base_k + j], acc);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffff, acc, offset);
    if (lane == 0) y[warp_id] = acc;
}

__global__ void swiglu_ref(const float* __restrict__ gate, const float* __restrict__ up,
                           float* __restrict__ out, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__device__ __forceinline__ void load_x_to_sx_t(
    const float* __restrict__ x_global, float* __restrict__ sx_t, int K, int vecs) {
    const int k4 = K >> 2;
    // Padded stride (vecs+1): with stride == vecs, every store in a warp hits
    // the SAME bank (bank = v mod 32) -> 32-way conflict. Padding makes
    // bank = (slot + v) mod 32, conflict-free for both stores and reads.
    const int stride = vecs + 1;
    const float4* x4 = reinterpret_cast<const float4*>(x_global);
    for (int i4 = threadIdx.x; i4 < k4; i4 += blockDim.x) {
        const float4 val = x4[i4];
        const int idx = i4 << 2;
        const int v = idx >> 6;
        const int slot = idx & 63;
        sx_t[(slot + 0) * stride + v] = val.x;
        sx_t[(slot + 1) * stride + v] = val.y;
        sx_t[(slot + 2) * stride + v] = val.z;
        sx_t[(slot + 3) * stride + v] = val.w;
    }
    __syncthreads();
}

__device__ __forceinline__ float preload_x_tile(
    const float* __restrict__ sx_t, int vecs, int v, float x_reg[4][16]) {
    float xsum_4 = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const int base_slot = wi * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float xv = sx_t[(base_slot + j) * (vecs + 1) + v];
            x_reg[wi][j] = xv;
            xsum_4 += xv;
        }
    }
    return xsum_4;
}

template <bool USE_LOD1>
__device__ __forceinline__ float dot_u4_bitplane(
    const std::uint32_t* __restrict__ lod0,
    const std::uint32_t* __restrict__ lod1,
    int v, float s, float z, const float x_reg[4][16], float xsum_4) {
    const uint4 q0 = reinterpret_cast<const uint4*>(lod0)[v];
    const uint4 q1 = USE_LOD1 ? reinterpret_cast<const uint4*>(lod1)[v] : uint4{0u, 0u, 0u, 0u};
    const std::uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
    const std::uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
    float qx = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const std::uint32_t b0 = w0[wi];
        const std::uint32_t b1 = w1[wi];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int msb = (b0 >> (j * 2)) & 0x3;
            const int q = USE_LOD1 ? ((msb << 2) | ((b1 >> (j * 2)) & 0x3)) : msb;
            qx = fmaf(static_cast<float>(q), x_reg[wi][j], qx);
        }
    }
    if constexpr (USE_LOD1) {
        return fmaf(z, xsum_4, s * qx);
    } else {
        return fmaf(fmaf(1.5f, s, z), xsum_4, (4.0f * s) * qx);
    }
}

template <bool USE_LOD1, int ROWS_PER_WARP, int LANES_PER_ROW>
__global__ void gemv_v3_u4_smem(
    const std::uint32_t* __restrict__ lod0_words,
    const std::uint32_t* __restrict__ lod1_words,
    const float* __restrict__ scales,
    const float* __restrict__ zero_points,
    const float* __restrict__ x_global,
    float* __restrict__ y,
    int M, int K, int G, int group_size) {
    extern __shared__ float sx_t[];
    const int words = K >> 4;
    const int vecs = words >> 2;
    load_x_to_sx_t(x_global, sx_t, K, vecs);

    const int subwarps_per_block = blockDim.x / LANES_PER_ROW;
    const int subwarp_in_block = threadIdx.x / LANES_PER_ROW;
    const int lane = threadIdx.x & (LANES_PER_ROW - 1);
    const int row_base = (blockIdx.x * subwarps_per_block + subwarp_in_block) * ROWS_PER_WARP;
    if (row_base >= M) return;

    const int vecs_per_group = group_size >> 6;
    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int v = lane; v < vecs; v += LANES_PER_ROW) {
        const int g = v / vecs_per_group;
        float x_reg[4][16];
        const float xsum_4 = preload_x_tile(sx_t, vecs, v, x_reg);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row_base + r;
            if (row < M) {
                const std::size_t woff = static_cast<std::size_t>(row) * words;
                const std::size_t meta = static_cast<std::size_t>(row) * G + g;
                acc[r] += dot_u4_bitplane<USE_LOD1>(
                    lod0_words + woff, USE_LOD1 ? (lod1_words + woff) : nullptr,
                    v, scales[meta], zero_points[meta], x_reg, xsum_4);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = row_base + r;
        if (row < M) {
#pragma unroll
            for (int offset = LANES_PER_ROW >> 1; offset > 0; offset >>= 1) {
                acc[r] += __shfl_down_sync(0xffffffff, acc[r], offset, LANES_PER_ROW);
            }
            if (lane == 0) y[row] = acc[r];
        }
    }
}

template <bool USE_LOD1, int ROWS_PER_WARP, int LANES_PER_ROW>
__global__ void gemv_v3_fused_gate_up_swiglu(
    const std::uint32_t* __restrict__ gate_lod0,
    const std::uint32_t* __restrict__ gate_lod1,
    const float* __restrict__ gate_scales,
    const float* __restrict__ gate_zps,
    const std::uint32_t* __restrict__ up_lod0,
    const std::uint32_t* __restrict__ up_lod1,
    const float* __restrict__ up_scales,
    const float* __restrict__ up_zps,
    const float* __restrict__ x_global,
    float* __restrict__ y,
    int M, int K, int G, int group_size) {
    extern __shared__ float sx_t[];
    const int words = K >> 4;
    const int vecs = words >> 2;
    load_x_to_sx_t(x_global, sx_t, K, vecs);

    const int subwarps_per_block = blockDim.x / LANES_PER_ROW;
    const int subwarp_in_block = threadIdx.x / LANES_PER_ROW;
    const int lane = threadIdx.x & (LANES_PER_ROW - 1);
    const int row_base = (blockIdx.x * subwarps_per_block + subwarp_in_block) * ROWS_PER_WARP;
    if (row_base >= M) return;

    const int vecs_per_group = group_size >> 6;
    float acc_g[ROWS_PER_WARP], acc_u[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (int v = lane; v < vecs; v += LANES_PER_ROW) {
        const int g = v / vecs_per_group;
        float x_reg[4][16];
        const float xsum_4 = preload_x_tile(sx_t, vecs, v, x_reg);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row_base + r;
            if (row < M) {
                const std::size_t woff = static_cast<std::size_t>(row) * words;
                const std::size_t meta = static_cast<std::size_t>(row) * G + g;
                acc_g[r] += dot_u4_bitplane<USE_LOD1>(
                    gate_lod0 + woff, USE_LOD1 ? (gate_lod1 + woff) : nullptr,
                    v, gate_scales[meta], gate_zps[meta], x_reg, xsum_4);
                acc_u[r] += dot_u4_bitplane<USE_LOD1>(
                    up_lod0 + woff, USE_LOD1 ? (up_lod1 + woff) : nullptr,
                    v, up_scales[meta], up_zps[meta], x_reg, xsum_4);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = row_base + r;
        if (row < M) {
#pragma unroll
            for (int offset = LANES_PER_ROW >> 1; offset > 0; offset >>= 1) {
                acc_g[r] += __shfl_down_sync(0xffffffff, acc_g[r], offset, LANES_PER_ROW);
                acc_u[r] += __shfl_down_sync(0xffffffff, acc_u[r], offset, LANES_PER_ROW);
            }
            if (lane == 0) {
                const float gval = acc_g[r];
                y[row] = (gval / (1.0f + expf(-gval))) * acc_u[r];
            }
        }
    }
}

template <bool USE_LOD1, int ROWS_PER_WARP, int LANES_PER_ROW>
__global__ void gemv_v3_batched_fused_gate_up_swiglu(
    const std::uint32_t* const* __restrict__ gate_lod0_ptrs,
    const std::uint32_t* const* __restrict__ gate_lod1_ptrs,
    const float* const* __restrict__ gate_scales_ptrs,
    const float* const* __restrict__ gate_zps_ptrs,
    const std::uint32_t* const* __restrict__ up_lod0_ptrs,
    const std::uint32_t* const* __restrict__ up_lod1_ptrs,
    const float* const* __restrict__ up_scales_ptrs,
    const float* const* __restrict__ up_zps_ptrs,
    const float* __restrict__ x_global,
    float* __restrict__ y_all,
    int M, int K, int G, int group_size) {
    extern __shared__ float sx_t[];
    const int words = K >> 4;
    const int vecs = words >> 2;
    load_x_to_sx_t(x_global, sx_t, K, vecs);

    const int e = blockIdx.y;
    const int subwarps_per_block = blockDim.x / LANES_PER_ROW;
    const int subwarp_in_block = threadIdx.x / LANES_PER_ROW;
    const int lane = threadIdx.x & (LANES_PER_ROW - 1);
    const int row_base = (blockIdx.x * subwarps_per_block + subwarp_in_block) * ROWS_PER_WARP;
    if (row_base >= M) return;

    const std::uint32_t* gate_lod0 = gate_lod0_ptrs[e];
    const std::uint32_t* gate_lod1 = USE_LOD1 ? gate_lod1_ptrs[e] : nullptr;
    const float* gate_scales = gate_scales_ptrs[e];
    const float* gate_zps = gate_zps_ptrs[e];
    const std::uint32_t* up_lod0 = up_lod0_ptrs[e];
    const std::uint32_t* up_lod1 = USE_LOD1 ? up_lod1_ptrs[e] : nullptr;
    const float* up_scales = up_scales_ptrs[e];
    const float* up_zps = up_zps_ptrs[e];
    float* y = y_all + static_cast<std::size_t>(e) * M;

    const int vecs_per_group = group_size >> 6;
    float acc_g[ROWS_PER_WARP], acc_u[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (int v = lane; v < vecs; v += LANES_PER_ROW) {
        const int g = v / vecs_per_group;
        float x_reg[4][16];
        const float xsum_4 = preload_x_tile(sx_t, vecs, v, x_reg);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row_base + r;
            if (row < M) {
                const std::size_t woff = static_cast<std::size_t>(row) * words;
                const std::size_t meta = static_cast<std::size_t>(row) * G + g;
                acc_g[r] += dot_u4_bitplane<USE_LOD1>(
                    gate_lod0 + woff, USE_LOD1 ? (gate_lod1 + woff) : nullptr,
                    v, gate_scales[meta], gate_zps[meta], x_reg, xsum_4);
                acc_u[r] += dot_u4_bitplane<USE_LOD1>(
                    up_lod0 + woff, USE_LOD1 ? (up_lod1 + woff) : nullptr,
                    v, up_scales[meta], up_zps[meta], x_reg, xsum_4);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = row_base + r;
        if (row < M) {
#pragma unroll
            for (int offset = LANES_PER_ROW >> 1; offset > 0; offset >>= 1) {
                acc_g[r] += __shfl_down_sync(0xffffffff, acc_g[r], offset, LANES_PER_ROW);
                acc_u[r] += __shfl_down_sync(0xffffffff, acc_u[r], offset, LANES_PER_ROW);
            }
            if (lane == 0) {
                const float gval = acc_g[r];
                y[row] = (gval / (1.0f + expf(-gval))) * acc_u[r];
            }
        }
    }
}

template <bool USE_LOD1, int ROWS_PER_WARP, int LANES_PER_ROW>
__global__ void gemv_v3_batched_down(
    const std::uint32_t* const* __restrict__ lod0_ptrs,
    const std::uint32_t* const* __restrict__ lod1_ptrs,
    const float* const* __restrict__ scales_ptrs,
    const float* const* __restrict__ zps_ptrs,
    const float* __restrict__ act_all,
    float* __restrict__ y_all,
    int M, int K, int G, int group_size) {
    extern __shared__ float sx_t[];
    const int words = K >> 4;
    const int vecs = words >> 2;
    const int e = blockIdx.y;
    load_x_to_sx_t(act_all + static_cast<std::size_t>(e) * K, sx_t, K, vecs);

    const int subwarps_per_block = blockDim.x / LANES_PER_ROW;
    const int subwarp_in_block = threadIdx.x / LANES_PER_ROW;
    const int lane = threadIdx.x & (LANES_PER_ROW - 1);
    const int row_base = (blockIdx.x * subwarps_per_block + subwarp_in_block) * ROWS_PER_WARP;
    if (row_base >= M) return;

    const std::uint32_t* lod0_words = lod0_ptrs[e];
    const std::uint32_t* lod1_words = USE_LOD1 ? lod1_ptrs[e] : nullptr;
    const float* scales = scales_ptrs[e];
    const float* zero_points = zps_ptrs[e];
    float* y = y_all + static_cast<std::size_t>(e) * M;

    const int vecs_per_group = group_size >> 6;
    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int v = lane; v < vecs; v += LANES_PER_ROW) {
        const int g = v / vecs_per_group;
        float x_reg[4][16];
        const float xsum_4 = preload_x_tile(sx_t, vecs, v, x_reg);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = row_base + r;
            if (row < M) {
                const std::size_t woff = static_cast<std::size_t>(row) * words;
                const std::size_t meta = static_cast<std::size_t>(row) * G + g;
                acc[r] += dot_u4_bitplane<USE_LOD1>(
                    lod0_words + woff, USE_LOD1 ? (lod1_words + woff) : nullptr,
                    v, scales[meta], zero_points[meta], x_reg, xsum_4);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = row_base + r;
        if (row < M) {
#pragma unroll
            for (int offset = LANES_PER_ROW >> 1; offset > 0; offset >>= 1) {
                acc[r] += __shfl_down_sync(0xffffffff, acc[r], offset, LANES_PER_ROW);
            }
            if (lane == 0) y[row] = acc[r];
        }
    }
}

template <bool USE_LOD1, int ROWS_PER_WARP, int LANES_PER_ROW>
int run_gemv_case(const char* label, int M, int K, int iters, bool use_graph) {
    const int group_size = 128;
    const int G = K / group_size;
    const std::size_t packed_bytes = static_cast<std::size_t>(M) * (K / 4);

    std::uint8_t *d_l0 = nullptr, *d_l1 = nullptr;
    float *d_s = nullptr, *d_z = nullptr, *d_x = nullptr, *d_y = nullptr, *d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l0, packed_bytes));
    CUDA_CHECK(cudaMalloc(&d_l1, packed_bytes));
    CUDA_CHECK(cudaMalloc(&d_s, static_cast<std::size_t>(M) * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z, static_cast<std::size_t>(M) * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, M * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_l0, 0x55, packed_bytes));
    CUDA_CHECK(cudaMemset(d_l1, 0xAA, packed_bytes));
    std::vector<float> h_s(static_cast<std::size_t>(M) * G);
    std::vector<float> h_z(static_cast<std::size_t>(M) * G);
    for (std::size_t i = 0; i < h_s.size(); ++i) {
        h_s[i] = 0.01f * static_cast<float>((i % 7) + 1);
        h_z[i] = -0.05f * static_cast<float>((i % 5) + 1);
    }
    CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = 0.001f * static_cast<float>((i % 19) - 9);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 256;
    const int ref_blocks = (M + 7) / 8;
    const int rows_per_block = (threads / LANES_PER_ROW) * ROWS_PER_WARP;
    const int v3_blocks = (M + rows_per_block - 1) / rows_per_block;
    // 64 padded slots of (vecs+1) floats = K + 64 floats.
    const std::size_t smem_bytes = (static_cast<std::size_t>(K) + 64) * sizeof(float);

    gemv_ref<<<ref_blocks, threads>>>(
        reinterpret_cast<const std::uint32_t*>(d_l0),
        reinterpret_cast<const std::uint32_t*>(d_l1),
        d_s, d_z, d_x, d_ref, M, K, G, group_size, USE_LOD1);
    gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW><<<v3_blocks, threads, smem_bytes>>>(
        reinterpret_cast<const std::uint32_t*>(d_l0),
        reinterpret_cast<const std::uint32_t*>(d_l1),
        d_s, d_z, d_x, d_y, M, K, G, group_size);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hr(M), hy(M);
    CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, M * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f;
    for (int i = 0; i < M; ++i) max_abs = std::max(max_abs, std::fabs(hr[i] - hy[i]));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (use_graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < iters; ++i) {
            gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
                <<<v3_blocks, threads, smem_bytes, stream>>>(
                    reinterpret_cast<const std::uint32_t*>(d_l0),
                    reinterpret_cast<const std::uint32_t*>(d_l1),
                    d_s, d_z, d_x, d_y, M, K, G, group_size);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    if (use_graph) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    } else {
        for (int i = 0; i < iters; ++i) {
            gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
                <<<v3_blocks, threads, smem_bytes, stream>>>(
                    reinterpret_cast<const std::uint32_t*>(d_l0),
                    reinterpret_cast<const std::uint32_t*>(d_l1),
                    d_s, d_z, d_x, d_y, M, K, G, group_size);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    const double avg_s = (ms / 1000.0) / iters;
    const double bytes =
        (USE_LOD1 ? 2.0 : 1.0) * static_cast<double>(packed_bytes)
        + static_cast<double>(K + 2 * M * G) * sizeof(float);
    std::printf("[%-26s] M=%5d K=%4d rpw=%d lpr=%2d %s | %6.3f ms | %6.2f GB/s | max_abs=%.6f\n",
                label, M, K, ROWS_PER_WARP, LANES_PER_ROW,
                use_graph ? "graph" : "eager",
                avg_s * 1000.0, (bytes / 1e9) / avg_s, max_abs);

    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    cudaEventDestroy(start); cudaEventDestroy(stop); cudaStreamDestroy(stream);
    cudaFree(d_l0); cudaFree(d_l1); cudaFree(d_s); cudaFree(d_z);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_ref);
    return 0;
}

template <bool USE_LOD1, int ROWS_PER_WARP, int LANES_PER_ROW>
int run_fused_moe_layer_bench(int n_active, int M_ffn, int K_hidden, int iters, bool use_graph) {
    const int group_size = 128;
    const int G_k = K_hidden / group_size;
    const int G_m = M_ffn / group_size;
    const std::size_t w_gu_bytes = static_cast<std::size_t>(M_ffn) * (K_hidden / 4);
    const std::size_t w_d_bytes = static_cast<std::size_t>(K_hidden) * (M_ffn / 4);

    struct ExpertBufs {
        std::uint8_t *g0, *g1, *u0, *u1, *d0, *d1;
        float *gs, *gz, *us, *uz, *ds, *dz;
        float *act, *out, *tmp_g, *tmp_u;
    };
    std::vector<ExpertBufs> exps(n_active);
    float* d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, K_hidden * sizeof(float)));
    std::vector<float> hx(K_hidden, 0.05f);
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), K_hidden * sizeof(float), cudaMemcpyHostToDevice));

    for (int e = 0; e < n_active; ++e) {
        auto& eb = exps[e];
        CUDA_CHECK(cudaMalloc(&eb.g0, w_gu_bytes)); CUDA_CHECK(cudaMalloc(&eb.g1, w_gu_bytes));
        CUDA_CHECK(cudaMalloc(&eb.u0, w_gu_bytes)); CUDA_CHECK(cudaMalloc(&eb.u1, w_gu_bytes));
        CUDA_CHECK(cudaMalloc(&eb.d0, w_d_bytes));  CUDA_CHECK(cudaMalloc(&eb.d1, w_d_bytes));
        CUDA_CHECK(cudaMemset(eb.g0, 0x55, w_gu_bytes)); CUDA_CHECK(cudaMemset(eb.g1, 0xAA, w_gu_bytes));
        CUDA_CHECK(cudaMemset(eb.u0, 0x33, w_gu_bytes)); CUDA_CHECK(cudaMemset(eb.u1, 0xCC, w_gu_bytes));
        CUDA_CHECK(cudaMemset(eb.d0, 0x55, w_d_bytes));  CUDA_CHECK(cudaMemset(eb.d1, 0xAA, w_d_bytes));
        CUDA_CHECK(cudaMalloc(&eb.gs, M_ffn * G_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.gz, M_ffn * G_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.us, M_ffn * G_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.uz, M_ffn * G_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.ds, K_hidden * G_m * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.dz, K_hidden * G_m * sizeof(float)));
        std::vector<float> ones_gu(M_ffn * G_k, 0.02f);
        std::vector<float> ones_d(K_hidden * G_m, 0.02f);
        CUDA_CHECK(cudaMemcpy(eb.gs, ones_gu.data(), ones_gu.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eb.gz, ones_gu.data(), ones_gu.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eb.us, ones_gu.data(), ones_gu.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eb.uz, ones_gu.data(), ones_gu.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eb.ds, ones_d.data(), ones_d.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(eb.dz, ones_d.data(), ones_d.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&eb.act, M_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.out, K_hidden * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.tmp_g, M_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&eb.tmp_u, M_ffn * sizeof(float)));
    }

    const int threads = 256;
    const int rpb_gu = (threads / LANES_PER_ROW) * ROWS_PER_WARP;
    const int blk_gu = (M_ffn + rpb_gu - 1) / rpb_gu;
    const int rpb_d = (threads / 8) * ROWS_PER_WARP;
    const int blk_d = (K_hidden + rpb_d - 1) / rpb_d;

    std::vector<const std::uint32_t*> h_g0(n_active), h_g1(n_active), h_u0(n_active), h_u1(n_active), h_d0(n_active), h_d1(n_active);
    std::vector<const float*> h_gs(n_active), h_gz(n_active), h_us(n_active), h_uz(n_active), h_ds(n_active), h_dz(n_active);
    for (int e = 0; e < n_active; ++e) {
        h_g0[e] = reinterpret_cast<const std::uint32_t*>(exps[e].g0);
        h_g1[e] = reinterpret_cast<const std::uint32_t*>(exps[e].g1);
        h_u0[e] = reinterpret_cast<const std::uint32_t*>(exps[e].u0);
        h_u1[e] = reinterpret_cast<const std::uint32_t*>(exps[e].u1);
        h_d0[e] = reinterpret_cast<const std::uint32_t*>(exps[e].d0);
        h_d1[e] = reinterpret_cast<const std::uint32_t*>(exps[e].d1);
        h_gs[e] = exps[e].gs; h_gz[e] = exps[e].gz;
        h_us[e] = exps[e].us; h_uz[e] = exps[e].uz;
        h_ds[e] = exps[e].ds; h_dz[e] = exps[e].dz;
    }
    const std::uint32_t **d_g0_ptrs = nullptr, **d_g1_ptrs = nullptr, **d_u0_ptrs = nullptr, **d_u1_ptrs = nullptr, **d_d0_ptrs = nullptr, **d_d1_ptrs = nullptr;
    const float **d_gs_ptrs = nullptr, **d_gz_ptrs = nullptr, **d_us_ptrs = nullptr, **d_uz_ptrs = nullptr, **d_ds_ptrs = nullptr, **d_dz_ptrs = nullptr;
    float *d_act_all = nullptr, *d_out_all = nullptr;
    CUDA_CHECK(cudaMalloc(&d_g0_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_g1_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_u0_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_u1_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_d0_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_d1_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_gs_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_gz_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_us_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_uz_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_ds_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_dz_ptrs, n_active * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_act_all, static_cast<std::size_t>(n_active) * M_ffn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_all, static_cast<std::size_t>(n_active) * K_hidden * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_g0_ptrs, h_g0.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g1_ptrs, h_g1.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u0_ptrs, h_u0.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u1_ptrs, h_u1.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d0_ptrs, h_d0.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d1_ptrs, h_d1.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs_ptrs, h_gs.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gz_ptrs, h_gz.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us_ptrs, h_us.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uz_ptrs, h_uz.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ds_ptrs, h_ds.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dz_ptrs, h_dz.data(), n_active * sizeof(void*), cudaMemcpyHostToDevice));

    // Verify batched fused+down vs unfused reference on expert 0
    {
        auto& eb = exps[0];
        gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
            <<<blk_gu, threads, K_hidden * sizeof(float)>>>(
                reinterpret_cast<const std::uint32_t*>(eb.g0),
                reinterpret_cast<const std::uint32_t*>(eb.g1),
                eb.gs, eb.gz, d_x, eb.tmp_g, M_ffn, K_hidden, G_k, group_size);
        gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
            <<<blk_gu, threads, K_hidden * sizeof(float)>>>(
                reinterpret_cast<const std::uint32_t*>(eb.u0),
                reinterpret_cast<const std::uint32_t*>(eb.u1),
                eb.us, eb.uz, d_x, eb.tmp_u, M_ffn, K_hidden, G_k, group_size);
        swiglu_ref<<<(M_ffn + 255) / 256, 256>>>(eb.tmp_g, eb.tmp_u, eb.act, M_ffn);
        gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, 8>
            <<<blk_d, threads, M_ffn * sizeof(float)>>>(
                reinterpret_cast<const std::uint32_t*>(eb.d0),
                reinterpret_cast<const std::uint32_t*>(eb.d1),
                eb.ds, eb.dz, eb.act, eb.out, K_hidden, M_ffn, G_m, group_size);
        dim3 grid_bgu(blk_gu, n_active);
        dim3 grid_bd(blk_d, n_active);
        gemv_v3_batched_fused_gate_up_swiglu<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
            <<<grid_bgu, threads, K_hidden * sizeof(float)>>>(
                d_g0_ptrs, d_g1_ptrs, d_gs_ptrs, d_gz_ptrs,
                d_u0_ptrs, d_u1_ptrs, d_us_ptrs, d_uz_ptrs,
                d_x, d_act_all, M_ffn, K_hidden, G_k, group_size);
        gemv_v3_batched_down<USE_LOD1, ROWS_PER_WARP, 8>
            <<<grid_bd, threads, M_ffn * sizeof(float)>>>(
                d_d0_ptrs, d_d1_ptrs, d_ds_ptrs, d_dz_ptrs,
                d_act_all, d_out_all, K_hidden, M_ffn, G_m, group_size);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> href(K_hidden), hbat(K_hidden);
        CUDA_CHECK(cudaMemcpy(href.data(), eb.out, K_hidden * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hbat.data(), d_out_all, K_hidden * sizeof(float), cudaMemcpyDeviceToHost));
        float max_abs = 0.0f;
        for (int i = 0; i < K_hidden; ++i) max_abs = std::max(max_abs, std::fabs(href[i] - hbat[i]));
        std::printf("[batched MoE verify %s] max_abs=%.6f\n", USE_LOD1 ? "4-bit" : "2-bit", max_abs);
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    auto run_bench = [&](int mode) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        dim3 grid_bgu(blk_gu, n_active);
        dim3 grid_bd(blk_d, n_active);
        auto emit_layer = [&]() {
            if (mode == 2) {
                gemv_v3_batched_fused_gate_up_swiglu<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
                    <<<grid_bgu, threads, K_hidden * sizeof(float), stream>>>(
                        d_g0_ptrs, d_g1_ptrs, d_gs_ptrs, d_gz_ptrs,
                        d_u0_ptrs, d_u1_ptrs, d_us_ptrs, d_uz_ptrs,
                        d_x, d_act_all, M_ffn, K_hidden, G_k, group_size);
                gemv_v3_batched_down<USE_LOD1, ROWS_PER_WARP, 8>
                    <<<grid_bd, threads, M_ffn * sizeof(float), stream>>>(
                        d_d0_ptrs, d_d1_ptrs, d_ds_ptrs, d_dz_ptrs,
                        d_act_all, d_out_all, K_hidden, M_ffn, G_m, group_size);
                return;
            }
            for (int e = 0; e < n_active; ++e) {
                auto& eb = exps[e];
                if (mode == 1) {
                    gemv_v3_fused_gate_up_swiglu<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
                        <<<blk_gu, threads, K_hidden * sizeof(float), stream>>>(
                            reinterpret_cast<const std::uint32_t*>(eb.g0),
                            reinterpret_cast<const std::uint32_t*>(eb.g1),
                            eb.gs, eb.gz,
                            reinterpret_cast<const std::uint32_t*>(eb.u0),
                            reinterpret_cast<const std::uint32_t*>(eb.u1),
                            eb.us, eb.uz, d_x, eb.act, M_ffn, K_hidden, G_k, group_size);
                } else {
                    gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
                        <<<blk_gu, threads, K_hidden * sizeof(float), stream>>>(
                            reinterpret_cast<const std::uint32_t*>(eb.g0),
                            reinterpret_cast<const std::uint32_t*>(eb.g1),
                            eb.gs, eb.gz, d_x, eb.tmp_g, M_ffn, K_hidden, G_k, group_size);
                    gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, LANES_PER_ROW>
                        <<<blk_gu, threads, K_hidden * sizeof(float), stream>>>(
                            reinterpret_cast<const std::uint32_t*>(eb.u0),
                            reinterpret_cast<const std::uint32_t*>(eb.u1),
                            eb.us, eb.uz, d_x, eb.tmp_u, M_ffn, K_hidden, G_k, group_size);
                    swiglu_ref<<<(M_ffn + 255) / 256, 256, 0, stream>>>(eb.tmp_g, eb.tmp_u, eb.act, M_ffn);
                }
                gemv_v3_u4_smem<USE_LOD1, ROWS_PER_WARP, 8>
                    <<<blk_d, threads, M_ffn * sizeof(float), stream>>>(
                        reinterpret_cast<const std::uint32_t*>(eb.d0),
                        reinterpret_cast<const std::uint32_t*>(eb.d1),
                        eb.ds, eb.dz, eb.act, eb.out, K_hidden, M_ffn, G_m, group_size);
            }
        };

        if (use_graph) {
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            for (int i = 0; i < iters; ++i) emit_layer();
            cudaStreamEndCapture(stream, &graph);
            cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
            cudaGraphLaunch(graph_exec, stream);
            cudaStreamSynchronize(stream);
        } else {
            emit_layer();
            cudaStreamSynchronize(stream);
        }
        cudaEventRecord(start, stream);
        if (use_graph) {
            cudaGraphLaunch(graph_exec, stream);
        } else {
            for (int i = 0; i < iters; ++i) emit_layer();
        }
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        const double layer_ms = ms / iters;
        const double w_bytes = n_active * ((USE_LOD1 ? 2.0 : 1.0) * (2.0 * w_gu_bytes + w_d_bytes));
        const double meta_bytes = n_active * 2.0 * sizeof(float) * (2.0 * M_ffn * G_k + K_hidden * G_m);
        const char* mstr = mode == 2 ? "batched" : (mode == 1 ? "fused  " : "unfused");
        std::printf("[MoE 1L %s %s %s] %d exps | %.4f ms/L (40L=%.2f ms -> %.1f tok/s) | %.2f GB/s (total %.2f)\n",
                    USE_LOD1 ? "4b" : "2b", mstr,
                    use_graph ? "graph" : "eager",
                    n_active, layer_ms, layer_ms * 40.0, 1000.0 / (layer_ms * 40.0),
                    (w_bytes / 1e9) / (layer_ms / 1000.0),
                    ((w_bytes + meta_bytes) / 1e9) / (layer_ms / 1000.0));
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
    };

    run_bench(0);
    run_bench(1);
    run_bench(2);

    cudaFree(d_g0_ptrs); cudaFree(d_g1_ptrs); cudaFree(d_u0_ptrs); cudaFree(d_u1_ptrs);
    cudaFree(d_d0_ptrs); cudaFree(d_d1_ptrs); cudaFree(d_gs_ptrs); cudaFree(d_gz_ptrs);
    cudaFree(d_us_ptrs); cudaFree(d_uz_ptrs); cudaFree(d_ds_ptrs); cudaFree(d_dz_ptrs);
    cudaFree(d_act_all); cudaFree(d_out_all);
    cudaEventDestroy(start); cudaEventDestroy(stop); cudaStreamDestroy(stream);
    cudaFree(d_x);
    for (auto& eb : exps) {
        cudaFree(eb.g0); cudaFree(eb.g1); cudaFree(eb.u0); cudaFree(eb.u1);
        cudaFree(eb.d0); cudaFree(eb.d1); cudaFree(eb.gs); cudaFree(eb.gz);
        cudaFree(eb.us); cudaFree(eb.uz); cudaFree(eb.ds); cudaFree(eb.dz);
        cudaFree(eb.act); cudaFree(eb.out); cudaFree(eb.tmp_g); cudaFree(eb.tmp_u);
    }
    return 0;
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s | SMs=%d | L2=%.2f MiB | smem/SM=%zu KiB | bus=%d-bit\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0),
                prop.sharedMemPerMultiprocessor / 1024, prop.memoryBusWidth);

    std::printf("\n--- Apples-to-apples M=4096 K=4096 (vs v2: 83.98 GB/s 2b, 116.32 GB/s 4b) ---\n");
    run_gemv_case<false, 2, 32>("v3-u4-2bit", 4096, 4096, 200, false);
    run_gemv_case<false, 4, 32>("v3-u4-2bit", 4096, 4096, 200, true);
    run_gemv_case<true,  2, 32>("v3-u4-4bit", 4096, 4096, 200, false);
    run_gemv_case<true,  2, 32>("v3-u4-4bit", 4096, 4096, 200, true);
    run_gemv_case<true,  4, 32>("v3-u4-4bit rpw4", 4096, 4096, 200, true);

    std::printf("\n--- Cache-busting DRAM-resident M=16384 K=4096 (>16 MiB, >> L2) ---\n");
    run_gemv_case<false, 2, 32>("v3-u4-2bit DRAM", 16384, 4096, 50, true);
    run_gemv_case<true,  2, 32>("v3-u4-4bit DRAM", 16384, 4096, 50, true);
    run_gemv_case<true,  4, 32>("v3-u4-4bit DRAM rpw4", 16384, 4096, 50, true);

    std::printf("\n--- Full MoE Layer Dispatch (9 active experts: 8 routed + 1 shared) ---\n");
    run_fused_moe_layer_bench<false, 2, 16>(9, 512, 2048, 40, false);
    run_fused_moe_layer_bench<false, 2, 16>(9, 512, 2048, 40, true);
    run_fused_moe_layer_bench<true,  2, 16>(9, 512, 2048, 40, true);
    return 0;
}
