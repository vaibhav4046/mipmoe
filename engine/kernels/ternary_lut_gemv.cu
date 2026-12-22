// Packed 1.58-bit ternary GEMV for sm_86 (dp4a). Same layout as ternary_lut_gemv.h.
// STATUS: built with nvcc 13.5.37 (-arch=sm_86) and run on the RTX 3050 6 GB; bit-exact vs the scalar
// int reference and timed 3x. Numbers: benchmarks/results/w2_ternary_vq_bench.json key "cuda_sm86"
// (driven by benchmarks/bench_ternary_lut.py).
//
// One warp per row. A 128-weight block is 32 bytes = 8 uint32 words; word k holds, for each bit
// plane s (bits 2s..2s+1 of every byte), the codes of weights 32*s + 4k .. 32*s + 4k + 3, which
// are contiguous in x, so one int32 x load pairs with one dp4a. Decode is per-byte code-1 via
// __vsub4 ({0,1,2} -> {-1,0,+1}); no float/BF16 unpack anywhere.
//
// Build: nvcc -O3 -arch=sm_86 -DTERNARY_CU_BENCH ternary_lut_gemv.cu -o ternary_cu.exe
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

__global__ void ternary_gemv_dp4a(const uint32_t * __restrict__ packed, const int32_t * __restrict__ x4,
                                  int32_t * __restrict__ y_int, int n, int k) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int words_per_row = k / 16;                       // k/4 bytes, 4 bytes per word
    const uint32_t * p = packed + (size_t) row * words_per_row;
    int acc = 0;
    // warp covers 32 words = 4 blocks per step; lane l -> block (l>>3), word (l&7)
    for (int w = lane; w < words_per_row; w += 32) {
        const uint32_t word = p[w];
        const int blk = w >> 3, kw = w & 7;
        const int xbase = blk * 32 + kw;                    // int32 index of plane 0 in x4
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t codes = (word >> (2 * s)) & 0x03030303u;
            const int wt = (int) __vsub4(codes, 0x01010101u);   // per-byte code-1 = {-1,0,+1}
            acc = __dp4a(wt, x4[xbase + 8 * s], acc);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y_int[row] = acc;
}

#ifdef TERNARY_CU_BENCH
static void check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
int main() {
    const int shapes[][2] = {{4096, 4096}, {8192, 8192}, {32768, 8192}};
    unsigned seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    bool all_exact = true;
    for (auto & sh : shapes) {
        const int n = sh[0], k = sh[1];
        std::vector<int8_t> w((size_t) n * k), x(k);
        for (auto & v : w) v = (int8_t) ((int) (rnd() % 3) - 1);
        for (auto & v : x) v = (int8_t) ((int) (rnd() % 255) - 127);
        std::vector<uint8_t> packed((size_t) n * k / 4, 0);
        for (int r = 0; r < n; ++r)
            for (int b = 0; b < k / 128; ++b)
                for (int j = 0; j < 32; ++j) {
                    int v = 0;
                    for (int s = 0; s < 4; ++s) v |= (w[(size_t) r * k + b * 128 + 32 * s + j] + 1) << (2 * s);
                    packed[(size_t) r * (k / 4) + b * 32 + j] = (uint8_t) v;
                }
        std::vector<int32_t> ref(n), got(n);
        for (int r = 0; r < n; ++r) { int a = 0; for (int i = 0; i < k; ++i) a += w[(size_t) r * k + i] * x[i]; ref[r] = a; }
        uint8_t * dp; int8_t * dx; int32_t * dy;
        check(cudaMalloc(&dp, packed.size()), "malloc p"); check(cudaMalloc(&dx, k), "malloc x"); check(cudaMalloc(&dy, n * 4), "malloc y");
        check(cudaMemcpy(dp, packed.data(), packed.size(), cudaMemcpyHostToDevice), "cp p");
        check(cudaMemcpy(dx, x.data(), k, cudaMemcpyHostToDevice), "cp x");
        const int tpb = 256, rows_per_block = tpb / 32;
        const int grid = (n + rows_per_block - 1) / rows_per_block;
        ternary_gemv_dp4a<<<grid, tpb>>>((const uint32_t *) dp, (const int32_t *) dx, dy, n, k);
        check(cudaDeviceSynchronize(), "kernel");
        check(cudaMemcpy(got.data(), dy, n * 4, cudaMemcpyDeviceToHost), "cp y");
        const bool exact = ref == got;
        all_exact &= exact;
        std::vector<float> ms;
        for (int i = 0; i < 21; ++i) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a);
            ternary_gemv_dp4a<<<grid, tpb>>>((const uint32_t *) dp, (const int32_t *) dx, dy, n, k);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float t; cudaEventElapsedTime(&t, a, b); ms.push_back(t);
            cudaEventDestroy(a); cudaEventDestroy(b);
        }
        std::sort(ms.begin(), ms.end());
        const double med = ms[ms.size() / 2];
        std::printf("{\"n\":%d,\"k\":%d,\"packed_mib\":%.2f,\"bit_exact\":%s,\"ms\":%.4f,\"gbs\":%.2f}\n",
                    n, k, packed.size() / 1048576.0, exact ? "true" : "false", med, packed.size() / (med * 1e6));
        cudaFree(dp); cudaFree(dx); cudaFree(dy);
    }
    return all_exact ? 0 : 3;
}
#endif
