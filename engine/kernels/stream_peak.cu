// Raw VRAM STREAM peak: vectorized copy + read kernels on a cache-busting buffer.
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

__global__ void read_kernel(const uint4* __restrict__ src, unsigned* __restrict__ sink, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0, 0, 0, 0);
    for (; i < n; i += stride) {
        uint4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x == 0x7fffffff) sink[0] = acc.x + acc.y + acc.z + acc.w;
}

int main() {
    const size_t bytes = 1ull << 30;  // 1 GiB, far above L2
    const size_t n = bytes / sizeof(uint4);
    uint4 *a = nullptr, *b = nullptr;
    unsigned* sink = nullptr;
    cudaMalloc(&a, bytes);
    cudaMalloc(&b, bytes);
    cudaMalloc(&sink, sizeof(unsigned));
    cudaMemset(a, 1, bytes);
    int dev = 0; cudaDeviceProp prop{}; cudaGetDevice(&dev); cudaGetDeviceProperties(&prop, dev);
    int mem_clock = 0;
    cudaDeviceGetAttribute(&mem_clock, cudaDevAttrMemoryClockRate, dev);
    std::printf("GPU: %s | memory bus %d-bit | clock %.0f MHz\n", prop.name,
                prop.memoryBusWidth, mem_clock / 1000.0);
    const double theoretical = 2.0 * mem_clock * (prop.memoryBusWidth / 8) / 1e9;
    int blocks = prop.multiProcessorCount * 16;
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    for (int it = 0; it < 3; ++it) {
        copy_kernel<<<blocks, 256>>>(a, b, n);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int r = 0; r < 5; ++r) copy_kernel<<<blocks, 256>>>(a, b, n);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms = 0; cudaEventElapsedTime(&ms, s, e);
        double gb = 5.0 * bytes / (ms / 1000.0) / 1e9;   // read + write
        if (it == 2) std::printf("[copy ] %.2f GB/s (r+w) | %.1f%% of %.1f GB/s theoretical\n",
                                gb, 100 * gb / theoretical, theoretical);
    }
    for (int it = 0; it < 3; ++it) {
        read_kernel<<<blocks, 256>>>(a, sink, n);
        cudaDeviceSynchronize();
        cudaEventRecord(s);
        for (int r = 0; r < 5; ++r) read_kernel<<<blocks, 256>>>(a, sink, n);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float ms = 0; cudaEventElapsedTime(&ms, s, e);
        double gb = 5.0 * bytes / (ms / 1000.0) / 1e9;
        if (it == 2) std::printf("[read ] %.2f GB/s (r)   | %.1f%% of %.1f GB/s theoretical\n",
                                gb, 100 * gb / theoretical, theoretical);
    }
    cudaFree(a); cudaFree(b); cudaFree(sink);
    return 0;
}
