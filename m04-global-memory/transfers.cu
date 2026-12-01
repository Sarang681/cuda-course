// Module 4 · Pageable vs pinned host-to-device bandwidth, and unified memory.
// See course/m04-global-memory.md.

#include <cstdio>
#include <cstdlib>
#include "cuda_check.cuh"
#include "timer.cuh"

__global__ void scale(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] *= 2.0f; }

int main() {
    const int n = 1 << 26; const size_t bytes = n * sizeof(float);
    float* d_x; CUDA_CHECK(cudaMalloc(&d_x, bytes));

    float* h_pageable = (float*)malloc(bytes);           // ordinary memory: the OS may page it out
    float* h_pinned;
    CUDA_CHECK(cudaMallocHost(&h_pinned, bytes));        // page-locked: the GPU can DMA straight from it

    float ms_pageable = time_ms([&] { cudaMemcpy(d_x, h_pageable, bytes, cudaMemcpyHostToDevice); }, 5);
    float ms_pinned   = time_ms([&] { cudaMemcpy(d_x, h_pinned,   bytes, cudaMemcpyHostToDevice); }, 5);
    printf("pageable: %.1f GB/s, pinned: %.1f GB/s\n", bytes / (ms_pageable * 1e-3) / 1e9, bytes / (ms_pinned * 1e-3) / 1e9);

    CUDA_CHECK(cudaFreeHost(h_pinned));
    free(h_pageable);

    float* x;
    CUDA_CHECK(cudaMallocManaged(&x, bytes));    // one pointer, valid on both host and device
    for (int i = 0; i < n; ++i) x[i] = 1.0f;     // the pages now live in host memory
    scale<<<(n + 255) / 256, 256>>>(x, n);       // first GPU touch: pages migrate on demand
    CUDA_CHECK(cudaDeviceSynchronize());         // required before the host reads x again
    printf("x[0] = %g\n", x[0]);
    CUDA_CHECK(cudaFree(x));
}
