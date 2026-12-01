// Module 8 · __launch_bounds__ and the occupancy API. See course/m08-profiling.md.

#include <cstdio>
#include "cuda_check.cuh"

// Promise the compiler this kernel never runs with more than 256 threads per block,
// and ask it to fit at least 4 blocks per SM (so it caps registers per thread).
__global__ void __launch_bounds__(256, 4) my_kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * 2.0f;
}

int main() {
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, my_kernel, 256, 0));
    int max_threads = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
    printf("%d blocks/SM -> occupancy %.0f%%\n", blocks_per_sm, 100.0 * blocks_per_sm * 256 / max_threads);
}
