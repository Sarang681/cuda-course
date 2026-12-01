// Module 11 · Track B starter: three-pass row softmax, one block per row. See course/m11-capstone.md.
// SMOKE TEST: this main() only proves the kernels build and launch without errors.
// Replace it with a real harness (CPU reference, correctness check, timing) as the exercises ask.

#include <cmath>
#include "cuda_check.cuh"

// Butterfly reductions with __shfl_xor_sync: every lane ends up holding the result.
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// Block-wide reductions. Assume blockDim.x is a multiple of 32. Every thread gets the result.
__device__ float block_max(float v, float* scratch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, num_warps = blockDim.x / 32;
    v = warp_max(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = (lane < num_warps) ? scratch[lane] : -INFINITY;
    v = warp_max(v);                  // every warp redundantly reduces the per-warp results
    __syncthreads();                  // scratch is reused by the next call
    return v;
}
__device__ float block_sum(float v, float* scratch) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, num_warps = blockDim.x / 32;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = (lane < num_warps) ? scratch[lane] : 0.0f;
    v = warp_sum(v);
    __syncthreads();
    return v;
}

// Starter kernel: one block per row, three passes over the row.
__global__ void softmax_rows(const float* x, float* y, int rows, int cols) {
    __shared__ float scratch[32];
    int row = blockIdx.x;
    const float* xr = x + (size_t)row * cols;
    float* yr = y + (size_t)row * cols;

    float m = -INFINITY;                                          // pass 1: row max
    for (int j = threadIdx.x; j < cols; j += blockDim.x) m = fmaxf(m, xr[j]);
    m = block_max(m, scratch);                                    // subtracting it stops expf overflowing

    float s = 0.0f;                                               // pass 2: sum of exponentials
    for (int j = threadIdx.x; j < cols; j += blockDim.x) s += expf(xr[j] - m);
    s = block_sum(s, scratch);

    for (int j = threadIdx.x; j < cols; j += blockDim.x)          // pass 3: normalise and write
        yr[j] = expf(xr[j] - m) / s;
}

int main() {
    int rows = 4096, cols = 4096;
    float *x, *y;
    CUDA_CHECK(cudaMalloc(&x, (size_t)rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y, (size_t)rows * cols * sizeof(float)));
    CUDA_CHECK(cudaMemset(x, 0, (size_t)rows * cols * sizeof(float)));
    softmax_rows<<<rows, 256>>>(x, y, rows, cols);   // one block per row
    CUDA_CHECK_LAUNCH();
    printf("smoke test passed: softmax_rows launched without errors\n");
}
