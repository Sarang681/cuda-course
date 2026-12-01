// Module 6 · Three reductions: atomic, shared-memory tree, warp shuffle. See course/m06-reduction.md.
// SMOKE TEST: this main() only proves the kernels build and launch without errors.
// Replace it with a real harness (CPU reference, correctness check, timing) as the exercises ask.

#include "cuda_check.cuh"

// Version 1: every thread does an atomic add on the same address.
__global__ void reduce_atomic(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, in[i]);
}

// Version 2: tree reduction in shared memory; one partial sum per block.
__global__ void reduce_smem(const float* in, float* partial, int n) {
    extern __shared__ float s[];               // size set at launch: blockDim.x floats
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {   // blockDim.x must be a power of 2
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = s[0];
}

// Sum across the 32 lanes of a warp using register shuffles: no shared memory, no __syncthreads.
__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);   // add the value held by the lane `offset` above
    return v;                                           // lane 0 now holds the warp's total
}

// Version 3: grid-stride accumulation, warp shuffles, one atomic per block.
__global__ void reduce_fast(const float* in, float* out, int n) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        sum += in[i];                                   // each thread sums many elements first

    sum = warp_sum(sum);

    __shared__ float warp_totals[32];                   // one slot per warp (at most 1024 / 32)
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) warp_totals[warp] = sum;
    __syncthreads();

    if (warp == 0) {
        int num_warps = (blockDim.x + 31) / 32;
        sum = (lane < num_warps) ? warp_totals[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) atomicAdd(out, sum);             // one atomic per block, not per element
    }
}

int main() {
    int n = 100000000;
    float *in, *out, *partial;
    CUDA_CHECK(cudaMalloc(&in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
    int blocks = (n + 255) / 256;
    CUDA_CHECK(cudaMalloc(&partial, blocks * sizeof(float)));
    CUDA_CHECK(cudaMemset(in, 0, n * sizeof(float)));

    CUDA_CHECK(cudaMemset(out, 0, sizeof(float)));
    reduce_atomic<<<blocks, 256>>>(in, out, n);
    CUDA_CHECK_LAUNCH();

    reduce_smem<<<blocks, 256, 256 * sizeof(float)>>>(in, partial, n);
    CUDA_CHECK_LAUNCH();

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaMemset(out, 0, sizeof(float)));      // atomics accumulate, so zero the output first
    reduce_fast<<<4 * sms, 256>>>(in, out, n);
    CUDA_CHECK_LAUNCH();

    printf("smoke test passed: all three reductions launched without errors\n");
    CUDA_CHECK(cudaFree(in)); CUDA_CHECK(cudaFree(out)); CUDA_CHECK(cudaFree(partial));
}
