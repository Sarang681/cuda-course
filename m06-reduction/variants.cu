// Module 6 · Cooperative-groups warp sum and the divergent interleaved-addressing reduction.
// See course/m06-reduction.md.
// SMOKE TEST: this main() only proves the kernels build and launch without errors.
// Replace it with a real harness (CPU reference, correctness check, timing) as the exercises ask.

#include <cstdio>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Warp sum with cooperative groups: compare with warp_sum() in reduce.cu.
__global__ void warp_sum_cg(const float* in, float* out) {
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    float v = in[threadIdx.x];
    float s = cg::reduce(warp, v, cg::plus<float>());   // every lane gets the warp's sum
    if (warp.thread_rank() == 0) out[threadIdx.x / 32] = s;
}

// Interleaved addressing: same additions as reduce_smem, but the active threads are
// scattered across every warp, so warps diverge. Time it against reduce_smem.
__global__ void reduce_interleaved(const float* in, float* partial, int n) {
    extern __shared__ float s[];
    int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = s[0];
}

int main() {
    int n = 1 << 20;
    float *in, *out, *partial;
    cudaMalloc(&in, n * sizeof(float));
    cudaMalloc(&out, 32 * sizeof(float));
    cudaMalloc(&partial, (n / 256) * sizeof(float));
    cudaMemset(in, 0, n * sizeof(float));
    warp_sum_cg<<<1, 1024>>>(in, out);
    reduce_interleaved<<<n / 256, 256, 256 * sizeof(float)>>>(in, partial, n);
    cudaError_t err = cudaDeviceSynchronize();
    printf("%s\n", err == cudaSuccess ? "smoke test passed" : cudaGetErrorString(err));
}
