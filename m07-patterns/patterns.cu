// Module 7 · Privatised histogram, single-block Hillis-Steele scan, 1D convolution with constant memory.
// See course/m07-patterns.md.
// SMOKE TEST: this main() only proves the kernels build and launch without errors.
// Replace it with a real harness (CPU reference, correctness check, timing) as the exercises ask.

#include "cuda_check.cuh"

#define NUM_BINS 256

// Privatised histogram: each block counts into fast shared memory, then merges once.
__global__ void histogram(const unsigned char* data, int n, unsigned int* bins) {
    __shared__ unsigned int local[NUM_BINS];
    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&local[data[i]], 1u);                 // shared-memory atomic: cheap
    __syncthreads();

    for (int b = threadIdx.x; b < NUM_BINS; b += blockDim.x)
        atomicAdd(&bins[b], local[b]);                  // one global atomic per bin per block
}

// Inclusive scan of up to blockDim.x elements in a single block (Hillis-Steele).
__global__ void scan_block(const float* in, float* out, int n) {
    extern __shared__ float buf[];   // 2 * blockDim.x floats: read one half, write the other
    int tid = threadIdx.x, B = blockDim.x;
    float* src = buf;
    float* dst = buf + B;
    src[tid] = (tid < n) ? in[tid] : 0.0f;
    __syncthreads();
    for (int offset = 1; offset < B; offset <<= 1) {
        dst[tid] = (tid >= offset) ? src[tid] + src[tid - offset] : src[tid];
        __syncthreads();
        float* tmp = src; src = dst; dst = tmp;         // every thread swaps its own copy of the pointers
    }
    if (tid < n) out[tid] = src[tid];
}

#define RADIUS 3
__constant__ float c_weights[2 * RADIUS + 1];           // read-only, cached, broadcast to a whole warp

__global__ void conv1d(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int j = -RADIUS; j <= RADIUS; ++j) {
        int k = i + j;
        if (k >= 0 && k < n) acc += c_weights[j + RADIUS] * in[k];   // zero padding at the edges
    }
    out[i] = acc;
}

int main() {
    int n = 1 << 20;
    unsigned char* d;
    unsigned int* bins;
    float *x, *y;
    CUDA_CHECK(cudaMalloc(&d, n));
    CUDA_CHECK(cudaMalloc(&bins, NUM_BINS * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d, 7, n));
    CUDA_CHECK(cudaMemset(bins, 0, NUM_BINS * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(x, 0, n * sizeof(float)));

    histogram<<<160, 256>>>(d, n, bins);
    CUDA_CHECK_LAUNCH();

    scan_block<<<1, 1024, 2 * 1024 * sizeof(float)>>>(x, y, 1000);   // n <= 1024 for one block
    CUDA_CHECK_LAUNCH();

    float h_weights[2 * RADIUS + 1] = {1, 2, 3, 4, 3, 2, 1};
    CUDA_CHECK(cudaMemcpyToSymbol(c_weights, h_weights, sizeof(h_weights)));
    conv1d<<<(n + 255) / 256, 256>>>(x, y, n);
    CUDA_CHECK_LAUNCH();

    printf("smoke test passed: all three kernels launched without errors\n");
}
