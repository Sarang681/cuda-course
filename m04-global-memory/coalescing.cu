// Module 4 · Strided-copy sweep, device-to-device copy bandwidth, naive transpose.
// Predict the GB/s-vs-stride curve before running. See course/m04-global-memory.md.

#include <cstdio>
#include "cuda_check.cuh"
#include "timer.cuh"

__global__ void strided_copy(const float* in, float* out, int n, int stride) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * stride;
    if (i < n) out[i] = in[i];
}

// Reads are coalesced, writes are strided by `rows`.
__global__ void transpose_naive(const float* in, float* out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}

int main() {
    const int n = 1 << 26;                           // 64M floats = 256 MB
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_in, 0, n * sizeof(float)));

    for (int stride : {1, 2, 4, 8, 16, 32}) {
        int active = n / stride;                     // threads that do useful work
        int threads = 256, blocks = (active + threads - 1) / threads;
        float ms = time_ms([&] { strided_copy<<<blocks, threads>>>(d_in, d_out, n, stride); });
        double useful_bytes = 2.0 * active * sizeof(float);   // one read + one write per active thread
        printf("stride %2d: %7.3f ms, %6.1f GB/s useful\n", stride, ms, useful_bytes / (ms * 1e-3) / 1e9);
    }
    CUDA_CHECK(cudaGetLastError());

    float ms_d2d = time_ms([&] { cudaMemcpy(d_out, d_in, n * sizeof(float), cudaMemcpyDeviceToDevice); });
    printf("device-to-device memcpy: %6.1f GB/s\n", 2.0 * n * sizeof(float) / (ms_d2d * 1e-3) / 1e9);

    int rows = 8192, cols = 8192;
    dim3 block(32, 8), grid((cols + 31) / 32, (rows + 7) / 8);
    float ms_t = time_ms([&] { transpose_naive<<<grid, block>>>(d_in, d_out, rows, cols); });
    printf("naive transpose: %6.1f GB/s\n", 2.0 * rows * cols * sizeof(float) / (ms_t * 1e-3) / 1e9);
}
