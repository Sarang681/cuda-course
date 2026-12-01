// Module 3 · Vector add: allocate, copy in, launch, check, copy out, verify, free.
// See course/m03-first-kernels.md.

#include <cmath>
#include <cstdio>
#include <vector>
#include "cuda_check.cuh"

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's global index
    if (i < n)                                       // the last block may overhang the array
        c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 24;                           // 16M elements
    const size_t bytes = n * sizeof(float);

    std::vector<float> h_a(n), h_b(n), h_c(n);
    for (int i = 0; i < n; ++i) { h_a[i] = sinf(i); h_b[i] = cosf(i); }

    float *d_a, *d_b, *d_c;                          // d_ = device pointer: never dereference on the host
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;  // ceiling division
    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) max_err = fmaxf(max_err, fabsf(h_c[i] - (h_a[i] + h_b[i])));
    printf("max error: %g\n", max_err);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}
