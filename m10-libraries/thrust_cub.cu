// Module 10 · Thrust algorithms and CUB DeviceReduce (two-call scratch pattern).
// Needs --extended-lambda (the Makefile passes it). See course/m10-libraries.md.

#include <cstdio>
#include <cub/cub.cuh>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include "cuda_check.cuh"

int main() {
    int n = 1 << 20;
    // Thrust: STL-style algorithms on GPU vectors. device_vector frees itself (RAII).
    thrust::device_vector<float> v(n, 1.0f);
    float total = thrust::reduce(v.begin(), v.end());                 // sum
    thrust::sort(v.begin(), v.end());
    thrust::transform(v.begin(), v.end(), v.begin(),
                      [] __device__ (float x) { return 2.0f * x; });  // needs nvcc --extended-lambda
    printf("%g\n", total);

    // CUB: the fast primitives Thrust is built on. Two-call pattern for scratch space.
    float* d_in = thrust::raw_pointer_cast(v.data());
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    void* d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_out, n);      // 1st call: only asks how much scratch
    CUDA_CHECK(cudaMalloc(&d_temp, temp_bytes));
    cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_out, n);      // 2nd call: does the reduction
    CUDA_CHECK(cudaDeviceSynchronize());
}
