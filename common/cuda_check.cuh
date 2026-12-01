#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wrap every CUDA runtime call: CUDA_CHECK(cudaMalloc(&p, bytes));
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                \
                    cudaGetErrorName(err_), __FILE__, __LINE__,            \
                    cudaGetErrorString(err_));                             \
            exit(EXIT_FAILURE);                                            \
        }                                                                  \
    } while (0)

// Call straight after a kernel launch.
#define CUDA_CHECK_LAUNCH()                                                \
    do {                                                                   \
        CUDA_CHECK(cudaGetLastError());      /* bad launch config */       \
        CUDA_CHECK(cudaDeviceSynchronize()); /* errors while it ran */     \
    } while (0)
