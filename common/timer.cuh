#pragma once
#include <cuda_runtime.h>

// Average milliseconds per call of `launch`, after one warm-up call.
// Usage: float ms = time_ms([&] { my_kernel<<<grid, block>>>(args); });
template <typename F>
float time_ms(F launch, int reps = 20) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    launch();                              // warm-up: the first launch pays one-off costs
    cudaEventRecord(start);
    for (int r = 0; r < reps; ++r) launch();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);            // block the CPU until the GPU reaches `stop`
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / reps;
}
