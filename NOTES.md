# Lab notebook

## My GPU

Fill this in from Module 0's device query. Later modules compare against these numbers.

| Number | Value |
| --- | --- |
| GPU and compute capability | Tesla T4, 7.5 (`sm_75`), Google Colab |
| Driver / toolkit version | Driver 580.82.07 (supports CUDA 13.0) / toolkit 13.0.88 |
| SMs | 40 |
| Max threads per SM | 1,024 (32 warps of 32); 40,960 resident on the GPU |
| Registers per SM | 65,536 (64 per thread with 1,024 threads) |
| Shared memory per SM / per block | 64 KB / 48 KB |
| L2 cache | 4,096 KB |
| Peak memory bandwidth (theoretical) | 320 GB/s |
| Peak FP32 (theoretical) | 8.14 TFLOPS |
| Ridge point (FLOP per byte) | 25.43 |
| Copy bandwidth (measured, Module 4) | |

## Predictions and results

One row per experiment. Write the prediction *before* you run it.

| Date | Module | Experiment | Prediction | Result | Why the gap |
| --- | --- | --- | --- | --- | --- |
| 2026-12-01 | 0 | `hello<<<2, 4>>>`: output | 8 lines; no prediction for order | 8 lines; in the pasted run block 1 printed before block 0 | No gap on line count |
| 2026-12-01 | 0 | `hello<<<2, 4>>>`: whole-process time | microseconds (loading instructions) | 388 ms (`time`: 18 ms user, 367 ms sys), one run | Process startup; likely CUDA initialisation (hypothesis, not separated out) |
| 2026-12-01 | 0 | `hello<<<2, 64>>>`: order of threads and warps | No guaranteed order within or between warps | 10 full runs: 9 × `1.0 → 1.1 → 0.0 → 0.1`, 1 × `1.1 → 1.0 → 0.0 → 0.1` (block.warp); ordered within every warp | No gap. Order within a warp was observed, not guaranteed |
| 2026-12-01 | 0 | `device_query`: resident threads, registers per thread, peak bandwidth | 40,960; 64; 320 GB/s | 40 × 1,024 = 40,960; 65,536 / 1,024 = 64; 320 GB/s | No gap |
| 2026-12-01 | 0 | `device_query`: peak FP32 and ridge point | 8.1 TFLOPS; 25.44 FLOP/byte | 8.14 TFLOPS; first ridge output 0.03, then 25.43 after the fix | Unit bug: TFLOPS divided by GB/s without the factor of 1,000 |
| 2026-12-01 | 0 | `hello` built with `ARCH=sm_90`, run on the T4 | Prints the lines; exit code 0; about the same time | Printed nothing; exit code 0; 434 ms (one run). With `CUDA_CHECK_LAUNCH`: `cudaErrorNoKernelImageForDevice`, exit code 1 | No code for `sm_75` in the binary (PTX is only forward-compatible), and the error was never checked |
