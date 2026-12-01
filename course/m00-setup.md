# Module 0 · Setup and first contact

**About 2 hours.** By the end you can compile and run CUDA code, and you know your GPU's key numbers. You will use those numbers in every later module.

Code: `m00-setup/hello.cu`, `m00-setup/device_query.cu`

## Why it matters

GPU performance work is arithmetic against hardware limits. You cannot judge whether a kernel is fast until you know how many SMs your GPU has, how much memory bandwidth it has, and how many threads it can keep in flight.

## Do this

1. Get a GPU, using the table in `00-overview.md`. Colab's free T4 is the default.
2. Build and run `hello.cu`: `make m00-setup/hello && ./m00-setup/hello`
3. Build and run the device query: `make m00-setup/device_query && ./m00-setup/device_query`. Paste its output into `NOTES.md`.

## Worked code: query your GPU

Read `m00-setup/device_query.cu`. Two details matter:

- CUDA 13 removed `memoryClockRate` from `cudaDeviceProp`, so the program queries it with `cudaDeviceGetAttribute(..., cudaDevAttrMemoryClockRate, dev)` instead.
- Peak bandwidth = 2 × memory clock × bus width in bytes. GDDR and HBM move data twice per clock, hence the factor of 2.

Set `ARCH` to match your GPU: `sm_75` (the default) for a T4 or RTX 20-series, `sm_86` for RTX 30-series, `sm_89` for RTX 40-series, e.g. `make m00-setup/device_query ARCH=sm_86`. On a T4, expect compute capability 7.5, 40 SMs, a warp size of 32, 1,024 threads per SM, 65,536 registers per SM, and roughly 320 GB/s.

**Useful `nvcc` flags:** `-arch=sm_XX` picks the GPU generation to compile for. `-O3` optimises the host code (device code is optimised by default). `-lineinfo` maps profiler results back to source lines (Module 8). `-G` builds slow, debuggable device code.

## Exercises

- ★ Run `hello` with `<<<2, 4>>>` and then `<<<4, 2>>>`, a few times each. Does the print order stay the same? What does that tell you about the order in which blocks run?
- ★ Extend the device query to print the peak FP32 rate in TFLOPS: cores per SM × SMs × 2 (a fused multiply-add counts as two operations) × clock. Get the clock from `cudaDevAttrClockRate` (in kHz). FP32 cores per SM: 64 on Turing (7.5) and A100 (8.0), 128 on most later chips. A T4 should come out at about 8 TFLOPS.
- ★ Divide peak FLOPs by peak bandwidth. That ratio is how many floating-point operations a kernel must do per byte it loads before memory stops being the bottleneck. Write the number down: Module 2 is built around it.
- ★★ Rebuild `hello` with `ARCH=sm_90` and run it on your T4. What happens? Why did it fail silently instead of crashing? (Module 3's error checking exists because of this.)

## Check yourself

1. What is the difference between the CUDA version `nvidia-smi` shows and the one `nvcc --version` shows?
2. A T4 has 2,560 CUDA cores but can hold 40,960 resident threads (40 SMs × 1,024). Why would hardware be built to hold 16 times more threads than it has cores? Guess now; Module 2 answers it.

## Read or watch

- An Even Easier Introduction to CUDA, first half: https://developer.nvidia.com/blog/even-easier-introduction-cuda/
- PMPP, 5th ed., chapter 1.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 3, "NVIDIA Software Stack". It covers the driver, the toolkit and the compatibility rules behind check-yourself question 1.
- Chapter 1, if you want a picture of the job this course trains you for.
