// Module 0 · Print the numbers of every CUDA device. See course/m00-setup.md.

#include "../common/cuda_check.cuh"
#include <cstdio>
#include <cuda_runtime.h>

int main() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  printf("CUDA devices: %d\n", count);
  for (int dev = 0; dev < count; ++dev) {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    // CUDA 13 removed memoryClockRate from cudaDeviceProp; query it as an
    // attribute instead.
    int mem_clock_khz = 0, bus_width_bits = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz,
                                      cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits,
                                      cudaDevAttrGlobalMemoryBusWidth, dev));
    int clock_rate_khz = 0;
    CUDA_CHECK(
        cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, dev));
    // GDDR/HBM move data twice per clock, hence the factor of 2.
    double peak_gbs = 2.0 * mem_clock_khz * 1e3 * (bus_width_bits / 8) / 1e9;
    double peak_fp32_tflops =
        2.0 * clock_rate_khz * p.multiProcessorCount * 64 /
        1e9; // TODO: 64 is the no. of cores/SM for T4. Write a function to
             // fetch the cores/SM, given the major and minor versions

    printf("Device %d: %s\n", dev, p.name);
    printf("  compute capability    %d.%d\n", p.major, p.minor);
    printf("  SMs                   %d\n", p.multiProcessorCount);
    printf("  warp size             %d\n", p.warpSize);
    printf("  max threads / block   %d\n", p.maxThreadsPerBlock);
    printf("  max threads / SM      %d\n", p.maxThreadsPerMultiProcessor);
    printf("  registers / SM        %d\n", p.regsPerMultiprocessor);
    printf("  shared mem / block    %zu KB\n", p.sharedMemPerBlock / 1024);
    printf("  shared mem / SM       %zu KB\n",
           p.sharedMemPerMultiprocessor / 1024);
    printf("  L2 cache              %d KB\n", p.l2CacheSize / 1024);
    printf("  global memory         %.1f GB\n", p.totalGlobalMem / 1e9);
    printf("  copy engines          %d\n", p.asyncEngineCount);
    printf("  peak bandwidth        %.0f GB/s (theoretical)\n", peak_gbs);
    printf("  peak FP32             %.02f TFLOPs\n", peak_fp32_tflops);
    printf("  ridge point           %.02f FLOP/Byte\n",
           (peak_fp32_tflops * 1e3) / peak_gbs);
  }
}
