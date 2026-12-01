#include <cstdio>

__global__ void hello() { printf("block %d, thread %d\n", blockIdx.x, threadIdx.x); }

int main() {
    hello<<<2, 4>>>();
    cudaDeviceSynchronize();   // wait for the kernel, which also flushes its printf output
}
