// Module 3 · Grid-stride SAXPY and 2D RGB-to-greyscale. See course/m03-first-kernels.md.
// SMOKE TEST: this main() only proves the kernels build and launch without errors.
// Replace it with a real harness (CPU reference, correctness check, timing) as the exercises ask.

#include "cuda_check.cuh"

// Grid-stride loop: correct for any n, whatever grid size you launch.
__global__ void saxpy(int n, float a, const float* x, float* y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = a * x[i] + y[i];
}

__global__ void rgb_to_grey(const unsigned char* rgb, unsigned char* grey, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height) {
        int idx = row * width + col;                 // pixel index, row-major
        unsigned char r = rgb[3 * idx], g = rgb[3 * idx + 1], b = rgb[3 * idx + 2];
        grey[idx] = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);
    }
}

int main() {
    int n = 1 << 24, width = 1920, height = 1080;
    float *d_x, *d_y;
    unsigned char *d_rgb, *d_grey;
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rgb, 3 * width * height));
    CUDA_CHECK(cudaMalloc(&d_grey, width * height));
    CUDA_CHECK(cudaMemset(d_x, 0, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_y, 0, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_rgb, 128, 3 * width * height));

    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    saxpy<<<32 * sms, 256>>>(n, 2.0f, d_x, d_y);     // grid sized to the hardware, not the data
    CUDA_CHECK_LAUNCH();

    dim3 block(16, 16);                              // 256 threads as a 16x16 square
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    rgb_to_grey<<<grid, block>>>(d_rgb, d_grey, width, height);
    CUDA_CHECK_LAUNCH();

    printf("smoke test passed: both kernels launched without errors\n");
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_rgb)); CUDA_CHECK(cudaFree(d_grey));
}
