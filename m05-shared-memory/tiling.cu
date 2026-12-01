// Module 5 · Naive and tiled SGEMM, shared-memory transpose. See course/m05-shared-memory.md.
// SMOKE TEST: this main() only proves the kernels build and launch without errors.
// Replace it with a real harness (CPU reference, correctness check, timing) as the exercises ask.

#include "cuda_check.cuh"

// C[M x N] = A[M x K] * B[K x N], all row-major. One thread per output element.
__global__ void sgemm_naive(int M, int N, int K, const float* A, const float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

#define TILE 16

__global__ void sgemm_tiled(int M, int N, int K, const float* A, const float* B, float* C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        // Each thread loads one element of each tile. Out-of-range elements become 0.
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();                     // the whole tile is loaded before anyone reads it

        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();                     // everyone is done reading before the next load overwrites it
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

#define TDIM 32

__global__ void transpose_smem(const float* in, float* out, int rows, int cols) {
    __shared__ float tile[TDIM][TDIM + 1];   // +1 column of padding avoids bank conflicts
    int c = blockIdx.x * TDIM + threadIdx.x;
    int r = blockIdx.y * TDIM + threadIdx.y;
    if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = in[r * cols + c];   // coalesced read
    __syncthreads();

    // Swap the block's coordinates so the write is coalesced too.
    c = blockIdx.y * TDIM + threadIdx.x;
    r = blockIdx.x * TDIM + threadIdx.y;
    if (r < cols && c < rows) out[r * rows + c] = tile[threadIdx.x][threadIdx.y];
}

int main() {
    int M = 1024, N = 1024, K = 1024;
    float *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&C, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(A, 0, M * K * sizeof(float)));
    CUDA_CHECK(cudaMemset(B, 0, K * N * sizeof(float)));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    sgemm_naive<<<grid, block>>>(M, N, K, A, B, C);
    CUDA_CHECK_LAUNCH();
    sgemm_tiled<<<grid, block>>>(M, N, K, A, B, C);
    CUDA_CHECK_LAUNCH();

    dim3 tb(TDIM, TDIM), tg((N + TDIM - 1) / TDIM, (M + TDIM - 1) / TDIM);
    transpose_smem<<<tg, tb>>>(A, C, M, N);
    CUDA_CHECK_LAUNCH();

    printf("smoke test passed: all three kernels launched without errors\n");
    CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(B)); CUDA_CHECK(cudaFree(C));
}
