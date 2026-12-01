// Module 11 · Track A: the inner step of 2D register tiling. See course/m11-capstone.md.
#pragma once

// Each thread owns a TM x TN block of C in registers.
// a_col must point to TM contiguous values, which is why you store the A tile transposed in shared memory.
template <int TM, int TN>
__device__ __forceinline__ void outer_product_step(const float* a_col, const float* b_row, float (&acc)[TM][TN]) {
    float a[TM], b[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) a[i] = a_col[i];          // TM values from the A tile
#pragma unroll
    for (int j = 0; j < TN; ++j) b[j] = b_row[j];          // TN values from the B tile
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] += a[i] * b[j];                      // TM*TN FMAs for only TM+TN loads
}
