# Module 10 · Libraries and higher-level tools

**About 6 hours.** In production you write a custom kernel only when a library can't do the job, and usually that means fusing several operations into one. This module tours the ecosystem so you know what exists, how to call it from C++ and Python, and how your own kernels measure up.

Code: `m10-libraries/thrust_cub.cu`, `m10-libraries/square_ext.py` (PyTorch extension), `m10-libraries/triton_add.py`

## Why it matters

Most CUDA work in ML engineering looks like this: PyTorch calls cuBLAS and cuDNN for the heavy operations, and engineers write fused kernels in CUDA C++ or Triton where profiling shows a chain of memory-bound operations. Knowing when *not* to write a kernel is part of the skill.

## The map

| Tool | What it is | Use it for |
| --- | --- | --- |
| Thrust | STL-style algorithms on GPU vectors | Sorting, reducing, scanning and transforming in a few lines |
| CUB | Warp-, block- and device-wide primitives | Fast building blocks inside your own kernels, or as standalone calls |
| cuBLAS | Dense linear algebra | Matrix multiply, and the speed benchmark for your SGEMM |
| cuDNN | Deep-learning primitives | Convolution, attention and normalisation, usually through PyTorch |
| CUTLASS (https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) | C++ templates for matmul-like kernels | Custom high-performance GEMMs and fusions; a steep learning curve |
| Triton (https://triton-lang.org/) | A Python language for block-level kernels | Most custom ML kernels today. `torch.compile` generates Triton code |
| cuTile Python (https://docs.nvidia.com/cuda/cutile-python/) | NVIDIA's tile-based Python language (CUDA 13.1+) | Ampere, Ada and Blackwell GPUs only, so not a T4 |
| PyTorch C++/CUDA extensions | Glue code | Calling your own CUDA kernel from Python |

Thrust, CUB and cuBLAS come with the CUDA Toolkit, so there is nothing extra to install.

## Thrust and CUB

`thrust_cub.cu` shows `thrust::device_vector` (which frees itself, RAII-style), `thrust::reduce`, `thrust::sort` and `thrust::transform` with a `__device__` lambda, which needs `--extended-lambda` (the Makefile passes it). It then calls CUB's `DeviceReduce::Sum` with the two-call pattern: the first call only asks how much scratch space it needs, the second does the reduction.

## cuBLAS and the column-major trap

cuBLAS uses column-major layout, as Fortran does. A row-major matrix read as column-major is its transpose. So to get row-major C = A × B, ask cuBLAS for Cᵀ = Bᵀ × Aᵀ by swapping the operands. No data has to move.

```cpp
#include <cublas_v2.h>

cublasHandle_t handle;
cublasCreate(&handle);
const float alpha = 1.0f, beta = 0.0f;
// Row-major C[M x N] = A[M x K] * B[K x N], computed as column-major C^T = B^T * A^T.
cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            d_B, N,      // B^T viewed column-major: N x K, leading dimension N
            d_A, K,      // A^T viewed column-major: K x M, leading dimension K
            &beta,
            d_C, N);     // C^T viewed column-major: N x M, leading dimension N
cublasDestroy(handle);
```

This snippet was not compile-checked (no cuBLAS headers in the build environment). Put it in a program of your own and link with `make <path> LDLIBS=-lcublas`. Compare like with like: on Ampere and newer GPUs, PyTorch may run float32 matmuls on TF32 tensor cores (`torch.backends.cuda.matmul.allow_tf32`). A T4 has no TF32, so its FP32 comparison is fair by default.

## Calling your kernel from PyTorch

This is the skill ML-engineering job adverts usually mean by "CUDA". `square_ext.py` uses `torch.utils.cpp_extension.load_inline` to compile a CUDA kernel into a PyTorch op the first time it runs (which takes a minute or so) and caches it after that. Points to notice in its C++:

- `TORCH_CHECK` validates the device and dtype, and `x.contiguous()` guarantees the dense row-major layout the kernel assumes.
- It launches on `at::cuda::getCurrentCUDAStream()`, so it is ordered correctly with PyTorch's own work.

Run it on a GPU machine with PyTorch (Colab has it): `python m10-libraries/square_ext.py`.

## Triton in one example

In Triton you write code for a whole *block* at once, working on vectors of indices. The compiler handles threads, coalescing and shared memory for you. Compare `triton_add.py` with Module 3's `vec_add.cu`: `tl.program_id` plays the role of `blockIdx.x`, `tl.arange` gives a whole vector of indices, and `mask` replaces the `if (i < n)` guard.

Simple Triton kernels like this run on a T4. Some newer features, such as bf16, need an Ampere-generation GPU or newer.

## Exercises

- ★ Race `cub::DeviceReduce::Sum` against your Module 6 version 3.
- ★ Call cuBLAS SGEMM and compare it with your tiled SGEMM. Record your kernel's speed as a percentage of cuBLAS. That is the starting point for Capstone Track A.
- ★ Time `thrust::sort` on 100M float keys. How many keys per second is that?
- ★★ Write a fused bias-plus-GELU kernel as a PyTorch extension: `y = gelu(x + b)`, with `b` broadcast across rows. PyTorch's default GELU is 0.5 × x × (1 + erf(x / √2)), so use `erff()` for matching results. Benchmark it against `torch.nn.functional.gelu(x + b)`, and explain the speedup in terms of bytes moved.
- ★★ Work through Triton's official fused-softmax tutorial on your GPU.
- ★★★ If you can get onto an Ampere-or-newer GPU (the DoC cluster's `a30`, `a40` and `a100` queues all qualify), run the cuTile vector-add quickstart and compare its model with Triton's.

## Check yourself

1. When should you write a custom kernel instead of calling a library?
2. Why does cuBLAS need its operands swapped for row-major matrices?
3. Why does a fused bias-plus-GELU kernel beat two separate PyTorch operations, when each of those is already well optimised?
4. What does Triton's `mask` replace from CUDA C++?
5. Why must a PyTorch extension launch on PyTorch's current stream?

## Read or watch

- GPU MODE lecture 1: profiling and integrating CUDA kernels in PyTorch, in the lectures repo (https://github.com/gpu-mode/lectures). It walks through `load_inline` in detail.
- The Triton tutorials (https://triton-lang.org/): vector add, fused softmax and matrix multiplication.
- CUTLASS: Efficient GEMM in CUDA (https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html), on the hierarchical tiling that the capstone builds towards.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 13, "NVTX Markers and Profiling Tools", "Profiling PyTorch to Identify Bottlenecks" and "PyTorch Compiler (torch.compile)". Its subsection "Compiling Versus Writing Custom Kernels" answers this module's first check-yourself question from the compiler's side.
- Chapter 14, "Writing Custom Kernels with OpenAI Triton", including "Registering Custom Kernels with PyTorch" and "Autotuning Triton Kernels".
- Chapter 9, "Using CUTLASS for Optimal Arithmetic Intensity and Tensor Core Performance".
