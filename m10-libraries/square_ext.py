# Module 10 · Call your own CUDA kernel from PyTorch with load_inline.
# Run on a GPU machine with PyTorch installed (Colab has it): python m10-libraries/square_ext.py
# The first run compiles the extension (about a minute); later runs use the cache.
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void square_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * x[i];
}

torch::Tensor square(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be on the GPU");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    x = x.contiguous();                       // kernels assume a dense, row-major layout
    auto y = torch::empty_like(x);
    int n = x.numel();
    int threads = 256, blocks = (n + threads - 1) / threads;
    // Launch on PyTorch's current stream so this is ordered correctly with PyTorch's own work.
    square_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
"""
cpp_src = "torch::Tensor square(torch::Tensor x);"

ext = load_inline(name="square_ext", cpp_sources=cpp_src, cuda_sources=cuda_src,
                  functions=["square"], verbose=True)

x = torch.randn(1 << 20, device="cuda")
torch.testing.assert_close(ext.square(x), x * x)
print("square_ext matches x * x")
