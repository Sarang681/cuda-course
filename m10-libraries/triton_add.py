# Module 10 · Vector add in Triton. Compare with m03-first-kernels/vec_add.cu.
# Run on a GPU machine with PyTorch and Triton installed: python m10-libraries/triton_add.py
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                 # which block am I? (like blockIdx.x)
    offs = pid * BLOCK + tl.arange(0, BLOCK)    # a whole vector of indices at once
    mask = offs < n                             # the bounds guard, as a mask
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


x = torch.randn(1 << 20, device="cuda")
y = torch.randn_like(x)
out = torch.empty_like(x)
grid = (triton.cdiv(x.numel(), 1024),)
add_kernel[grid](x, y, out, x.numel(), BLOCK=1024)
torch.testing.assert_close(out, x + y)
print("triton add matches torch")
