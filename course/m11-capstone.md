# Module 11 · Capstone

**12 to 15 hours. Pick one track.** Both end in the same deliverable: a repo with a ladder of kernels, each step backed by profiler evidence, and a write-up you could walk an interviewer through. Track A goes deepest on GPU fundamentals. Track B is closer to day-to-day ML-engineering work.

Code: `m11-capstone/outer_product.cuh` (Track A), `m11-capstone/softmax.cu` (Track B starter; its `main()` is a smoke test)

## Track A: the SGEMM ladder

Take matrix multiply from naive to at least **50% of cuBLAS FP32 at 4096³** on your GPU, one optimisation at a time. Follow the structure of Simon Boehm's worklog, but run it on your own hardware and explain it in your own words. On his A6000, the steps reached 1.3% (naive), 12.8% (shared-memory caching), 36.5% (1D block tiling), 78.4% (vectorised loads) and 93.7% (warp tiling) of cuBLAS. Expect different ratios on a T4.

1. **Naive,** from Module 5. Your baseline.
2. **Coalescing.** If `threadIdx.x` maps to rows in your naive kernel, swap it. Module 5's version is already coalesced, so measure the bad version too.
3. **Shared-memory tiling,** from Module 5.
4. **1D block tiling.** Each thread computes a column of TM outputs, so every value it loads from shared memory feeds several FMAs.
5. **2D block tiling.** Each thread computes a TM × TN patch of C in registers, for example 8×8 inside a 64×64 or 128×128 block tile.
6. **Vectorised loads.** Load with `float4`, and store the A tile transposed so its reads are contiguous.
7. **Optional:** warp tiling, double buffering and autotuning, as in the later parts of the worklog.

The heart of steps 4 and 5 is the outer product in registers in `outer_product.cuh`. With TM = TN = 8, each thread does 64 FMAs for every 16 values it reads from shared memory. That ratio is the whole point. `a_col` must point to TM contiguous values, which is why you store the A tile transposed in shared memory.

## Track B: fused softmax, shipped as a PyTorch op

Write a row-wise softmax that beats the obvious implementation, then call it from PyTorch. Softmax is limited by memory, so measure it in GB/s against your copy bandwidth. The algorithm you build here, *online softmax*, is the core trick inside FlashAttention.

1. **Starter kernel:** `softmax.cu` has one block per row and three passes (max, sum of exponentials, normalise), with block-wide max and sum built from `__shfl_xor_sync` butterflies.
2. **Verify and benchmark** against `torch.softmax` at shapes such as (4096, 4096), (32768, 1024) and (1024, 32768).
3. **Online softmax:** compute the max and the normaliser together in one pass, which cuts the number of passes to two. See the update rule below.
4. **Read each row once.** When a row fits in registers or shared memory, keep it there, so x is read from DRAM exactly once.
5. **Ship it** with `load_inline` from Module 10, and benchmark against `torch.softmax` and the Triton fused-softmax tutorial.
6. **Stretch:** LayerNorm forward with the same structure (Welford's algorithm for the mean and variance), or the softmax backward pass.

**The online update** (Milakov and Gimelshein, 2018: https://arxiv.org/abs/1805.02867). Keep a running maximum m and a running normaliser d. For each new element x_j:

    m_j = max(m_{j-1}, x_j)
    d_j = d_{j-1} · exp(m_{j-1} − m_j) + exp(x_j − m_j)

Two threads' partial results (m_a, d_a) and (m_b, d_b) merge the same way: take m = max(m_a, m_b), then d = d_a · exp(m_a − m) + d_b · exp(m_b − m). Working out why this is correct is part of the exercise.

## What to hand in (both tracks)

- [ ] Every kernel passes a correctness test against the reference (cuBLAS or `torch.softmax`) at several sizes, including awkward ones.
- [ ] One command builds everything and runs the benchmark.
- [ ] A results table: kernel, GFLOP/s or GB/s, percentage of the reference, and the one profiler metric that explains the step.
- [ ] One chart of performance by step.
- [ ] A short paragraph per step: what changed, what you predicted, what happened, and why.
- [ ] You can explain any step in two minutes without notes. This is the interview test.

## After the course

- **Tensor cores:** the WMMA API and `mma.sync`, then CUTLASS and CuTe.
- **FlashAttention:** read the paper, now that online softmax and tiling are second nature.
- **Multi-GPU:** NCCL, covered in the new multi-GPU chapter (19) of PMPP's 5th edition.
- **Practice:** LeetGPU challenges (https://leetgpu.com/challenges) and the GPU MODE kernel competitions.
- **Part 2:** `part2-beyond-the-course.md` maps the rest of Fregly's book into five follow-on tracks.

## Read or watch

- How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance (https://siboehm.com/articles/22/CUDA-MMM) and its code (https://github.com/siboehm/SGEMM_CUDA) (Track A).
- PMPP, 5th ed., chapter 23 (advanced optimisations for matrix multiplication, new in this edition) for Track A, and chapter 18 (deep learning) for Track B.
- Online normalizer calculation for softmax (https://arxiv.org/abs/1805.02867) (Track B).

**From *AI Systems Performance Engineering* (Fregly):**

- **Track A:** Chapter 9, "Multilevel Microtiling and Software Prefetching" and "Mixed Precision and Utilizing Tensor Cores". A T4's tensor cores handle FP16 and INT8, but not the TF32, BF16 or FP8 formats the section also covers. Then Chapter 10, "Cooperative Tiling and Double-Buffering with the CUDA Pipeline API". The asynchronous-copy hardware it relies on arrived with Ampere, so expect little speedup from it on a T4.
- **Track B:** Chapter 9, "Kernel Fusion"; Chapter 13, "PyTorch Optimized Attention Mechanisms"; Chapter 14, "Advanced Triton Kernel Implementations". Chapter 18, "Optimized Decode Kernels", shows where fused kernels like yours sit inside an LLM inference engine.
- **Both tracks:** before you write up, go through the Appendix's "GPU Programming and CUDA Tuning Optimizations" and "Arithmetic Optimizations and Reduced/Mixed Precision" checklists. Note which items your kernels use, and why you skipped the others.
