# Module 6 · Reduction, atomics and warp primitives

**About 7 hours.** A reduction combines many values into one: a sum, a maximum, a norm. It is the first pattern where threads have to cooperate instead of working alone. Making it fast teaches you all three cooperation tools: shared-memory trees, atomics, and warp shuffles.

Code: `m06-reduction/reduce.cu` (the three versions), `m06-reduction/variants.cu` (cooperative groups, and the divergent interleaved-addressing version). Both `main()`s are smoke tests for you to replace.

## Why it matters

Softmax, LayerNorm, loss functions, gradient norms and attention all contain reductions. The capstone's softmax kernel is two reductions and a map.

## Three versions, slowest to fastest

**Predict:** on 100M floats, rank these three kernels by speed, and guess the ratio between the slowest and the fastest. Write it down before reading `reduce.cu`.

**Version 1 (`reduce_atomic`)** is correct but slow. Every thread does `atomicAdd` on one memory address, so the hardware serialises the adds.

**Version 2 (`reduce_smem`)** is a tree in shared memory. It halves the number of active threads at each step, so it takes log₂(256) = 8 steps. It produces one partial sum per block, so you need a second pass to combine them. It uses dynamic shared memory: `reduce_smem<<<blocks, 256, 256 * sizeof(float)>>>(...)`.

**Version 3 (`reduce_fast`)** combines three ideas:

1. Each thread first sums many elements in a register, using a grid-stride loop. Most of the work is now cheap and independent.
2. Threads in a warp can read each other's registers directly with `__shfl_down_sync`. Five shuffles (offsets 16, 8, 4, 2, 1) sum a whole warp, with no shared memory and no barrier. The mask `0xffffffff` says all 32 lanes take part.
3. Shared memory holds one value per warp, and one atomic per block combines the blocks. Atomics accumulate, so zero the output with `cudaMemset` first, and launch a hardware-sized grid such as `reduce_fast<<<4 * sms, 256>>>`.

Measure each version's bandwidth as 4n bytes ÷ time. Version 3 should get within 80% of the copy bandwidth you measured in Module 4.

## Divergence, revisited

The original textbook reduction used *interleaved addressing* (`reduce_interleaved` in `variants.cu`):

```cpp
for (int stride = 1; stride < blockDim.x; stride *= 2) {
    if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
    __syncthreads();
}
```

It does the same additions as version 2. But its active threads are scattered across every warp, so every warp stays busy doing very little. Version 2's `if (tid < stride)` packs the active threads into the first few warps, and the rest finish early.

## Atomics and determinism

Floating-point addition is not associative, so `(a + b) + c` can differ from `a + (b + c)` in the last bits. Atomics add in whatever order the hardware chooses, so version 3 can give slightly different answers on different runs. Test against a `double` CPU sum with a relative tolerance.

This is a real issue in ML: it is one reason training runs are not bit-reproducible by default, and why PyTorch has `torch.use_deterministic_algorithms`.

## The modern API: cooperative groups

Cooperative groups wrap the same hardware features in a typed API (`warp_sum_cg` in `variants.cu`):

```cpp
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
float s = cg::reduce(warp, v, cg::plus<float>());   // every lane gets the warp's sum
```

Learn the raw shuffles first so you know what this compiles to, then use whichever reads better.

## Exercises

- ★ Write a harness that times all three versions on 100M floats. Compare with your prediction.
- ★ Finish version 2 as a full reduction: launch a second time over the partial sums.
- ★ Check every version against a `double` CPU sum. How large is the error in `float`?
- ★★ Time the interleaved-addressing version against version 2 and explain the difference in terms of warps.
- ★★ Make the reduction generic: `template <typename Op>` with a functor that has `__device__ float operator()(float, float) const` and an identity value. Use it for sum and for max.
- ★★ Run version 3 ten times. Is the result bit-for-bit identical? Write a deterministic two-pass version with no atomics, and measure what determinism costs.
- ★★★ Use `cg::reduce` in place of `warp_sum` in version 3 and confirm it is just as fast.

## Check yourself

1. Why is version 1 slow, even though all its threads run in parallel?
2. Why can't one kernel finish the whole tree across blocks using `__syncthreads()`?
3. What does the mask `0xffffffff` in `__shfl_down_sync` mean?
4. Why might the GPU sum differ from the CPU sum, and from itself on a second run?
5. Why does version 3 make each thread add up many elements before cooperating?

## Read or watch

- Optimizing Parallel Reduction in CUDA by Mark Harris (https://developer.download.nvidia.com/compute/cuda/1.1-Beta/x86_website/projects/reduction/doc/reduction.pdf). It is from 2007, so ignore the absolute numbers, but the seven steps are still the best walkthrough there is.
- PMPP, 5th ed., chapter 10 (reduction).
- The GPU MODE lecture on reductions.
- CUDA Programming Guide (https://docs.nvidia.com/cuda/cuda-programming-guide/): warp shuffle functions and cooperative groups.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 7, "Warp Shuffle Intrinsics: Avoid Shared Memory and Explicit Synchronization".
- Chapter 8, "Improving Warp Execution Efficiency (Warp Divergence)". It adds *predication* as another way to avoid divergence.
- ★★★ Chapter 12, "Dynamic Scheduling with Atomic Work Queues". It uses this module's atomics to balance uneven work across blocks.
