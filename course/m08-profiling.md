# Module 8 · Profiling and optimisation

**About 7 hours.** Stop guessing. Three tools answer three different questions. `compute-sanitizer` asks whether a kernel is correct. Nsight Systems asks where the time goes across the whole program. Nsight Compute asks why one kernel is slow. This module gives you a fixed workflow for using them.

Code: `m08-profiling/occupancy.cu`. Most of the work is profiling your Module 5 kernels.

## Why it matters

Intuition about GPU performance is wrong surprisingly often, even for experts. The profiler tells you which resource you are short of. Optimising anything else is wasted effort.

## Tool 1: `compute-sanitizer` (correctness)

This is CUDA's equivalent of Miri and AddressSanitizer. Run it before you profile anything.

```
compute-sanitizer ./app                     # memcheck: out-of-bounds and misaligned accesses
compute-sanitizer --tool racecheck ./app    # shared-memory races (e.g. a missing __syncthreads)
compute-sanitizer --tool initcheck ./app    # reads of uninitialised device memory
compute-sanitizer --tool synccheck ./app    # illegal barrier use, e.g. __syncthreads in divergent code
```

## Tool 2: Nsight Systems (where does the time go?)

```
nsys profile -o report --stats=true ./app
```

This prints a summary and writes a timeline you can open in the Nsight Systems GUI on your own machine. Look for:

- How much time goes on memory copies compared with kernels. Often the copies dominate.
- Gaps where the GPU sits idle while the CPU prepares the next launch.
- Many tiny kernels, each paying a few microseconds of launch overhead. Module 9's CUDA Graphs fix that.

## Tool 3: Nsight Compute (why is this kernel slow?)

The Makefile already builds with `-lineinfo`, so results map back to source lines. Profile one launch of one kernel:

```
make m05-shared-memory/tiling
ncu --set full --kernel-name sgemm_tiled --launch-skip 1 --launch-count 1 -o sgemm_tiled ./m05-shared-memory/tiling
```

Read the report in this order:

1. **GPU Speed Of Light.** It gives memory throughput and compute throughput as a percentage of peak. If one is high (say above 60%), you know which wall you are against. If both are low, the problem is *latency*: not enough work in flight to hide stalls.
2. **Roofline chart.** It plots your kernel's arithmetic intensity against the hardware roof from Module 2.
3. **Memory Workload Analysis.** Compare bytes requested with bytes actually moved: a big gap means poor coalescing. It also shows shared-memory bank conflicts.
4. **Occupancy.** It shows how many warps were resident compared with the maximum, and which resource limited it.
5. **Warp State Statistics.** It shows what warps spent their time waiting for. The common stall reasons are: *Long Scoreboard*, waiting on global memory; *Barrier*, waiting at `__syncthreads()`; *Short Scoreboard* or *MIO Throttle*, shared-memory pressure; and *Math Pipe Throttle*, compute-bound, which is a good problem to have.
6. **Source view.** It shows which lines the stalls come from.

If `ncu` fails with `ERR_NVGPUCTRPERM`, the platform is blocking access to the GPU's performance counters. Use a cloud VM where you have root, or ask the machine's admins to enable access.

## Occupancy, worked out by hand

Occupancy is resident warps divided by the maximum an SM can hold. On a T4 an SM holds 1,024 threads and 65,536 registers, so:

- 256-thread blocks using 64 registers per thread need 16,384 registers per block. 4 blocks fit, giving 1,024 threads: 100%.
- The same blocks at 128 registers per thread need 32,768 registers per block. Only 2 fit: 512 threads, 50%.
- Shared memory limits it too. With 64 KB per SM, blocks that each use 24 KB fit 2 per SM.

Real hardware allocates registers in chunks, so the profiler's numbers can differ slightly. To see what the compiler actually used, build with `make -B <path> NVCC_EXTRA="-Xptxas -v"` and read the register and shared-memory counts it prints for each kernel.

`occupancy.cu` shows `__launch_bounds__(256, 4)`, which promises at most 256 threads per block and asks the compiler to fit at least 4 blocks per SM (so it caps registers per thread), and `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, which reports how many blocks actually fit.

**Higher occupancy is not the goal.** It is one way to hide latency. The other is *instruction-level parallelism*: giving each thread several independent loads or FMAs in flight at once. The fastest matmul kernels run at low occupancy, with many registers per thread. Look up Vasily Volkov's talk "Better Performance at Lower Occupancy" for the classic argument.

## The optimisation workflow

1. **Make it correct.** Test against the CPU reference and run `compute-sanitizer` clean.
2. **Check the GPU is the bottleneck.** Use `nsys`. If copies dominate, fix the data movement first (Modules 4 and 9).
3. **Find the wall.** Check memory against compute in Speed Of Light, and arithmetic intensity on the roofline.
4. **If memory-bound:** coalesce, reuse data through shared memory or registers, use vectorised loads (`float4`), and fuse kernels to move fewer bytes.
5. **If latency-bound:** increase occupancy, or give each thread more independent work.
6. **If compute-bound:** remove divergence, use cheaper instructions, and consider tensor cores (Module 10).
7. **Change one thing at a time,** re-measure, and record the result in `NOTES.md`.

## Exercises

- ★ Run `racecheck` on your Module 5 kernel with the second `__syncthreads()` removed. Read the report.
- ★ Run `nsys` on Module 3's vector add, including the copies. What fraction of the total is the kernel itself?
- ★ **Key exercise:** profile the naive and tiled SGEMMs with `ncu`. For each, record memory and compute throughput (% of peak), achieved occupancy, and the top stall reason. Then fix the tiled kernel's biggest bottleneck and show the improvement.
- ★★ Build with `-Xptxas -v`, work out the tiled SGEMM's theoretical occupancy by hand, and compare it with what `ncu` reports.
- ★★ Apply `__launch_bounds__` to force fewer registers. Does the kernel get faster or slower? Look for "spills" in the `-Xptxas -v` output.
- ★★★ Rewrite Module 4's copy kernel to use `float4` loads and stores, with four floats per thread. Compare its bandwidth with the scalar version and with `cudaMemcpy`.

## Check yourself

1. Which tool would you reach for first when output is wrong only sometimes? When a whole training step is slow? When one kernel is slow?
2. Speed Of Light shows 15% memory and 10% compute. What is the likely problem, and what would you try?
3. Why can a kernel at 50% occupancy beat the same kernel at 100%?
4. What does a high *Long Scoreboard* stall percentage tell you?
5. How do registers per thread limit the number of blocks an SM can hold?

## Read or watch

- GPU MODE lecture 8: CUDA performance checklist (https://www.youtube.com/watch?v=SGhfUhlowB4).
- CUDA C++ Best Practices Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), the chapters on performance metrics and execution configuration.
- PMPP, 5th ed., chapter 6 (performance considerations).

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 8 in full. It is the book's closest match to any module: warp stall reasons, achieved occupancy, instruction-level parallelism and register pressure.
- Chapter 6, "Debugging Functional Correctness with NVIDIA Compute Sanitizer", "Maintaining High Occupancy and GPU Utilization" and "Tuning Occupancy with Launch Bounds".
- The Appendix's "GPU Programming and CUDA Tuning Optimizations" checklist. Use it as a review list for the key exercise.
