# Module 5 · Shared memory and tiling

**About 8 hours.** Shared memory is a small, fast scratchpad on each SM that all the threads in a block can use. Its main job is *reuse*: load a tile from DRAM once, then let every thread in the block read it many times. Tiling is what turns matrix multiply from a memory-bound kernel into a compute-bound one.

Code: `m05-shared-memory/tiling.cu` (`sgemm_naive`, `sgemm_tiled`, `transpose_smem`; its `main()` is a smoke test for you to replace)

## Why it matters

Matrix multiply is the core operation of deep learning. Tiling is the central idea inside cuBLAS, CUTLASS and FlashAttention, and the capstone builds directly on this module.

## The model

- Declare it with `__shared__` inside a kernel. There is one copy per block, and it lasts as long as the block.
- It sits on the chip, so it has far lower latency and far higher bandwidth than DRAM.
- `__syncthreads()` is a barrier for every thread in the block. Every thread must reach it, so never put it inside a branch that only some threads take.
- It is small: 48 KB per block by default on a T4, and 64 KB per SM. The more each block uses, the fewer blocks fit on an SM at once (Module 8).
- For a size chosen at launch time, declare `extern __shared__ float s[];` and pass the byte count as the third launch parameter. Module 6 does this.

## Why naive matrix multiply is slow

Each thread computes one element of C by reading a whole row of A and a whole column of B. That is 2K loads for 2K FLOPs, about 0.25 FLOPs per byte, a hundred times below the T4's ridge point. Neighbouring threads read the same values again and again. The caches catch some of that reuse, but not reliably.

## Tiling

*Diagram in the doc: "Each block walks a strip of A and a strip of B, one tile at a time".* For one 16×16 output tile of C, the block walks along its row strip of A and its column strip of B. At step t it loads tile t of each strip into shared memory (`As`, `Bs`). Each value is read from DRAM once per block instead of once per thread.

Each 16×16 block computes one 16×16 tile of C. It walks along K in steps of 16. At each step, the block's 256 threads work together to load one 16×16 tile of A and one of B into shared memory, one element per thread. After a barrier, each thread does 16 multiply-adds reading only shared memory. Every value fetched from DRAM is now used 16 times, so DRAM traffic falls 16-fold.

**Predict:** at 1024×1024, how much faster will the tiled kernel be than the naive one? Write a number down before you read `sgemm_tiled`.

Launch both kernels with `dim3 block(TILE, TILE); dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);` and report matmul speed in GFLOP/s: 2 × M × N × K ÷ seconds ÷ 10⁹.

The two barriers in `sgemm_tiled` guard against two different races. The first stops a thread reading a tile element before its neighbour has written it. The second stops a fast thread overwriting the tile for step t + 1 while a slow thread is still reading step t. Note also that the bounds checks are done with `? :` on the loads, so every thread still reaches both barriers.

## Bank conflicts

Shared memory is split into 32 *banks*, each 4 bytes wide, and consecutive 4-byte words go to consecutive banks. If threads in one warp access *different* addresses in the *same* bank, those accesses are serialised. If they access the *same* address, it is broadcast for free.

A transpose shows the problem. When a warp reads down a column of a 32×32 tile, every address is 32 floats apart, so all 32 reads hit the same bank: a 32-way conflict. Padding each row to 33 floats (`tile[TDIM][TDIM + 1]` in `transpose_smem`) shifts each row by one bank, and the conflict disappears. The kernel also swaps the block's coordinates for the write, so both the read and the write are coalesced. It uses 32×32 = 1,024 threads per block, the maximum.

## Exercises

- ★ Time naive against tiled SGEMM at 1024 and 4096 square. Compute GFLOP/s, and the percentage of your peak FLOPs from Module 0. How close was your prediction?
- ★ Check both kernels against your Module 1 CPU matmul at 256×256, with a tolerance. Why would exact equality fail?
- ★ Compare three transposes against your copy bandwidth: naive (Module 4), shared memory with padding, and shared memory without padding (`[TDIM][TDIM]`).
- ★★ Turn `TILE` into a template parameter (`template <int TILE>`) and try 8, 16 and 32. Explain the winner.
- ★★ Delete the second `__syncthreads()`. Is the answer wrong every time? Run `compute-sanitizer --tool racecheck` on it.
- ★★ Test awkward sizes, such as 1023×517 times 517×333, to prove the edge handling is right.
- ★★★ *Thread coarsening:* make each thread compute 4 elements of C in the same column, keeping 4 accumulators in registers. This is the first step of Capstone Track A.

## Check yourself

1. Why does tiling cut DRAM traffic by a factor of `TILE`?
2. What goes wrong without the first barrier? Without the second?
3. Why must `__syncthreads()` never sit inside `if (row < M)`?
4. What is a bank conflict, and why does one column of padding fix the transpose?
5. If shared memory is so fast, why not use the biggest tiles that fit?

## Read or watch

- PMPP, 5th ed., chapter 5 (memory architecture and data locality), which builds the tiled matmul step by step.
- The GPU MODE lecture on compute and memory basics, which covers PMPP chapters 4 and 5.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 6, "Understanding GPU Memory Hierarchy".
- Chapter 7, "Tiling and Data Reuse Using Shared Memory" and "Avoid Shared-Memory Bank Conflicts".
- Skip Chapter 7's "Asynchronous Memory Prefetching and Tensor Memory Accelerator" for now, because TMA needs Hopper or newer. Part 2 covers it.
