# Module 2 · How a GPU actually works

**About 5 hours, mostly reading and arithmetic.** A GPU is a throughput machine. It hides slow memory by keeping thousands of threads in flight and switching between them for free. Almost every optimisation in this course follows from that one idea.

No code in this module: the exercises are calculations. Keep them in `NOTES.md`.

## Why it matters

Program a GPU like a fast CPU and you get CPU speed or worse. The mental model here lets you predict, before writing any code, whether a kernel will be limited by memory or by arithmetic, and how many threads it needs.

## Latency versus throughput

A CPU has a few large cores, each built to finish one thread's instructions as fast as possible. It spends its transistors on big caches, branch prediction and out-of-order execution. A GPU gives up single-thread speed. It spends those transistors on arithmetic units and on keeping huge numbers of threads resident at once. One GPU thread is slower than one CPU thread, but 40,000 of them are not.

## The hardware, top down

*Diagram in the doc: "A T4 is 40 SMs sharing one L2 cache and one pool of DRAM".* On the left, a grid of 40 SMs above a 4 MB L2 cache, above 16 GB of GDDR6 DRAM at about 320 GB/s. On the right, one SM expanded: four sub-partitions, each with a warp scheduler, 16 FP32 and 16 INT32 cores, 2 tensor cores and 64 KB of registers, plus 96 KB of L1 cache and shared memory shared by every block on that SM. Closer to the cores means smaller and faster: registers, then shared memory and L1, then L2, then DRAM.

- **SM (streaming multiprocessor):** the part of the GPU that runs your code. A T4 has 40. Each thread block you launch runs entirely on one SM, and blocks may run in any order.
- **Warp:** 32 threads that execute the same instruction together. This is called SIMT (single instruction, multiple threads). The hardware schedules warps, not individual threads.
- **Sub-partition:** each Turing SM has four. Each has its own warp scheduler, which can issue one instruction from one warp per clock cycle.
- **Registers:** a thread's local variables live here. A T4 SM has 256 KB of them, more than its L1 cache.
- **Shared memory and L1:** 96 KB of on-chip memory per SM. You manage the shared-memory part yourself (Module 5).
- **L2 and DRAM:** shared by all SMs. DRAM is what CUDA calls *global memory*: large, and far away.

As a rough guide, reading a register takes about one cycle, shared memory tens of cycles, L2 a couple of hundred, and DRAM several hundred. Exact numbers vary by chip; the orders of magnitude are what matter.

## Latency hiding: an async runtime in hardware

You have built an async executor. When a task hits `.await` on I/O it returns `Pending`, and the executor polls a different ready task instead of blocking. An SM does the same thing every clock cycle. When a warp loads from DRAM it stalls for hundreds of cycles, so the warp scheduler issues the next instruction from another warp that is ready.

Two differences make this far cheaper than your executor:

1. Every resident warp keeps its registers on chip permanently, so switching saves nothing and costs zero cycles.
2. The choice is made in hardware, every cycle, with no software in the loop.

This answers the question from Module 0. A T4 SM holds up to 1,024 threads (32 warps) but has only 64 FP32 cores. The extra warps are not there to compute at the same time. They are there so that some warp is always ready while the others wait on memory.

## SIMT and divergence

A warp shares one instruction stream. If threads in the same warp take different sides of an `if`, the warp runs both sides one after the other, with the inactive threads masked off. Divergence *between* warps costs nothing. Divergence *within* a warp serialises the work.

```cpp
if (threadIdx.x % 2 == 0) a(); else b();         // every warp runs a() then b(): half its lanes idle each time
if ((threadIdx.x / 32) % 2 == 0) a(); else b();  // whole warps take one side: no divergence
```

Think of `std::simd` with masks, except that you write scalar code for one lane and the hardware manages the masks for you.

## The roofline: is a kernel limited by memory or by compute?

*Arithmetic intensity* (I) is the number of floating-point operations a kernel does per byte it moves to or from DRAM. The best speed a kernel can reach is:

    P_attainable = min(P_peak, I × B_peak)

On a T4, 8.1 TFLOPS ÷ 320 GB/s gives about 25 FLOPs per byte. This is the *ridge point*. A kernel with lower intensity than that is limited by memory, however clever its arithmetic.

**Worked example: vector add.** Each element costs one addition and 12 bytes of traffic (two 4-byte loads and one 4-byte store). So I = 1/12, about 0.08 FLOPs per byte, roughly 300 times below the ridge point. The best possible rate is 320 GB/s ÷ 12 bytes, about 27 billion elements per second. That is about 0.3% of the T4's peak FLOPs, and nothing you do to the arithmetic can change it. Only moving fewer bytes helps.

Most element-wise ML operations, such as ReLU, residual adds and LayerNorm, sit in this memory-bound region. That is why *kernel fusion* (doing several operations per trip to memory) matters so much in ML engineering.

## Little's Law: how much parallelism you need

You will know this from distributed systems: items in flight = throughput × latency. For memory, bytes in flight = bandwidth × latency.

Assume DRAM latency on a T4 is about 500 ns (a rough figure). To sustain 320 GB/s, about 160 KB must be in flight at every moment. Spread over 40 SMs, that is 4 KB per SM, or about 1,000 floats. An SM holds at most 1,024 threads. So nearly every thread slot must be filled *and* waiting on a load, or each thread must keep several independent loads in flight. This is the quantitative reason GPUs need so many threads.

## Exercises

- ★ Compute the ridge point of your GPU from your Module 0 numbers.
- ★ Do the same analysis for SAXPY (`y = a * x + y`) on 16M floats: arithmetic intensity, and the best-case run time. (Answer: 2 FLOPs per 12 bytes; about 0.6 ms on a T4.) Write the time in `NOTES.md`, because you will measure it in Module 4.
- ★★ A 1024×1024 matrix multiply needs 2 × 1024³ FLOPs. If each matrix moved to or from DRAM exactly once, what would its arithmetic intensity be? Now suppose each output element instead reads its whole row and column from DRAM. What is the intensity then? The gap between these two numbers is what tiling closes in Module 5.
- ★★ Redo the Little's Law calculation for your GPU. How many bytes must each thread have in flight at full occupancy?
- ★★ Write a branch condition that sends half of each 256-thread block down one path, with no divergence at all.
- ★★★ Read the SM section of NVIDIA's Turing architecture whitepaper, then find what changed in the SM in the newest architecture whose documentation you can find.

## Check yourself

1. Why is a single GPU thread slower than a CPU thread, and why does that not matter?
2. What does a warp scheduler do when every warp in its sub-partition is waiting on memory?
3. Why is switching between warps free, when switching between OS threads costs microseconds?
4. Vector add can reach only 0.3% of a T4's peak FLOPs. Does that make it a bad kernel?
5. What do you think limits how many warps an SM can keep resident? (Module 8 calls this *occupancy*.)

## Read or watch

- PMPP, 5th ed., chapter 4 (compute architecture and scheduling) and chapter 5 (memory architecture and data locality).
- How CUDA Programming Works (https://www.youtube.com/watch?v=QQceTDjA4f4), a GTC talk by Stephen Jones, a CUDA architect at NVIDIA. It is the best hour-long explanation of why the hardware looks like this.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 2, "Streaming Multiprocessor, Threads, and Warps".
- Chapter 6, "Understanding GPU Architecture" and "Roofline Model: Compute-Bound or Memory-Bound Workloads".
- ★★ These sections describe Blackwell. Make a two-column table of Blackwell against your T4 for threads per SM, registers per SM, shared memory per SM and memory bandwidth. Which number is the same on both? What does that tell you about how many registers each thread can use at full occupancy on each chip?
