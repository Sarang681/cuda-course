# Module 4 · Global memory and measuring speed

**About 6 hours.** Most kernels are limited by memory, and how fast memory streams depends mostly on the access pattern. When the 32 threads of a warp touch neighbouring addresses, their loads merge into a few wide transactions. This is called *coalescing*. This module teaches you to measure it, and to stop fooling yourself with bad timings.

Code: `common/timer.cuh`, `m04-global-memory/coalescing.cu`, `m04-global-memory/transfers.cu`

## Why it matters

The same kernel can run 8 times slower just because of which index each thread reads. Coalescing is the biggest single performance factor for beginners, and you cannot see it without measuring properly.

## Timing kernels properly

- A CPU timer around a launch measures almost nothing, because the launch returns immediately.
- Use CUDA events, which are timestamps recorded on the GPU itself.
- Run once to warm up first. The first launch pays one-off costs such as loading the module.
- Average over many runs.

`common/timer.cuh` does all of this. It is a template that takes a lambda (Module 1):

```cpp
float ms = time_ms([&] { my_kernel<<<grid, block>>>(args); });
```

For a memory-bound kernel, report **effective bandwidth**: bytes read plus bytes written, divided by time. Compare it with two ceilings. The theoretical peak comes from Module 0. The practical peak is how fast `cudaMemcpy` copies device-to-device on your GPU, which `coalescing.cu` measures.

## Coalescing

Global memory moves in 32-byte *sectors*. When a warp issues a load, the hardware works out which sectors the 32 addresses fall in and fetches each sector once.

- 32 threads reading 32 consecutive floats touch 128 bytes, which is 4 sectors. Every byte fetched is used.
- 32 threads reading floats that are 32 or more bytes apart touch 32 sectors. That is 8 times the traffic for the same useful data.

The rule: make `threadIdx.x` the fastest-changing part of the address. `x[blockIdx.x * blockDim.x + threadIdx.x]` is good. `x[threadIdx.x * stride]` is bad. In 2D, map `threadIdx.x` to the column of a row-major array.

**Predict:** before running `coalescing.cu`, sketch a graph of useful GB/s against stride (1, 2, 4, 8, 16, 32). Where does the curve stop falling, and why there?

```
make m04-global-memory/coalescing && ./m04-global-memory/coalescing
```

It runs three experiments: the strided-copy sweep, a device-to-device `cudaMemcpy`, and a naive transpose whose reads are coalesced but whose writes are strided.

The device-to-device copy number is your **copy bandwidth**. Write it in `NOTES.md`: it is the practical ceiling for every memory-bound kernel from now on.

A transpose cannot be coalesced on both sides with plain global-memory access. If reads go along rows, writes go down columns. Module 5 fixes this with shared memory.

## Moving data between CPU and GPU

The link between the CPU and the GPU is far slower than the GPU's own memory. A T4 sits on PCIe 3.0 ×16, at about 16 GB/s in theory, roughly 20 times slower than its 320 GB/s DRAM. So copy data to the GPU once, do as much work there as you can, and copy results back once.

**Pinned memory** (`cudaMallocHost`) is host memory the OS promises not to move, so the GPU can copy from it directly. It transfers faster, and Module 9 needs it for overlapping copies with compute. Pinning too much starves the OS of memory, so pin buffers you reuse, not everything.

**Unified memory** (`cudaMallocManaged`) gives you one pointer that is valid on both sides, and the driver moves pages on demand. It is convenient, but the page faults are a hidden cost. You must synchronise before the host reads the data again.

`transfers.cu` measures pageable against pinned bandwidth and runs a unified-memory kernel.

## Exercises

- ★ Run the stride sweep and plot useful GB/s against stride. Explain the shape using sectors.
- ★ Write down your copy bandwidth as a percentage of the theoretical peak. Module 6's target is set relative to it.
- ★ Time vector add and SAXPY from Module 3, and compute their effective bandwidth. How close are they to your copy bandwidth, and to your Module 2 predictions?
- ★ Write `transpose_write_coalesced`, which maps `threadIdx.x` to the *output* column instead. Compare it with the naive version. Which side is it cheaper to leave uncoalesced, reads or writes? Can you explain why?
- ★★ Measure pageable against pinned host-to-device bandwidth for 256 MB.
- ★★ Time a unified-memory vector add twice in a row. Explain why the first run is so much slower.
- ★★★ Measure `out[i] = in[i + offset]` for offsets from 0 to 32. Does misaligned access still cost anything on your GPU?

## Check yourself

1. Why is wrapping a kernel launch alone in `std::chrono` the wrong way to time it?
2. A warp reads `x[threadIdx.x * 2]` from a float array. How many 32-byte sectors does that touch, and what fraction of the fetched bytes is used?
3. In a 2D kernel over a row-major matrix, which index should `threadIdx.x` map to, and why?
4. Why does pinned memory transfer faster, and what does over-pinning cost?
5. When is unified memory a good choice, and when does it hide a performance problem?

## Read or watch

- CUDA C++ Best Practices Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), the memory optimisation chapter, especially coalesced access to global memory and data transfer between host and device.
- PMPP, 5th ed., chapter 6 (performance considerations), the sections on memory coalescing.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 7, "Coalesced Versus Uncoalesced Global Memory Access" and "Vectorized Memory Access".
- Chapter 6, "Unified Memory".
