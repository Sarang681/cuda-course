# CUDA Programming from First Principles

Exported from the course doc on 1 December 2026 (original: https://claude.ai/artifact/8PN8SjHHUJn29F59LTBGGW).
The doc has three diagrams (Modules 2, 3 and 5) that are described in words here.

## Who this is for and where it ends

This course takes you from no C++ and no GPU-architecture knowledge to writing, profiling and optimising your own CUDA kernels. It takes about 12 weeks at 5 to 7 hours a week.

**It assumes you have:**

- Solid programming in a systems language. Rust is the reference point throughout. C++ is introduced as "Rust with the borrow checker switched off".
- Comfort with a terminal, compilers, and Big-O reasoning.
- Matrix multiplication from school or undergrad. Module 5 re-derives anything else you need.

**It does not assume:** any C++, any knowledge of GPU hardware, or any parallel programming beyond ordinary threads.

**By the end you will be able to:**

1. Explain why a GPU is fast, and when it is not, in terms of SMs, warps, memory bandwidth and latency hiding.
2. Write correct kernels for the core parallel patterns: map, reduce, scan, histogram, stencil and tiled matrix multiply.
3. Profile a kernel with Nsight Systems and Nsight Compute, and use the roofline model to say whether it is limited by memory or by compute.
4. Take a naive matrix-multiply kernel step by step to at least half of cuBLAS's speed, and explain where each speedup came from.
5. Ship a custom fused kernel as a PyTorch extension. This is the CUDA skill ML-engineering job adverts most often mean.

## How the course works

Each module has its own file in `course/` with the same six parts: why it matters, the mental model, worked code, exercises, check-yourself questions, and what to read or watch. The worked code lives in the matching `mNN-*/` folder at the repo root.

**The study loop for every module:**

1. Read the mental model. When you hit a **Predict** prompt, stop and write down your answer before reading on.
2. Type out the worked code yourself rather than copying the file. Typing it is how C++ and CUDA syntax sticks. Compare with the provided file afterwards.
3. Before you run anything, write down what you expect to see: the output, and roughly how fast it will be. Then run it. The gap between your guess and the result is the lesson.
4. Do the exercises. ★ means must do, ★★ means should do, ★★★ is a stretch.
5. Answer the check-yourself questions in your own words. If you can't explain one simply, re-read that section before moving on.

**House rules for every kernel you write:**

- It has a CPU reference implementation, and a test that compares the GPU output to it (with a tolerance for floats).
- Every CUDA API call and kernel launch is error-checked, using `common/cuda_check.cuh`.
- Every timing uses CUDA events (`common/timer.cuh`), after a warm-up run, averaged over at least 20 runs.
- Keep `NOTES.md` up to date: log each prediction next to the actual result.

**Pacing.** At about 6 hours a week the course takes 12 weeks. Modules 5, 8 and 11 are the heaviest, so give each one and a half to two weeks. If term gets busy, skim Modules 7 and 9 and come back later. The core path is 0 → 1 → 2 → 3 → 4 → 5 → 6 → 8 → 11.

## Syllabus at a glance

Twelve modules, about 80 hours in total. `course/README.md` lists them with a progress checklist.

| # | Module | What you learn | Key exercise | Hours |
| --- | --- | --- | --- | --- |
| 0 | Setup and first contact | GPU access, `nvidia-smi`, `nvcc`, querying the device | Print your GPU's SM count, warp size and peak memory bandwidth | 2 |
| 1 | Just enough C++ (for a Rust programmer) | Pointers, raw memory, arrays, structs, references, templates, headers, undefined behaviour | A row-major `Matrix` type and CPU matmul, with tests | 8 |
| 2 | How a GPU actually works | Latency vs throughput, SMs, warps, SIMT, the memory hierarchy, latency hiding | Back-of-envelope: is vector add limited by memory or by compute on your GPU? | 5 |
| 3 | Your first kernels | `__global__`, threads, blocks and grids, indexing, launch config, error checking, grid-stride loops | Vector add, SAXPY, RGB-to-greyscale | 6 |
| 4 | Global memory and measuring speed | Coalescing, 2D indexing, CUDA-event timing, effective bandwidth, pinned and unified memory | Matrix transpose: naive vs coalesced, in GB/s against peak | 6 |
| 5 | Shared memory and tiling | `__shared__`, `__syncthreads()`, tiled matmul, bank conflicts | Tiled SGEMM, with the speedup over naive explained | 8 |
| 6 | Reduction, atomics and warp primitives | Tree reduction, divergence, warp shuffles, atomics, cooperative groups | Sum 100M floats within 80% of your measured copy bandwidth | 7 |
| 7 | More parallel patterns | Scan (prefix sum), histogram, stencil and convolution, stream compaction | Stream compaction built on your own scan | 7 |
| 8 | Profiling and optimisation | Nsight Systems, Nsight Compute, occupancy, register pressure, roofline, `compute-sanitizer` | Profile your Module 5 SGEMM and fix its top bottleneck | 7 |
| 9 | Streams and concurrency | Streams, async copies, overlapping copy and compute, events, CUDA Graphs | A chunked pipeline that overlaps transfers with compute | 5 |
| 10 | Libraries and higher-level tools | Thrust, CUB, cuBLAS, Triton, cuTile, PyTorch CUDA extensions | Your reduction vs CUB's; your SGEMM vs cuBLAS | 6 |
| 11 | Capstone | Pick one: the SGEMM optimisation ladder, or a fused softmax or LayerNorm shipped as a PyTorch op | A write-up with profiler evidence for every step | 12–15 |

## Getting a GPU and a working toolchain

Use a free NVIDIA T4 on Google Colab as your default machine. Rent a cloud GPU for a few hours when Module 8 needs full profiler access. A Mac cannot run CUDA, so a remote GPU is the normal setup for this course.

You need a Turing-generation GPU or newer (compute capability 7.5+): CUDA 13.0 removed support for Maxwell, Pascal and Volta. The latest toolkit is CUDA 13.5 (released 4 November 2026), but any 12.x or 13.x toolkit works for everything here.

| Option | GPU | Cost | Good for | Catch |
| --- | --- | --- | --- | --- |
| Google Colab, free tier | T4 (sm_75), 16 GB | Free | Modules 0–7 and 9–11 | A GPU is not guaranteed; sessions time out when idle; notebook workflow |
| Kaggle Notebooks | T4 (pick it as the accelerator) | Free, roughly 30 GPU-hours a week | Backup when Colab gives you no GPU | Same notebook workflow |
| Your own NVIDIA card (Linux, or Windows with WSL2) | Whatever you have | Free | The best edit-compile-run loop | Must be compute capability 7.5 or newer |
| Imperial DoC GPU cluster (Slurm) | `t4`, `a16`, `a30`, `a40`, `a100` queues | Free for DoC students | Profiling on real data-centre GPUs | For academic use only: ask CSG whether self-study counts before relying on it |
| DoC lab PCs `gpu01`–`gpu36` | Titan Xp, GTX 1080, Quadro P4000, RTX 2080 Ti | Free | In-person sessions | The Pascal cards only work with CUDA 12.x, so pick a 2080 Ti machine for CUDA 13 |
| Hourly cloud GPU (RunPod, Lambda, vast.ai and similar) | Your choice | Pay per hour | Module 8, where shared platforms may block profiler counters | Remember to shut it down |
| LeetGPU (browser) | Emulated or hosted | Free tier | Module 3 drills with zero setup | Not for real performance work |

The T4 is a good teaching GPU, and every worked number in this course assumes one. It has 2,560 CUDA cores across 40 SMs, 16 GB of GDDR6 and about 320 GB/s of memory bandwidth.

**Check your setup works:**

1. Run `nvidia-smi`. It should print the GPU's name, the driver version, and the highest CUDA version that driver supports.
2. Run `nvcc --version` to see which toolkit you are compiling with. It must not be newer than the CUDA version `nvidia-smi` reports.
3. Run `make m00-setup/device_query && ./m00-setup/device_query`.

**Colab workflow with this repo.** Push this repo to GitHub (private is fine), then in a Colab notebook with a T4 runtime:

```
!git clone https://github.com/<you>/cuda-course.git
%cd cuda-course
!make m00-setup/hello && ./m00-setup/hello
```

After editing locally, `git push`, then `!git pull` in Colab and rebuild. Keep the repo, not the notebook, as the source of truth.

## Core resources

Two books and one lecture series cover most of the course. PMPP teaches the fundamentals. Fregly's *AI Systems Performance Engineering* shows how the same ideas play out in PyTorch, distributed training and LLM inference. Each module file says which chapter, guide section or lecture goes with it.

| Resource | What it is | Use it for |
| --- | --- | --- |
| *Programming Massively Parallel Processors*, 5th ed. (Hwu, Kirk, El Hajj, 2026) — https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1 | The standard CUDA textbook ("PMPP"). The new edition adds chapters on advanced matmul optimisation and multi-GPU | The main textbook for Modules 2–7 and 11 |
| GPU MODE lectures — https://github.com/gpu-mode/lectures, https://www.youtube.com/@GPUMODE | A free community lecture series. The early lectures follow PMPP; later ones cover Triton, CUTLASS and FlashAttention | Watch alongside the modules. Lecture 1 is the basis for Module 10's PyTorch extension |
| CUDA Programming Guide — https://docs.nvidia.com/cuda/cuda-programming-guide/ | NVIDIA's official guide, restructured during CUDA 13. Part 2, "Programming GPUs in CUDA", is the beginner core | Reference for syntax and semantics, in every module |
| CUDA C++ Best Practices Guide — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ | NVIDIA's performance guide: memory, occupancy, transfers | Modules 4, 8 and 9 |
| An Even Easier Introduction to CUDA (Mark Harris, updated 2025) — https://developer.nvidia.com/blog/even-easier-introduction-cuda/ | A short blog post covering your first kernel through to grid-stride loops | A warm-up before Module 3 |
| Optimizing Parallel Reduction in CUDA (Mark Harris) — https://developer.download.nvidia.com/compute/cuda/1.1-Beta/x86_website/projects/reduction/doc/reduction.pdf | The classic slide deck that takes a reduction through seven optimisation steps | Module 6 |
| How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance (Simon Boehm) — https://siboehm.com/articles/22/CUDA-MMM, code: https://github.com/siboehm/SGEMM_CUDA | A worklog that takes SGEMM from 1.3% to 93.7% of cuBLAS in ten kernels | Capstone Track A |
| LeetGPU (https://leetgpu.com/challenges) and Tensara | LeetCode-style kernel challenges, run in the browser | Extra practice after Module 6, and interview prep |

**Second textbook: *AI Systems Performance Engineering*** (Chris Fregly, O'Reilly, 2026; code: https://github.com/cfregly/ai-performance-engineering). Use it as the applied companion to PMPP. Each module's *Read or watch* section lists the sections that match it, and the chapters beyond this course are mapped in `course/part2-beyond-the-course.md`. Three things to know before you open it:

- **It is not a first course.** Its Chapter 6 is a CUDA *refresher*. Read it after Module 3, not instead of Modules 0–3.
- **Its numbers are for Blackwell, not your T4.** It describes GB200/GB300 systems, where an SM holds 2,048 threads and up to 228 KB of shared memory. A T4 SM holds 1,024 threads and 64 KB. Whenever the book quotes a hardware number, redo it for your own GPU with Module 0's device query.
- **Some of its features need newer GPUs.** TMA, thread block clusters, distributed shared memory, programmatic dependent launch and TMEM all need Hopper or Blackwell. On a T4, read those sections for the ideas. Part 2 tells you when it is worth renting a newer GPU.
