---
name: review
description: Review a CUDA kernel or harness the learner wrote, for correctness, the course's house rules and performance, asking leading questions rather than rewriting it. Use when the learner asks for a review of their code.
argument-hint: "[file path]"
---

Review the learner's code in: $ARGUMENTS

Read the file, plus `common/cuda_check.cuh`, `common/timer.cuh` and the module it belongs to in `course/`, so the review matches what the learner has been taught so far.

Check, in this order:

1. **Correctness.** Index arithmetic and bounds guards; host vs device pointers; races on shared or global memory; `__syncthreads()` reachable by every thread in the block; integer overflow in sizes (`size_t` for byte counts); atomics where they are needed.
2. **House rules.** A CPU reference and a tolerance-based comparison; `CUDA_CHECK` on every runtime call and `CUDA_CHECK_LAUNCH()` after launches; timing with `time_ms` (warm-up, at least 20 runs); results reported in GB/s or GFLOP/s.
3. **Performance,** only once it's correct. Coalescing (does `threadIdx.x` drive the fastest-changing address?), redundant global loads that shared memory or registers could reuse, divergence within warps, bank conflicts, and launch configuration. Tie each point to the roofline: is this kernel memory- or compute-bound on a T4?

How to report:

- Lead with the most important problem. List at most five issues, most serious first.
- For each issue, ask a leading question or point to the line, and say which module covers the idea. Don't rewrite their code unless they ask you to.
- If a tool would show the problem, say which one and the exact command: `compute-sanitizer`, `--tool racecheck`, or `ncu` with a named section.
- End with one thing they did well.
