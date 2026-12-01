# Modules

There is one file per module, in order. Work through them from top to bottom. The core path is 0 → 1 → 2 → 3 → 4 → 5 → 6 → 8 → 11. You can skim Modules 7, 9 and 10 and come back to them.

Every CUDA C++ kernel in this repo has been compile-checked for `sm_75` (the T4), but none has been run yet: your first runs are the real test. The two helper headers in `common/` are used by every later module.

Start with `00-overview.md` for the study loop, house rules, GPU options and resources.

## Progress

Tick each module off when you can answer all of its check-yourself questions without looking.

- [x] [Module 0 · Setup](m00-setup.md): get a GPU, query its numbers
- [ ] [Module 1 · C++ for CUDA](m01-cpp.md): pointers, memory, RAII, templates
- [ ] [Module 2 · How a GPU works](m02-gpu-hardware.md): SMs, warps, latency hiding, roofline
- [ ] [Module 3 · First kernels](m03-first-kernels.md): kernels, indexing, error checking
- [ ] [Module 4 · Global memory](m04-global-memory.md): coalescing, timing, transfers
- [ ] [Module 5 · Shared memory](m05-shared-memory.md): tiling, barriers, bank conflicts
- [ ] [Module 6 · Reduction and warps](m06-reduction.md): trees, atomics, warp shuffles
- [ ] [Module 7 · Parallel patterns](m07-patterns.md): scan, histogram, stencil, compaction
- [ ] [Module 8 · Profiling](m08-profiling.md): sanitizer, Nsight, occupancy
- [ ] [Module 9 · Streams](m09-streams.md): overlap, events, CUDA Graphs
- [ ] [Module 10 · Libraries and tools](m10-libraries.md): Thrust, CUB, cuBLAS, PyTorch, Triton
- [ ] [Module 11 · Capstone](m11-capstone.md): SGEMM ladder or fused softmax

After Module 11, continue with [Part 2 · Beyond the course](part2-beyond-the-course.md). It turns the rest of Fregly's *AI Systems Performance Engineering* into five follow-on tracks.
