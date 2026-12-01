# CUDA Programming from First Principles

A 12-module, roughly 80-hour CUDA course for a systems programmer who knows Rust but not C++ or GPU hardware. It takes you from your first kernel to an SGEMM at half of cuBLAS's speed, or to a fused softmax shipped as a PyTorch op. It is set up to be worked through with Claude Code as a tutor.

## Start here

```
cd cuda-course
claude
```

Then, inside Claude Code:

| Command | What it does |
| --- | --- |
| `/module 0` | Start or resume a module as a guided session |
| `/quiz 3` | Work through a module's check-yourself questions |
| `/hint <exercise or file>` | Get the smallest hint that unblocks you, not the answer |
| `/review <file>` | Have a kernel you wrote reviewed against the house rules |
| `/log` | Add a prediction-vs-result entry to `NOTES.md` |

`CLAUDE.md` tells Claude Code how to tutor you: it asks you to predict before running anything, gives hints before solutions, and holds your kernels to the house rules.

## Layout

| Path | What's there |
| --- | --- |
| `course/00-overview.md` | Who it's for, study loop, house rules, syllabus, GPU options, resources |
| `course/README.md` | Module index and progress checklist |
| `course/m00-setup.md` … `m11-capstone.md` | The modules |
| `course/part2-beyond-the-course.md` | Five follow-on tracks built on Fregly's *AI Systems Performance Engineering* |
| `common/` | `cuda_check.cuh` (error checking) and `timer.cuh` (CUDA-event timing) |
| `m00-setup/` … `m11-capstone/` | Worked code for each module |
| `NOTES.md` | Your lab notebook: GPU numbers and predictions against results |

## Building

```
make m03-first-kernels/vec_add && ./m03-first-kernels/vec_add   # one program
make all                                                         # everything
make m03-first-kernels/vec_add ARCH=sm_86                        # a non-T4 GPU
```

The default target is `sm_75` (an NVIDIA T4). Every CUDA file has been compile-checked for `sm_75`, but none has been run on a GPU yet, so your first runs are the real test. Files whose `main()` is marked SMOKE TEST only prove the kernels launch; replacing those with real harnesses is part of the exercises.

## No NVIDIA GPU on this machine?

A Mac can't run CUDA. Edit here with Claude Code, then run on a free Colab T4:

1. Push this repo to GitHub (a private repo is fine).
2. In Colab, choose Runtime → Change runtime type → T4 GPU, then run:

```
!git clone https://github.com/<you>/cuda-course.git
%cd cuda-course
!make m00-setup/device_query && ./m00-setup/device_query
```

3. After each local change, `git push`, then `!git pull` and rebuild in Colab. Paste the output back into Claude Code to discuss it.

Module 1's C++ programs are CPU-only and build anywhere.

## Source

Exported on 1 December 2026 from the course doc: https://claude.ai/artifact/8PN8SjHHUJn29F59LTBGGW. The doc also has diagrams for Modules 2, 3 and 5.
