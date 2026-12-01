# Part 2 · Beyond the course

**Start this after Module 11.** The course stops at one GPU and one kernel at a time. About half of Fregly's *AI Systems Performance Engineering* covers what sits around those kernels: PyTorch, multiple GPUs, inference serving, and the machines and clusters underneath. Here that half is split into five follow-on tracks, each with a project you can do on hardware you can actually get.

## Pick a track

| Track | Fregly chapters | Hardware you need | Project |
| --- | --- | --- | --- |
| A. PyTorch performance | 13, 14 | A T4 for most of it. Two GPUs for the distributed sections | Profile a real training loop with the PyTorch profiler, and with Nsight Systems plus NVTX markers. Apply `torch.compile` and CUDA Graphs. Report *goodput*, the share of GPU time spent on useful work, before and after |
| B. LLM inference at scale | 15–19, plus Chapter 4's "NVIDIA's NIXL and Disaggregated Inference" | One GPU for the experiments. The multi-node material is reading only | Serve a small model with an open-source engine such as vLLM or SGLang. Measure time to first token and throughput across batching settings, and explain the results in terms of prefill and decode |
| C. Multi-GPU and distributed training | 4; 12's "Orchestrate Across Multiple GPUs and Cluster Nodes (NVSHMEM)"; 13's "Scaling with PyTorch Distributed" | Two or more GPUs. Kaggle's free "GPU T4 x2" accelerator is enough to start | Implement ring all-reduce yourself with NCCL's point-to-point send and receive, and compare it with NCCL's own all-reduce. Then compare DDP with FSDP on the two T4s |
| D. Kernels for modern GPUs | 7's "Asynchronous Memory Prefetching and Tensor Memory Accelerator"; 9 (tensor cores, CUTLASS, inline PTX); 10; 11's warp-specialisation and programmatic-dependent-launch sections; 12's device-initiated CUDA Graphs | A Hopper (H100) or Blackwell GPU, rented by the hour. The first step runs on a T4 | Add a tensor-core path to your capstone SGEMM with the WMMA API in FP16, which a T4 supports. Then port it to an H100 using TMA and thread block clusters |
| E. Systems around the GPU | 3 (OS, containers, Kubernetes, MPS and MIG); 5 (storage I/O and data pipelines) | Any Linux GPU VM. MIG needs an A100- or H100-class GPU | Containerise one of your kernels with the NVIDIA Container Toolkit and run it on Kubernetes with GPU scheduling. Measure how the number of data-loader workers changes GPU utilisation |

## Suggested order

For an ML-engineering path, start with **A**. Profiling PyTorch is the everyday version of this work, and all of it runs on the T4 you already use. Do **B** next: it is the performance side of model serving, and its project fits straight into your ML serving and monitoring platform. Then do **C**, where your distributed-systems background carries over most directly. Pick up **D** if you are aiming at kernel-engineering roles, and **E** if you lean towards MLOps and infrastructure.

## Also worth reading

- Chapters 1 and 2, for the big picture: what an AI systems performance engineer does, why goodput is the metric that matters, and the GB200/GB300 NVL72 rack-scale system the book is built around.
- Chapter 20, on AI-assisted kernel and system optimisation.
- The Appendix's checklist of 175+ items. Skim it once now, then use the matching sections as a review list at the end of each track.
