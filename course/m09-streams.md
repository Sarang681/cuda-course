# Module 9 · Streams and concurrency

**About 5 hours.** A stream is a queue of GPU work that runs in order. Work in *different* streams can overlap: copies with kernels, and kernels with each other. Streams are how you hide the PCIe transfer cost you measured in Module 4.

Code: `m09-streams/streams.cu` (the four-stream pipeline, a cross-stream event, and a CUDA Graph)

## Why it matters

In real systems the GPU should never sit idle waiting for data. Overlapping transfers with compute is how inference servers and training input pipelines keep the GPU busy. CUDA Graphs then remove the per-launch overhead that dominates small batches.

## The model

- Every launch and async copy goes into a stream. If you don't name one, it goes into the default stream, which synchronises with the other ordinary streams.
- Within one stream, operations run in the order you queued them. Between streams there is no ordering guarantee, so they may overlap.
- `cudaMemcpyAsync` only truly overlaps when the host memory is pinned.
- The `copy engines` count from your Module 0 device query matters here. With two or more, uploads and downloads can run at the same time as each other and as kernels.

In async-runtime terms, a stream is an independent task that runs its steps in order. An event is like a oneshot channel: one stream signals it and another waits on it, without the CPU blocking.

## Worked code: a chunked pipeline

Split the data into chunks, and give each chunk its own stream for upload, compute and download. Chunk 1's upload can then run while chunk 0's kernel runs.

**Predict:** measure the copy time and the kernel time separately first. With four streams, what is the best total time you could hope for?

In `streams.cu`, each iteration of the loop queues `cudaMemcpyAsync` (host to device), `process<<<..., 0, streams[s]>>>` and `cudaMemcpyAsync` (device to host) on its own stream. The fourth launch parameter is the stream. The third, set to `0`, is the dynamic shared memory size from Module 6. The host buffer comes from `cudaMallocHost`, because pageable memory cannot overlap.

## Events: dependencies between streams

`cudaEventRecord(done, streams[0])` followed by `cudaStreamWaitEvent(streams[1], done, 0)` makes `streams[1]` wait for everything queued on `streams[0]` so far. `cudaStreamWaitEvent` makes the *GPU* wait, and the CPU carries on. `cudaEventSynchronize` makes the *CPU* wait.

## CUDA Graphs: launch overhead

Every launch costs a few microseconds of CPU and driver time. When kernels are tiny, as they often are in small-batch inference, that overhead dominates. A CUDA Graph records a sequence of launches once, then replays the whole sequence with one call. `streams.cu` captures 20 small launches between `cudaStreamBeginCapture` and `cudaStreamEndCapture`, instantiates the graph, and replays it 100 times with `cudaGraphLaunch`.

PyTorch uses this same mechanism: `torch.compile(mode="reduce-overhead")` captures CUDA Graphs for you.

## Exercises

- ★ Time the pipeline with one stream (everything in sequence) and with four. Profile both with `nsys` and compare the timelines. Did you get the speedup you predicted?
- ★ Allocate `h_data` with plain `malloc` instead. What happens to the overlap, and why?
- ★★ Try 1, 2, 4, 8 and 16 streams. Where does adding streams stop helping, and why?
- ★★ Launch 1,000 tiny kernels directly, then as a CUDA Graph. Measure the time per kernel each way.
- ★★★ Build a two-stage pipeline. Stream A preprocesses chunk i, and stream B runs a second kernel on chunk i only once A has finished it (use events), while A moves on to chunk i + 1.

## Check yourself

1. What does a stream guarantee, and what does it not?
2. Why does pageable host memory stop async copies from overlapping?
3. If copying takes 6 ms and computing takes 4 ms, what is the best total time you can get by overlapping them? What limits it?
4. What is the difference between `cudaStreamWaitEvent` and `cudaEventSynchronize`?
5. When do CUDA Graphs help, and when do they make no difference?

## Read or watch

- CUDA Programming Guide (https://docs.nvidia.com/cuda/cuda-programming-guide/): "Asynchronous Execution" in part 2, and "CUDA Graphs" in part 4.
- CUDA C++ Best Practices Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), the section on overlapping transfers with computation.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 11, from "Overlapping Kernel Execution with CUDA Streams" to "Using CUDA Events for Cross-Stream Synchronization". It adds two things this module skips: the stream-ordered memory allocator (`cudaMallocAsync`) and the per-thread default stream.
- Chapter 12, "CUDA Graphs", up to "Dynamic Graph Update".
- Leave "Programmatic Dependent Launch" and the thread-block-cluster sections for Part 2, because they need Hopper or newer.
