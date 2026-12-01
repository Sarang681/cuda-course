# Module 3 · Your first kernels

**About 6 hours.** A kernel is a function that every thread runs. Each thread works out which element is its own from its block and thread indices. That is the whole programming model. The rest of this module is plumbing: moving memory, launching kernels, and checking for errors.

Code: `common/cuda_check.cuh`, `m03-first-kernels/vec_add.cu`, `m03-first-kernels/saxpy_grey.cu`

## Why it matters

Every kernel in the rest of the course is this module's skeleton plus optimisations. Get the habits right here, especially error checking, and later debugging gets much easier.

## The model

- A `__global__` function is a **kernel**. It runs on the GPU, is launched from the CPU, and returns `void`.
- A `__device__` function can only be called from GPU code. `__host__ __device__` compiles a function for both, which is handy for small helpers you share with a CPU reference.
- You launch with `kernel<<<blocks, threads_per_block>>>(args)`. A block holds at most 1,024 threads. Use a multiple of 32 (one warp); 256 is a good default.
- Inside a kernel, `threadIdx`, `blockIdx`, `blockDim` and `gridDim` tell each thread where it is. Each has `.x`, `.y` and `.z`.
- Launches are **asynchronous**: the CPU carries on immediately. `cudaMemcpy` and `cudaDeviceSynchronize` wait for the GPU.

Compare it to `(0..n).into_par_iter().for_each(|i| c[i] = a[i] + b[i])` in Rayon. The difference is that you write only the closure body, you compute `i` yourself, and nothing stops two threads writing the same element.

*Diagram in the doc: "Each thread finds its element: i = blockIdx.x × blockDim.x + threadIdx.x".* Three blocks of 8 threads cover a 24-element array; block 1, thread 3 computes i = 1 × 8 + 3 = 11. Launched as `kernel<<<3, 8>>>`, each block covers one contiguous slice of the array.

## Error checking comes first

Kernels fail silently. A bad launch configuration, an out-of-bounds write, or the wrong `-arch` flag all leave your output as garbage with no message. `common/cuda_check.cuh` gives you two macros:

- `CUDA_CHECK(call)` wraps every CUDA runtime call and exits with the file, line and error name on failure.
- `CUDA_CHECK_LAUNCH()` goes straight after a kernel launch: `cudaGetLastError()` catches a bad launch configuration, and `cudaDeviceSynchronize()` catches errors raised while the kernel ran.

Synchronising after every launch is slow, so keep it for development and drop the `cudaDeviceSynchronize` from timed runs.

## Worked code: vector add

**Predict:** how long will the kernel take on a T4 for 16M elements? Use the bandwidth sum from Module 2.

Read `m03-first-kernels/vec_add.cu`, then build and run it:

```
make m03-first-kernels/vec_add && ./m03-first-kernels/vec_add
```

The pattern never changes: allocate on the device, copy in, launch, check, copy out, verify, free. Note the ceiling division for the block count: `(n + threads - 1) / threads`.

## Grid-stride loops

Launch a grid sized to the hardware instead of to the data, and let each thread loop (`saxpy` in `saxpy_grey.cu`):

```cpp
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    y[i] = a * x[i] + y[i];
// launched as saxpy<<<32 * sms, 256>>>(...), with sms from cudaDevAttrMultiProcessorCount
```

This gives you one launch configuration for any `n`. It also amortises the index arithmetic over several elements. And it makes debugging easy: launch `<<<1, 1>>>` and the kernel runs serially, in order.

## 2D grids: RGB to greyscale

For images and matrices, use 2D blocks and grids with `dim3` (`rgb_to_grey` in `saxpy_grey.cu`). Map `threadIdx.x` to the column, because columns are contiguous in a row-major layout. Module 4 explains why that matters so much.

`saxpy_grey.cu`'s `main()` is a smoke test only: it proves both kernels launch, and the exercises below ask you to replace it with a real harness.

## Exercises

- ★ Run vector add with `n = 1000000`, which is not a multiple of 256. Then delete the `if (i < n)` guard. Run it normally, then under `compute-sanitizer ./m03-first-kernels/vec_add`. What does each run report?
- ★ Write a SAXPY harness and check it against a CPU loop. Launch it with `<<<1, 1>>>` and with `<<<32 * sms, 256>>>`; both must give the same answer.
- ★ Generate a 1920×1080 RGB gradient on the CPU, convert it on the GPU, and save it as a PGM file (a 3-line text header followed by raw bytes) so you can look at it.
- ★ Time three things with `std::chrono`: the CPU loop, the GPU kernel alone (synchronise before you stop the clock), and the GPU kernel plus both copies. Predict first. What fraction of the GPU total is spent copying?
- ★★ Write `template <typename T> class DeviceBuffer` that calls `cudaMalloc` in its constructor and `cudaFree` in its destructor. Delete its copy constructor with `DeviceBuffer(const DeviceBuffer&) = delete;`. Why is that line essential? (Think about why `Box` is not `Copy`.)
- ★★ Launch with 1,025 threads per block. Which error do you get, and which check catches it?
- ★★★ Make each thread handle 4 elements. Try two layouts: 4 consecutive elements per thread, or 4 elements spaced a whole grid apart. Which is faster? Guess why, then check your guess in Module 4.

## Check yourself

1. With 128 threads per block, what is the global index of thread 5 in block 3?
2. Why does nearly every kernel start with an `if (i < n)` guard?
3. Why do you need both `cudaGetLastError()` and a synchronise to catch every kernel error?
4. What happens if you pass `h_a` instead of `d_a` to a kernel?
5. Why should the block size be a multiple of 32?

## Read or watch

- An Even Easier Introduction to CUDA, the rest of it: https://developer.nvidia.com/blog/even-easier-introduction-cuda/
- CUDA Programming Guide (https://docs.nvidia.com/cuda/cuda-programming-guide/), part 2: "Intro to CUDA C++" and "Writing CUDA SIMT Kernels".
- PMPP, 5th ed., chapters 2 and 3.
- GPU MODE lecture 2 (https://youtu.be/NQ-0D5Ti2dc): a recap of PMPP chapters 1 to 3.

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 6, "CUDA Programming Refresher" (launch configuration, 2D and 3D kernel inputs) and "Choosing Threads-per-Block and Blocks-per-Grid Sizes". Read it after you have written your own kernels. If a second explanation in different words makes sense straight away, the first one stuck.
