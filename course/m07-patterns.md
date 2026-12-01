# Module 7 · More parallel patterns

**About 7 hours.** Most GPU algorithms are built from a handful of patterns: map, reduce, scan, histogram, stencil and compaction. You have done map and reduce. This module adds the rest. Scan matters most, because it turns "where should each thread write its output?" into a parallel problem.

Code: `m07-patterns/patterns.cu` (`histogram`, `scan_block`, `conv1d`; its `main()` is a smoke test for you to replace)

## Why it matters

Scan sits underneath stream compaction, radix sort, sparse-matrix formats and ML tricks such as packing variable-length sequences without padding. Histograms appear in quantisation calibration and top-k selection. A stencil is a convolution.

## Histogram: privatisation

If every thread does `atomicAdd` on 256 shared bins in global memory, threads that hit the same bin queue up. The fix is *privatisation*: each block counts into its own bins in shared memory, where atomics are cheap, and then merges into global memory once (`histogram` in `patterns.cu`: one global atomic per bin per block).

How much contention there is depends on the data. Uniform random bytes spread out across the bins. An image that is mostly one colour does not.

## Scan (prefix sum)

An *inclusive* scan of `[3, 1, 7, 0, 4]` is `[3, 4, 11, 11, 15]`: each output is the sum of everything up to and including that position. An *exclusive* scan shifts that right by one and starts at zero: `[0, 3, 4, 11, 11]`.

The simplest parallel version is Hillis–Steele (`scan_block`). At step d, every element adds in the element 2^d places to its left. After log₂(n) steps, every element has its full prefix sum. It runs in one block on up to 1,024 elements: `scan_block<<<1, 1024, 2 * 1024 * sizeof(float)>>>(d_in, d_out, n)`.

It needs two buffers because, done in place, one thread would read `src[tid - offset]` while another thread is overwriting it.

Hillis–Steele does O(n log n) additions, where a sequential scan does n. The Blelloch scan does O(n) work in two sweeps, up the tree and back down. It is a ★★★ exercise below.

**Scanning more than one block** takes three phases:

1. Scan each block independently, and write each block's total to an array.
2. Scan the array of block totals.
3. Add each block's offset (its exclusive scan total) to every element in that block.

**Stream compaction** keeps only the elements that pass a test, for example the positive ones:

1. `flags[i] = keep(x[i]) ? 1 : 0`
2. `pos = exclusive_scan(flags)`
3. If `flags[i]` is set, write `out[pos[i]] = x[i]`.

The output length is `pos[n - 1] + flags[n - 1]`. Every thread now knows exactly where to write, without any coordination.

## Stencil and convolution

Each output depends on a fixed neighbourhood of inputs. Filter weights are small, read-only, and read by every thread at the same time, which is exactly what *constant memory* is built for. `conv1d` reads its weights from `__constant__ float c_weights[]`, which the host fills once with `cudaMemcpyToSymbol`.

A tiled version loads each block's slice of input, plus `RADIUS` extra elements (the *halo*) on each side, into shared memory first.

## Exercises

- ★ Histogram 100M random bytes two ways: global atomics only, and privatised. Then make every byte the same value and run both again. What happens, and why?
- ★ Test `scan_block` against a CPU scan for every n from 1 to 1,024.
- ★ **Key exercise:** build the three-phase multi-block scan. Use it for stream compaction, keeping the positive values from 10M random floats. Check the result against `std::copy_if`.
- ★★ Write the tiled `conv1d` with a halo in shared memory, and compare it with the plain version. Is it actually faster? If not, why not? (Look up what the L1 cache does for you.)
- ★★ Write a 3×3 2D blur and run it on the greyscale image from Module 3.
- ★★★ Implement the Blelloch work-efficient scan and compare its speed with Hillis–Steele.
- ★★★ After Module 10, race your compaction against `thrust::copy_if`.

## Check yourself

1. Why does the block scan need two buffers?
2. How many additions does Hillis–Steele do for n elements, compared with a sequential scan?
3. Why does privatisation help a histogram, and when does it help most?
4. How does an exclusive scan of the keep-flags tell each thread where to write?
5. When is constant memory fast, and when is it slower than ordinary global memory?

## Read or watch

- PMPP, 5th ed.: chapter 7 (convolution), chapter 8 (stencil), chapter 9 (parallel histogram), chapter 11 (prefix sum), and chapter 14 (filtering, new in this edition).

**From *AI Systems Performance Engineering* (Fregly):**

- Chapter 7, "Read-Only Data Caches". Compare its approach with the constant memory used in this module.
- The book does not cover scan, histograms or compaction, so PMPP stays the main source here.
