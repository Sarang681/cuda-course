# Module 1 · Just enough C++ (for a Rust programmer)

**About 8 hours.** CUDA kernels use a small, C-like subset of C++. You need roughly a tenth of the language: raw pointers, manual memory, structs, references, a little templating, and the build model. Everything else can wait.

Code: `m01-cpp/pointers.cpp`, `m01-cpp/matrix.cpp`, `m01-cpp/templates.cpp` (CPU only; `make` builds them with AddressSanitizer and UBSan, so they run on any machine, Mac included)

## Why it matters

Every CUDA bug that costs you an evening comes down to a pointer: indexing past the end of an array, using a host pointer on the device, or two threads writing to the same address. C++ will not warn you about any of these. Learn the sharp edges on the CPU first, where the tooling is better.

## Mental model: Rust with the borrow checker switched off

In Rust, undefined behaviour needs an `unsafe` block. In C++, every line is effectively `unsafe`. Most C++ ideas map straight onto ones you already know:

| Rust | C++ | Watch out for |
| --- | --- | --- |
| `*mut f32`, `*const f32` | `float*`, `const float*` | In CUDA these are the normal case, not the exception |
| `&mut T`, `&T` | `T&`, `const T&` | No lifetime checks, so a reference can dangle |
| `Vec<f32>` | `std::vector<float>` | `.data()` gives the raw pointer you pass to CUDA |
| `Box<T>` | `std::unique_ptr<T>` | |
| `impl Drop` | Destructor `~T()` | RAII works exactly like Drop |
| Generics plus traits | Templates | Checked only when instantiated; no trait bounds |
| `macro_rules!` | `#define` | Plain text substitution, with no hygiene |
| `mod`, `use`, crates | `#include`, separate compilation, linker | A header is text pasted into each file that includes it |
| `i32`, `u32`, `usize` | `int`, `unsigned`, `size_t` | Signed overflow is undefined behaviour |
| Panic on out-of-bounds | Nothing | Out-of-bounds access is silent undefined behaviour |
| Passing by value moves | Passing by value **copies** | Passing a `std::vector` by value copies the whole buffer |

## Pointers and raw memory

**Predict:** read `m01-cpp/pointers.cpp` and work out on paper what it prints before running it.

The operators to know: `&x` takes an address, `*p` dereferences, `p[i]` means `*(p + i)`, and `nullptr` is the null pointer. Allocate with `malloc`/`free` or `new[]`/`delete[]`, and never mix the two.

CUDA adds a second address space. A host pointer and a device pointer are both `float*`, so the type system cannot tell them apart. The convention is to prefix them `h_` and `d_`, and never dereference a `d_` pointer in host code.

## References and `const`

- `void f(const Matrix& m)` is a shared borrow: no copy, no mutation.
- `void f(Matrix& m)` is a mutable borrow.
- `void f(Matrix m)` **copies** the whole matrix. This is a common accidental slowdown.
- `const float* p` means you cannot write through `p`. `float* const p` means `p` itself cannot be reassigned.
- In kernels you will see `const float* __restrict__ x`. `__restrict__` promises no other pointer aliases this memory, much like `&mut` uniqueness. It lets the compiler optimise more aggressively.

## Structs, RAII and a real program

`m01-cpp/matrix.cpp` is the matrix type you will reuse as the CPU reference for every GPU matmul in the course: a row-major `Matrix` (element (r, c) at `data[r * cols + c]`), a random initialiser, an i-k-j matmul, and an `all_close` comparison with a relative tolerance. Build it with the sanitizers on; they are the nearest thing C++ has to Miri:

```
make m01-cpp/matrix && ./m01-cpp/matrix
```

## Templates and lambdas

Templates are generics that are checked only when used. CUDA code leans on *non-type* template parameters, which let a tile size become a compile-time constant (see `dot<N>` in `m01-cpp/templates.cpp`: because `N` is known at compile time, the loop unrolls).

Lambdas are closures: `[&](int i) { return v[i] * 2; }` captures by reference, and `[=]` captures by value. Module 4's timing helper takes a lambda.

## The build model in five sentences

Each `.cpp` or `.cu` file is compiled on its own into an object file. `#include` pastes a header's text into the file before compilation. `#pragma once` at the top of a header stops it being pasted twice. The linker then joins the object files into one executable. In this repo each program is a single `.cu` file plus headers from `common/`, built by the root `Makefile` with `-Icommon`.

## Exercises

- ★ Add `Matrix transpose(const Matrix&)`, and test that transposing twice gives back the original.
- ★ Write the textbook i-j-k matmul. Time it against the i-k-j version at 512×512 with `std::chrono`. Predict the winner and why before running. (Hint: cache lines. This is the CPU cousin of memory coalescing in Module 4.)
- ★ Write an out-of-bounds bug on purpose, such as `A.at(A.rows, 0)`. Build with the sanitizers and read the report. Then build without them (`make m01-cpp/matrix CXXFLAGS="-std=c++17 -O1"`) and watch the program "work".
- ★★ Turn `Matrix` into `template <typename T> struct Matrix`. Multiply two 256×256 matrices in `float` and in `double`, and measure the largest difference. This is why every GPU test needs a tolerance.
- ★★ Write a `Timer` struct whose constructor records the start time and whose destructor prints the elapsed time. That is RAII working exactly like Drop.
- ★★★ Explain why the compiler can vectorise `void add(float* __restrict__ a, const float* __restrict__ b, int n)` more easily than the same function without `__restrict__`.

## Check yourself

1. What does `p[3]` compile to, and what happens if `p` points to only three floats?
2. When does passing a `std::vector<float>` to a function copy the entire buffer, and how do you avoid it?
3. Why can't the compiler tell a host pointer from a device pointer, and what convention makes up for that?
4. What is the C++ equivalent of Drop, and when exactly does it run?

## Read or watch

- learncpp.com (https://www.learncpp.com/): the chapters on pointers, references, `const`, structs and templates. Skip inheritance and virtual functions.
- Bjarne Stroustrup's *A Tour of C++* if you prefer a book: it is short and modern.
