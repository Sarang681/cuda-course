// Module 1 · Raw pointers and pointer arithmetic. Predict the output before running.
// Build: make m01-cpp/pointers   (CPU only, with AddressSanitizer and UBSan)

#include <cstdio>
#include <cstdlib>

// Like `unsafe fn scale(x: *mut f32, n: i32, s: f32)` in Rust: nothing checks n.
void scale(float* x, int n, float s) {
    for (int i = 0; i < n; ++i) x[i] *= s;    // x[i] is exactly *(x + i)
}

int main() {
    int n = 4;
    float* buf = (float*)malloc(n * sizeof(float));   // raw, uninitialised heap memory
    for (int i = 0; i < n; ++i) buf[i] = i;
    scale(buf, n, 2.0f);       // 0 2 4 6
    scale(buf + 2, 2, 10.0f);  // pointer arithmetic: only the last two elements
    for (int i = 0; i < n; ++i) printf("%g ", buf[i]);
    printf("\n");              // prints: 0 2 40 60
    free(buf);                 // forget this and you leak; do it twice and it's UB
}
