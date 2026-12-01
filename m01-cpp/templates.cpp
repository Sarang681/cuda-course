// Module 1 · Type and non-type template parameters.

#include <cstdio>
#include <vector>
template <typename T>
T sum(const std::vector<T>& v) {
    T acc = T(0);
    for (const T& x : v) acc += x;
    return acc;
}

template <int N>
float dot(const float* a, const float* b) {
    float acc = 0.0f;
    for (int i = 0; i < N; ++i) acc += a[i] * b[i];   // N is known at compile time, so this loop unrolls
    return acc;
}
int main() {
    std::vector<float> v{1, 2, 3};
    float a[3] = {1, 2, 3};
    printf("sum = %g, dot = %g\n", sum(v), dot<3>(a, a));   // sum<float> and dot<3> are instantiated here
}
