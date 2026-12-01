// Module 1 · Row-major Matrix type and CPU matmul: the reference for every GPU matmul in the course.
// Build: make m01-cpp/matrix

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct Matrix {
    int rows, cols;
    std::vector<float> data;   // row-major: element (r, c) lives at data[r * cols + c]

    Matrix(int r, int c) : rows(r), cols(c), data(static_cast<size_t>(r) * c, 0.0f) {}

    float& at(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }       // mutable access
    float at(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }  // read-only access
};

Matrix random_matrix(int r, int c, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Matrix m(r, c);
    for (float& x : m.data) x = dist(rng);    // `float&`: x is a reference, so this writes into m
    return m;
}

// C = A * B. `const Matrix&` is a read-only borrow: no copy, no mutation.
Matrix matmul(const Matrix& A, const Matrix& B) {
    assert(A.cols == B.rows);
    Matrix C(A.rows, B.cols);
    for (int i = 0; i < A.rows; ++i)
        for (int k = 0; k < A.cols; ++k) {     // i-k-j order walks B and C row by row
            float a = A.at(i, k);
            for (int j = 0; j < B.cols; ++j)
                C.at(i, j) += a * B.at(k, j);
        }
    return C;
}

bool all_close(const Matrix& X, const Matrix& Y, float tol = 1e-4f) {
    if (X.rows != Y.rows || X.cols != Y.cols) return false;
    for (size_t i = 0; i < X.data.size(); ++i)
        if (std::fabs(X.data[i] - Y.data[i]) > tol * (1.0f + std::fabs(Y.data[i]))) return false;
    return true;
}

int main() {
    Matrix I(3, 3);
    for (int i = 0; i < 3; ++i) I.at(i, i) = 1.0f;
    Matrix A = random_matrix(3, 3, 42);
    assert(all_close(matmul(A, I), A));
    assert(all_close(matmul(I, A), A));
    printf("all tests passed\n");
}
