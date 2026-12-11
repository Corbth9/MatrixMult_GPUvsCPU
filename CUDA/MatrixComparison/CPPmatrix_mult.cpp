
#include <iostream>
#include <vector>
#include <chrono>

#ifndef N
#define N 256
#endif

void multiplyMatrices(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C)
{
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;

            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

int main()
{
    // Allocate matrices
    std::vector<float> A(N * N);
    std::vector<float> B(N * N);
    std::vector<float> C(N * N, 0.0f);

    // Initialize identical deterministic input data
    for (int i = 0; i < N * N; ++i) {
        A[i] = static_cast<float>(i % 10);
        B[i] = static_cast<float>(i % 10);
    }

    // Time multiplication only
    auto start = std::chrono::steady_clock::now();

    multiplyMatrices(A, B, C);

    auto end = std::chrono::steady_clock::now();

    std::chrono::duration<double, std::milli> elapsed = end - start;

    std::cout << "CPU time: "
              << elapsed.count() << " ms\n";

    return 0;
}
