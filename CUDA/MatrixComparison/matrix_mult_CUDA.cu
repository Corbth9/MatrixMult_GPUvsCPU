#include <iostream>
#include <cuda_runtime.h>

#ifndef N
#define N 2048
#endif

#ifndef TILE
#define TILE 16
#endif

__global__ void tiledMatrixMultiply(
    const float* A,
    const float* B,
    float* C,
    int n)
{
    // Shared memory tiles
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    // Process each pair of tiles
    for (int t = 0; t < n / TILE; t++) {

        // Load tiles from global memory
        // each thread will contain 16 elements from each row and column and as they increment at the same rate they will always match
        tileA[threadIdx.y][threadIdx.x] =
            A[row * n + (t * TILE + threadIdx.x)];

        tileB[threadIdx.y][threadIdx.x] =
            B[(t * TILE + threadIdx.y) * n + col];

        // Wait for all threads to finish loading
        __syncthreads();

        // Multiply the tiles colums and rows
        // for each tile multiply row x colum and accumilate sum
        for (int k = 0; k < TILE; k++) {
            sum += tileA[threadIdx.y][k] *
                   tileB[k][threadIdx.x];
        }

        // Wait before overwriting shared memory
        __syncthreads();
    }

    C[row * n + col] = sum;
}

int main()
{
    // Check whether a CUDA-compatible GPU is available
    int deviceCount = 0;

    cudaError_t error = cudaGetDeviceCount(&deviceCount);

    if (error != cudaSuccess || deviceCount == 0) {
        std::cerr << "CUDA unavailable: No compatible NVIDIA GPU detected.\n";

        // Clear any pending CUDA error
        cudaGetLastError();

        return 2;
    }

    std::cout << "CUDA GPU detected. Starting benchmark...\n";
    
    //calculating amount of bytes needed per matrixies, N*N*bytelenghtofintnumber
    const size_t bytes = N * N * sizeof(float);

    // Initialize matrices NxN
    float *h_A = new float[N * N];
    float *h_B = new float[N * N];
    float *h_C = new float[N * N];

    for (int i = 0; i < N * N; i++) {
        h_A[i] = static_cast<float>(i % 10);
        h_B[i] = static_cast<float>(i % 10);
    }

    //init empty pointers
    float *d_A, *d_B, *d_C;

    // Allocating memory on GPU to initialized pointers using bytes calculated
    if (cudaMalloc(&d_A, bytes) != cudaSuccess) {
        std::cerr << "Error: Could not allocate GPU memory for matrix A.\n";
        return 1;
    }

    if (cudaMalloc(&d_B, bytes) != cudaSuccess) {
        std::cerr << "Error: Could not allocate GPU memory for matrix B.\n";
        cudaFree(d_A);
        return 1;
    }

    if (cudaMalloc(&d_C, bytes) != cudaSuccess) {
        std::cerr << "Error: Could not allocate GPU memory for matrix C (result).\n";
        cudaFree(d_A);
        cudaFree(d_B);
        return 1;
    }

    // Moving Matrixes from CPU to GPU memory
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    //initailizes sizes of tiles and blocks
    // the threads are 16x16 = 256 threads per block
    // the blocks are 4096/16 x 4096/16 = 256 x 256 = 65,536 blocks
    // the amount of blocks is how many times the function tiled matrix multiply runs
    dim3 threads(TILE, TILE);
    dim3 blocks(N / TILE, N / TILE);

    // Time only the GPU kernel
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up execution cause otherwise the first value is 10x as slow as appeently it needs to comunicate/snyc with GPU
    tiledMatrixMultiply<<<blocks, threads>>>(
        d_A, d_B, d_C, N
    );

    cudaDeviceSynchronize();

    //starts GPU timer
    cudaEventRecord(start);

    // Sending MatrixA, MatrixB, empty ResultMatrix, and size to matrix mult function.
    tiledMatrixMultiply<<<blocks, threads>>>(d_A, d_B, d_C, N);

    //stops GPU timer
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // copies resulting matrix from GPU and moves it back to CPU memory
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    //print return
    std::cout << "GPU kernel time: "
              << milliseconds << " ms\n";

    ////MEMORY CLEANUP
    //cleans alloted GPU memory form init address pointers
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    //destroys variables start and stop
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    //cleans up CPU memory
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    //exits
    return 0;
}
