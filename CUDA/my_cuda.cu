#include <stdio.h>
#include <iostream>
#include <cuda_runtime.h>

__global__ void hello() {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    printf("Block ID: %d, Thread ID: %d, Global ID: %d\n",
           blockIdx.x, threadIdx.x, thread);
}

int main() {
    int count = 0;
    cudaError_t err;

    err = cudaGetDeviceCount(&count);
    printf("Device Count: %d\n", count);

    if (count == 0) return 0;

    hello<<<2,10>>>();

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("Sync error: %s\n", cudaGetErrorString(err));
    }

    return 0;
}