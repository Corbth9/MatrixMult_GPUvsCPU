This is My project for CSC-475 at Furman University, Greenville SC.

Overview:

The main file is MatrixMultTimeProgram.py
  ->This file runs the main function that calls the file functions of running the program for the CPU and GPU in C++ and CUDA respectfully.

The CPPmatrix_mult.cpp is the C++ code for the CPU program
The matrix_mult_CUDA.cu is the CUDA code for the GPU program

Running MatrixMultTimeProgram.py produces "benchmark_results.csv"

N = matrix size

Tile = is CUDA specific for size of chunks

CPU_ms = is CPU computation time in ms

GPU_ms = is GPU computation time in ms

speedup = is calculated by CPU_ms/GPU_ms
