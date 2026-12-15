# 1. CUDA Basics

These notes build the basic CUDA C++ model before moving into GPU architecture and execution. More CUDA Basics notes may be added here as needed.

| Note | Topic | Status |
| --- | --- | --- |
| 01 | [First CUDA Program](../../01_first_cuda_program/) | Available |
| 02 | [Threads, Blocks, and Grids](../../02_threads_blocks_grids/) | Available |
| 03 | [Vector Addition](../../03_vector_addition/) | Available |
| 04 | [Scaling CUDA Kernels](../../04_scaling_cuda_kernels/): arbitrary `N`, ceiling division, bounds checks, multi-block execution, and grid-stride loops | Available |
| 05 | [2D and 3D CUDA Indexing](../../05_2d_3d_cuda_indexing/): `dim3`, `.x/.y/.z`, matrix and image mapping, row and column indexing | Available |
| 06 | [CUDA Function Types and Runtime Basics](../../06_cuda_function_types_runtime_basics/): `__host__`, `__device__`, `__global__`, device helper functions, and basic runtime/API behavior | Available |
| 07 | Errors and Device Properties: CUDA error codes, kernel launch and async errors, `cudaGetDeviceProperties`, compute capability, warp size, SM count, and limits | Not available yet |
| 08 | Timing and First Performance Measurements: CUDA events, synchronization, warm-up, kernel time versus end-to-end time, and a bandwidth or CPU-versus-GPU experiment | Not available yet |
| 09 | CUDA Basics Final Exercise: one arbitrary-size CUDA program with allocation, copies, scalable indexing, error checking, timing, and validation | Not available yet |
