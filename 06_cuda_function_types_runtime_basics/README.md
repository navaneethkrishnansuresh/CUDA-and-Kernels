# Note 06: CUDA Function Types and Runtime Basics

This note explains where CUDA functions execute, what can be called from the CPU or GPU, how kernel arguments behave, and what the CUDA Runtime API handles during execution.

## Index

- `__host__`, `__device__`, `__global__`, and `__host__ __device__`
- device helper functions and why kernels return `void`
- scalar arguments, pointers, and host versus device memory
- CUDA Runtime API and Driver API
- CUDA contexts and what the Runtime API abstracts
- synchronous and asynchronous kernel execution
- `cudaDeviceSynchronize()` and when synchronization matters
- why this execution model matters for inference engines

Open the notebook: [06_cuda_function_types_runtime_basics.ipynb](06_cuda_function_types_runtime_basics.ipynb)
