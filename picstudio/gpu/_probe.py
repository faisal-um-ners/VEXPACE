"""A one-line CUDA kernel used to check that the GPU toolchain works."""
from numba import cuda


@cuda.jit
def count(a):
    i = cuda.grid(1)
    if i < a.size:
        cuda.atomic.add(a, 0, 1.0)
