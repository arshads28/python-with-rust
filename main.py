import numpy as np
from numba import njit
import time
import math
import fastmath   #  PyO3 Rust module

data = np.arange(90_000_000, dtype=np.float64)

def standard_loop(array):
    result = 0.0
    for i in range(len(array)):
        result += math.tanh(array[i]) * math.sqrt(array[i] + 1)
    return result

def standard_numpy(array):
    return np.sum(np.tanh(array) * np.sqrt(array + 1))

@njit
def numba_loop(array):
    result = 0.0
    for i in range(len(array)):
        result += math.tanh(array[i]) * math.sqrt(array[i] + 1)
    return result

def run_benchmark():

    print("\n--- SPEED CHECK (10 Million) ---")

    # # 1. Python loop
    # start = time.time()
    # res0 = standard_loop(data[:1000000])
    # print("Python loop:", res0, "time:", time.time() - start)

    print("\n")

    # 2. Numba
    numba_loop(data[:1])   # warm-up
    start = time.time()
    res1 = numba_loop(data)
    print("Numba loop: ", res1, "time:", time.time() - start)

    print("\n")

    # # 3. NumPy
    # start = time.time()
    # res2 = standard_numpy(data)
    # print("NumPy    : ", res2, "time:", time.time() - start)

    # print("\n")

    # 4. Rust (PyO3)
    start = time.time()
    res3 = fastmath.rust_loop(data)
    print("Rust (PyO3):", res3, "time:", time.time() - start)

if __name__ == "__main__":
    run_benchmark()
