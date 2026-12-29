import numpy as np

def dot_product(x: list, y: list) -> float:
    x = np.array(x, dtype = np.float64)
    y = np.array(y, dtype = np.float64)

    ans = x@y
    return ans