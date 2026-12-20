# License: MIT

import numpy as np


def make_env(shape=(1000, 1000), seed=0, dtype=np.double):
    """Generate word counts and their compressed rows outside the timed loop."""
    rng = np.random.RandomState(seed)
    data = rng.binomial(2, 0.01, size=shape).astype(dtype)
    labels = rng.choice([-1, 1], size=shape[0]).astype(dtype)
    rows, indices = np.nonzero(data)
    indptr = np.zeros(shape[0] + 1, dtype=np.intp)
    indptr[1:] = np.bincount(rows, minlength=shape[0]).cumsum()
    return (data, labels, indptr, indices, data[rows, indices]), {}
