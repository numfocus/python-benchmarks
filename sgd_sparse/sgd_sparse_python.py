import numpy as np


def sgd_sparse_python(X, y, epochs=3, rate=0.01):
    """Minimize hinge loss, visiting only stored CSR entries."""
    n, p = X.shape
    w = np.zeros(p)
    data, indices, indptr = X.data, X.indices, X.indptr
    for epoch in range(epochs):
        for i in range(n):
            start, stop = indptr[i], indptr[i + 1]
            score = 0.0
            for k in range(start, stop):
                score += w[indices[k]] * data[k]
            if y[i] * score < 1:
                step = rate * y[i]
                for k in range(start, stop):
                    w[indices[k]] += step * data[k]
    return w


benchmarks = (sgd_sparse_python,)
