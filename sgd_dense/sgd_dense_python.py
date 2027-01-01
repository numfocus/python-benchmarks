import numpy as np


def sgd_dense_python(X, y, epochs=3, rate=0.01):
    """Minimize hinge loss with one SGD step per row."""
    n, p = X.shape
    w = np.zeros(p)
    for epoch in range(epochs):
        for i in range(n):
            score = 0.0
            for j in range(p):
                score += w[j] * X[i, j]
            if y[i] * score < 1:
                step = rate * y[i]
                for j in range(p):
                    w[j] += step * X[i, j]
    return w


benchmarks = (sgd_dense_python,)
