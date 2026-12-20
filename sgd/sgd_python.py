# License: MIT

"""One pass of linear hinge-loss SGD with a constant learning rate."""

import numpy as np


def sgd_python_dense(data, labels, indptr, indices, values):
    weights = np.zeros(data.shape[1], dtype=data.dtype)
    for i, label in enumerate(labels):
        score = 0.0
        for j in range(data.shape[1]):
            score += weights[j] * data[i, j]
        if label * score < 1.0:
            for j in range(data.shape[1]):
                weights[j] += 0.01 * label * data[i, j]
    return weights


def sgd_python_sparse(data, labels, indptr, indices, values):
    weights = np.zeros(data.shape[1], dtype=data.dtype)
    for i, label in enumerate(labels):
        score = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            score += weights[indices[k]] * values[k]
        if label * score < 1.0:
            for k in range(indptr[i], indptr[i + 1]):
                weights[indices[k]] += 0.01 * label * values[k]
    return weights


benchmarks = (sgd_python_dense, sgd_python_sparse)
