import numpy as np


def make_env(shape=(2000, 100), seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=shape)
    y = np.where(X.dot(rng.normal(size=shape[1])) >= 0, 1, -1)
    return (X, y), {}
