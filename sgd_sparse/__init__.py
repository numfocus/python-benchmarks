import numpy as np
from scipy.sparse import csr_matrix


def make_env(shape=(2000, 10000), seed=0, words=100):
    """Generate documents, combining repeated token IDs into counts."""
    rng = np.random.RandomState(seed)
    rows = np.repeat(np.arange(shape[0]), words)
    tokens = rng.randint(shape[1], size=rows.size)
    X = csr_matrix((np.ones(rows.size), (rows, tokens)), shape=shape)
    y = np.where(X.dot(rng.normal(size=shape[1])) >= 0, 1, -1)
    return (X, y), {}
