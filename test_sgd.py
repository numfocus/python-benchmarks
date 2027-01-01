import unittest

import numpy as np
from scipy.sparse import csr_matrix

from sgd_dense.sgd_dense_python import sgd_dense_python
from sgd_sparse.sgd_sparse_python import sgd_sparse_python


class TestSGD(unittest.TestCase):
    def test_hinge_updates(self):
        # Second row is exactly on the margin. Third row is empty.
        X = np.array([[2., 0.], [1., 0.], [0., 0.], [1., 2.]])
        y = np.array([1, 1, -1, -1])
        for train, data in [(sgd_dense_python, X),
                            (sgd_sparse_python, csr_matrix(X))]:
            np.testing.assert_allclose(train(data, y, 1, 0.5), [0.5, -1.])
            np.testing.assert_allclose(train(data, y, 2, 0.5), [1., -1.])
