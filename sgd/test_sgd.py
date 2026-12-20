# License: MIT

import unittest

import numpy as np

from sgd import make_env
from sgd.sgd_python import benchmarks


class TestSGD(unittest.TestCase):

    def test_margin_and_empty_row(self):
        # The second row is exactly on the margin and must not update.
        args = (np.array([[10., 0.], [10., 0.], [0., 0.], [0., 2.]]),
                np.array([1., 1., -1., -1.]), np.array([0, 1, 2, 2, 3]),
                np.array([0, 0, 1]), np.array([10., 10., 2.]))
        for run in benchmarks:
            np.testing.assert_allclose(run(*args), [0.1, -0.02])

    def test_against_numpy(self):
        args, kwargs = make_env(shape=(120, 75))
        data, labels = args[:2]
        expected = np.zeros(data.shape[1])
        for row, label in zip(data, labels):
            if label * np.dot(row, expected) < 1.0:
                expected += 0.01 * label * row
        for run in benchmarks:
            np.testing.assert_allclose(run(*args, **kwargs), expected)
