"""Numerical checks for the saved-artifact camera diagnostics."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from r1_functional_sensitivity import distribution, pair_arrays


class FunctionalSensitivityTests(unittest.TestCase):
    def test_softmax_geometry_against_dense_jacobian(self):
        rng = np.random.default_rng(3101)
        z = rng.normal(size=(8, 7, 256))
        support = np.tile(np.linspace(-1, 1, 256), (7, 1))
        result = distribution(z, 1.2, support, support[0])
        p = result["p"][0, 0]
        jac = (np.diag(p) - np.outer(p, p)) / 1.2
        self.assertAlmostEqual(result["trace"][0, 0], np.trace(jac), places=11)
        self.assertAlmostEqual(result["frob"][0, 0], np.linalg.norm(jac), places=11)
        self.assertLess(abs(result["spectral"][0, 0] - np.linalg.eigvalsh(jac)[-1]), 2e-4)
        self.assertLess(result["residual"][0, 0], 2e-4)

    def test_local_prediction_is_exact_for_constant_logit_shift(self):
        rng = np.random.default_rng(19)
        z = rng.normal(size=(8, 7, 256))
        shifted = z + 7.5
        support = np.tile(np.linspace(-1, 1, 256), (7, 1))
        a = distribution(z, 1.0, support, support[0])
        b = distribution(shifted, 1.0, support, support[0])
        values = pair_arrays(z, shifted, a, b, np.zeros((8, 7)), np.zeros((8, 7)),
                             support, support[0], 1.0)
        self.assertLess(np.max(np.abs(values["js"])), 1e-12)
        self.assertLess(np.max(np.abs(values["centered_logit_l2"])), 1e-12)
        self.assertLess(np.max(np.abs(values["mu_signed"])), 1e-12)
        self.assertLess(np.max(np.abs(values["prediction"])), 1e-12)


if __name__ == "__main__":
    unittest.main()
