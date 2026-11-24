import numpy as np
from ml.src.drift import psi, flag


def test_same_distribution_is_stable():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 20000), rng.normal(0, 1, 20000)
    assert flag(psi(a, b)) == "stable"


def test_shifted_distribution_is_major():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 20000), rng.normal(1.5, 1, 20000)
    assert flag(psi(a, b)) == "major"


def test_missing_rate_change_is_detected():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    b = a.copy()
    b[:8000] = np.nan
    assert psi(a, b) > 0.25