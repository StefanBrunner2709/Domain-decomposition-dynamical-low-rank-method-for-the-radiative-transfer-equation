"""Tests for DLR_rt/src/d1x1/costmodel.py."""
import numpy as np

from DLR_rt.src.d1x1.costmodel import CostModel, cost_features
from DLR_rt.src.d1x1.rebalance_split import model_cost

Nmu = 64
TRUE = np.array([8e-4, 7e-7, 4e-9, 1e-10])  # a, l, b, c in seconds


def samples(n=60, seed=0, noise=0.0):
    """Subdomains with random Nx and constant-rank histories, exact times + noise."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        Nx, r = int(rng.integers(16, 1024)), int(rng.integers(5, 40))
        f = cost_features(Nx, Nmu, [r] * 10)
        X.append(f)
        y.append(f @ TRUE * (1 + noise * rng.standard_normal()))
    return X, y


def test_cost_features():
    f = cost_features(100, 20, [2, 4])
    assert np.allclose(f, [1, 100, 120 * (4 + 16) / 2, (8 + 64) / 2])


def test_fit_recovers_coefficients():
    cm = CostModel(Nmu)
    cm.add(*samples())
    cm.fit()
    assert np.allclose(cm.coef, TRUE, rtol=1e-6)
    assert np.isclose(cm(300, 12), cost_features(300, Nmu, [12]) @ TRUE)


def test_fit_with_noise_predicts_within_noise():
    cm = CostModel(Nmu)
    cm.add(*samples(n=400, noise=0.05))
    cm.fit()
    X, y = samples(n=50, seed=1)
    pred = np.array([cm(int(f[1]), (f[3]) ** (1 / 3)) for f in X])
    assert np.median(abs(pred / np.array(y) - 1)) < 0.03


def test_fallback_and_window():
    cm = CostModel(Nmu, max_samples=10, min_samples=6)
    assert cm.coef is None and cm(100, 7) == model_cost(100, Nmu, 7)
    X, y = samples(n=5)
    cm.add(X, y)
    cm.fit()
    assert cm.coef is None  # too few samples: plain model
    cm.add(*samples(n=20, seed=2))
    assert len(cm.y) == 10  # only the last max_samples are kept
    cm.fit()
    assert cm.coef is not None


def test_row_share():
    cm = CostModel(Nmu)
    assert np.isclose(cm.row_share(100, 7), 49 / model_cost(100, Nmu, 7))  # fallback
    cm.add(*samples())
    cm.fit()
    a, lin, b, c = TRUE
    t = a + lin * 200 + b * (200 + Nmu) * 100 + c * 1000
    assert np.isclose(cm.row_share(200, 10), (lin + b * 100) / t)
    # the fixed cost is shared by all rows: one row of a big subdomain is a smaller
    # share of its cost than one row of a small one
    assert cm.row_share(32, 10) > cm.row_share(512, 10)
