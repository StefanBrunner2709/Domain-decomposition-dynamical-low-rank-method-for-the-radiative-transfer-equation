"""Tests for DLR_rt/src/d1x1/balancing/costmodel.py."""
from types import SimpleNamespace

import numpy as np

from DLR_rt.src.d1x1.balancing.costmodel import (
    CostModel,
    complexity_cost,
    cost_features,
)

NMU = 64
TRUE = np.array([8e-4, 7e-7, 4e-9, 1e-10])  # a, l, b, c in seconds


def samples(n=60, seed=0, noise=0.0):
    """Subdomains of random Nx and constant rank, exact times (+ noise)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        f = cost_features(int(rng.integers(16, 1024)), NMU, [int(rng.integers(5, 40))] * 10)
        X.append(f)
        y.append(f @ TRUE * (1 + noise * rng.standard_normal()))
    return X, y


def fitted(**kw) -> CostModel:
    cm = CostModel(NMU)
    cm.add(*samples(**kw))
    cm.fit()
    return cm


def test_cost_features():
    assert np.allclose(cost_features(100, 20, [2, 4]),
                       [1, 100, 120 * (4 + 16) / 2, (8 + 64) / 2])


def test_fit_recovers_coefficients():
    cm = fitted()
    assert np.allclose(cm.coef, TRUE, rtol=1e-6) and cm.coef_list() == list(cm.coef)
    assert np.isclose(cm(300, 12), cost_features(300, NMU, [12]) @ TRUE)


def test_fit_with_noise_predicts_within_noise():
    cm = fitted(n=400, noise=0.05)
    X, y = samples(n=50, seed=1)
    pred = np.array([cm(int(f[1]), f[3] ** (1 / 3)) for f in X])
    assert np.median(abs(pred / np.array(y) - 1)) < 0.03


def test_complexity_fallback_and_window():
    cm = CostModel(NMU, max_samples=10, min_samples=6)
    assert cm.coef is None and cm.coef_list() is None
    assert cm(100, 7) == complexity_cost(100, NMU, 7)
    cm.add(*samples(n=5))
    cm.fit()
    assert cm.coef is None  # too few samples
    cm.add(*samples(n=20, seed=2))
    assert len(cm.y) == 10  # only the last max_samples
    cm.fit()
    assert cm.coef is not None


def test_row_share():
    assert np.isclose(CostModel(NMU).row_share(100, 7), 49 / complexity_cost(100, NMU, 7))
    cm = fitted()
    a, lin, b, c = TRUE
    assert np.isclose(cm.row_share(200, 10),
                      (lin + b * 100) / (a + lin * 200 + b * (200 + NMU) * 100 + c * 1000))
    # the fixed cost is shared by all rows: a row of a small subdomain counts more
    assert cm.row_share(32, 10) > cm.row_share(512, 10)


def test_scale():
    cm = CostModel(32)
    assert np.isclose(cm.scale(3.0, 128, 10, 64, 8),
                      3.0 * complexity_cost(64, 32, 8) / complexity_cost(128, 32, 10))
    # two halves cost more than the parent (Nmu r^2 + r^3 is paid twice)
    assert 1.5 < cm.scale(3.0, 128, 10, 64, 10) < 3.0


def test_calibrate_with_the_samples_of_all_processes():
    """One sample per subdomain of every process, ranks of the last window."""
    class Comm:  # 2 processes with the same subdomains
        def allgather(self, obj):
            return [obj, obj]

    grid = SimpleNamespace(Nmu=20)
    subs = [SimpleNamespace(Nx=100, rank_hist=[3, 3, 5, 7], grid=grid),
            SimpleNamespace(Nx=50, rank_hist=[4, 4, 4, 4], grid=grid)]
    cm = CostModel(min_samples=100)
    cm.calibrate(Comm(), subs, [1.0, 0.5], n_steps=2)
    assert cm.Nmu == 20 and cm.y == [1.0, 0.5, 1.0, 0.5]
    assert np.allclose(cm.X[0], cost_features(100, 20, [5, 7]))
    assert cm.coef is None  # too few samples
