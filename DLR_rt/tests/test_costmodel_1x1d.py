"""Tests for DLR_rt/src/d1x1/balancing/costmodel.py."""
import numpy as np

from DLR_rt.src.d1x1.balancing.costmodel import (
    CostModel,
    calibrate,
    cost_features,
    plain_cost,
)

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
    assert cm.coef is None and cm(100, 7) == plain_cost(100, Nmu, 7)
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
    assert np.isclose(cm.row_share(100, 7), 49 / plain_cost(100, Nmu, 7))  # fallback
    cm.add(*samples())
    cm.fit()
    a, lin, b, c = TRUE
    t = a + lin * 200 + b * (200 + Nmu) * 100 + c * 1000
    assert np.isclose(cm.row_share(200, 10), (lin + b * 100) / t)
    # the fixed cost is shared by all rows: one row of a big subdomain is a smaller
    # share of its cost than one row of a small one
    assert cm.row_share(32, 10) > cm.row_share(512, 10)


def test_scale():
    """The measured weight scaled with the model ratio, the plain model unfitted."""
    cm = CostModel(32)
    assert np.isclose(cm.scale(3.0, 128, 10, 64, 8),
                      3.0 * plain_cost(64, 32, 8) / plain_cost(128, 32, 10))
    # two halves cost more than the parent (Nmu r^2 + r^3 is paid twice)
    left, right = (cm.scale(3.0, 128, 10, n, 10) for n in (64, 64))
    assert 1.5 < left == right < 3.0


def test_calibrate_uses_samples_of_all_ranks():
    """One sample per subdomain of every rank, rank history of the last window."""
    from types import SimpleNamespace

    class Comm:  # 2 ranks that hold the same samples
        def allgather(self, obj):
            return [obj, obj]

    subs = [SimpleNamespace(Nx=100, rank_hist=[3, 3, 5, 7]),
            SimpleNamespace(Nx=50, rank_hist=[4, 4, 4, 4])]
    cm = CostModel(20, min_samples=100)
    calibrate(Comm(), cm, subs, [1.0, 0.5], n_steps=2)
    assert cm.y == [1.0, 0.5, 1.0, 0.5]
    assert np.allclose(cm.X[0], cost_features(100, 20, [5, 7]))
    assert cm.coef is None  # too few samples
