"""
Cost of one time step of a subdomain.

    complexity model   (Nx + Nmu) r^2 + r^3                  leading-order operations
    calibrated model   t = a + l Nx + b (Nx + Nmu) r^2 + c r^3   (seconds per step)

The calibrated model adds the fixed cost per subdomain (a) and the cost per grid
point (l) to the complexity model, fitted to the measured busy times.
The balancers always balance on measured times. The model is only used to
estimate what has not been measured yet: the children of a split (split.py) and
the cost of one grid row (shift.py). Until it is fitted, the complexity model is
used; only ratios of it matter.
"""
import numpy as np
from scipy.optimize import nnls


def complexity_cost(Nx, Nmu: int, r):
    """Complexity model of one step, (Nx + Nmu) r^2 + r^3, no fixed cost."""
    r = np.asarray(r, dtype=float)
    return (np.asarray(Nx, dtype=float) + Nmu) * r**2 + r**3


def cost_features(Nx: int, Nmu: int, r_hist) -> np.ndarray:
    """[1, Nx, mean (Nx + Nmu) r^2, mean r^3] over the ranks r_hist of a window."""
    r = np.asarray(r_hist, dtype=float)
    return np.array([1.0, Nx, np.mean((Nx + Nmu) * r**2), np.mean(r**3)])


class CostModel:
    """Calibrated cost model, the complexity model until there are enough samples."""

    def __init__(self, Nmu: int | None = None, max_samples: int = 2000,
                 min_samples: int = 6):
        self.Nmu, self.max_samples, self.min_samples = Nmu, max_samples, min_samples
        self.X, self.y = [], []
        self.coef = None  # (a, l, b, c), None = complexity model

    def calibrate(self, comm, subs, w, n_steps: int):
        """
        Add the samples of the last window (busy seconds per step w of the local
        subdomains, their Nx and rank history) of all processes and refit. One
        allgather, every process gets the same samples and the same fit.
        """
        self.Nmu = subs[0].grid.Nmu
        feats = [cost_features(s.Nx, self.Nmu, s.rank_hist[-n_steps:]) for s in subs]
        for f, y in comm.allgather((feats, [float(x) for x in w])):
            self.add(f, y)
        self.fit()

    def add(self, features, t_step):
        """Samples: rows of cost_features and the measured seconds per step."""
        self.X.extend(np.atleast_2d(features).tolist())
        self.y.extend(np.atleast_1d(t_step).tolist())
        self.X, self.y = self.X[-self.max_samples:], self.y[-self.max_samples:]

    def fit(self):
        X, y = np.array(self.X), np.array(self.y)
        if len(y) < self.min_samples or np.linalg.matrix_rank(X) < 2:
            return
        scale = X.max(axis=0)
        scale[scale == 0] = 1.0
        coef = nnls(X / scale, y)[0] / scale
        self.coef = coef if coef[1] + coef[2] > 0 else None  # no per-row cost

    def __call__(self, Nx, r):
        if self.coef is None:
            return complexity_cost(Nx, self.Nmu, r)
        a, lin, b, c = self.coef
        r, Nx = np.asarray(r, dtype=float), np.asarray(Nx, dtype=float)
        return a + lin * Nx + b * (Nx + self.Nmu) * r**2 + c * r**3

    def scale(self, w: float, Nx: int, r: int, Nx_new: int, r_new: int) -> float:
        """Measured weight w of an (Nx, r) subdomain rescaled to (Nx_new, r_new)."""
        return float(w * self(Nx_new, r_new) / self(Nx, r))

    def row_share(self, Nx, r) -> float:
        """Share of one grid row in the cost of a subdomain, (dt/dNx) / t."""
        if self.coef is None:
            return float(r**2 / self(Nx, r))
        _, lin, b, _ = self.coef
        return float((lin + b * r**2) / self(Nx, r))

    def coef_list(self) -> list[float] | None:
        """The fitted coefficients for the JSON summary, None = complexity model."""
        return None if self.coef is None else [float(c) for c in self.coef]
