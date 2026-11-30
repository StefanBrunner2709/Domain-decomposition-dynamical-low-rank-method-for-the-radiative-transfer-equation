""" 
More effective cost model of a subdomain, calibrated from measured busy times

t = a + l Nx + b (Nx + Nmu) r^2 + c r^3   (seconds per step)
"""

import numpy as np
from scipy.optimize import nnls

from DLR_rt.src.d1x1.rebalance_split import model_cost


def cost_features(Nx: int, Nmu: int, r_hist) -> np.ndarray:
    """
    [1, Nx, mean (Nx+ Nmu) r^2, mean r^3] over the ranks r_hist of an intervall
    """
    r = np.asarray(r_hist, dtype=float)
    return np.array([1.0, Nx, np.mean((Nx + Nmu) * r**2), np.mean(r**3)])


class CostModel:
    """
    Calibrated cost model. 
    Before there are enough samples it falls back to the plain model
    """

    def __init__(self, Nmu: int, max_samples: int = 2000, min_samples: int = 6):
        self.Nmu, self.max_samples, self.min_samples = Nmu, max_samples, min_samples
        self.X, self.y = [], []
        self.coef = None  # (a, l, b, c) or None = plain model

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
            return model_cost(Nx, self.Nmu, r)
        a, lin, b, c = self.coef
        r, Nx = np.asarray(r, dtype=float), np.asarray(Nx, dtype=float)
        return a + lin * Nx + b * (Nx + self.Nmu) * r**2 + c * r**3

    def row_share(self, Nx, r) -> float:
        """Share of one grid row in the cost of a subdomain, (dt/dNx) / t."""
        if self.coef is None:
            return float(r**2 / self(Nx, r))
        _, lin, b, _ = self.coef
        return float((lin + b * r**2) / self(Nx, r))



if __name__ == "__main__":
    print(cost_features(10, 20, [10,5,5,5]))


