"""Tests for DLR_rt/src/d2x1/solver.py: start values, neighbours and whole runs."""
from pathlib import Path

import numpy as np
import pytest

from DLR_rt.src.d2x1.grid import subgrids
from DLR_rt.src.d2x1.problems import LINESOURCE, PROBLEMS, left_inflow
from DLR_rt.src.d2x1.solver import Result, edges, initial_lr, integrate, neighbour

REFERENCE = Path(__file__).parents[1] / "legacy" / "data" / "reference_2x1d.npz"


def error(f, ref):
    return np.linalg.norm(f - ref) / np.linalg.norm(ref)


def start(grids, rho):
    return {k: initial_lr(g, rho, np.random.default_rng(k))
            for k, g in enumerate(grids)}


def rho_xy(x, y):
    return 1.0 + x + 10.0 * y


GRIDS = subgrids(12, 9, 8, nx=3, ny=2, sizes_x=[3, 5, 4], sizes_y=[4, 5], min_rank=3)


def test_initial_lr():
    """f = rho / (2 pi) in every subdomain, glued together in the right order."""
    lrs = start(GRIDS, rho_xy)
    x, y = (np.arange(12) + 0.5) / 12, (np.arange(9) + 0.5) / 9
    res = Result(GRIDS, lrs, 3, [0.0], {})
    ref = rho_xy(x, y[:, None])
    np.testing.assert_allclose(res.rho(), ref, atol=1e-12)
    np.testing.assert_allclose(res.f(), np.repeat(ref[..., None], 8, 2) / (2 * np.pi),
                               atol=1e-12)
    for lr, g in zip(lrs.values(), GRIDS):
        I = np.eye(g.min_rank)
        np.testing.assert_allclose(lr.U.T @ lr.U * g.dx * g.dy, I, atol=1e-12)
        np.testing.assert_allclose(lr.V.T @ lr.V * g.dphi, I, atol=1e-12)


def test_neighbour():
    """3 columns, 2 rows. No step from the end of a row to the start of the next one."""
    sides = ("left", "right", "bottom", "top")
    assert [neighbour(2, s, 3, 2) for s in sides] == [1, None, None, 5]
    assert [neighbour(3, s, 3, 2) for s in sides] == [None, 4, 0, None]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_edges(axis):
    """The points just outside of every subdomain, at the domain border the inflow."""
    h = 1 / 12 if axis == "x" else 1 / 9
    pairs = edges(start(GRIDS, rho_xy), GRIDS, 3, left_inflow, axis)
    for g, pair in zip(GRIDS, pairs.values(), strict=True):
        s, ends = (g.Y, g.X[[0, -1]]) if axis == "x" else (g.X, g.Y[[0, -1]])
        sides = ("left", "right") if axis == "x" else ("bottom", "top")
        for e, side, pos in zip(pair, sides, (ends[0] - h, ends[1] + h)):
            if 0 < pos < 1:
                rho = rho_xy(pos, s) if axis == "x" else rho_xy(s, pos)
                ref = np.repeat(rho[:, None], 8, axis=1) / (2 * np.pi)
            else:
                ref = left_inflow(side, s, g.PHI)
            np.testing.assert_allclose(e.K @ e.V.T, ref, atol=1e-12)


def one_domain(N, Nphi, dt, n_steps):
    """Linesource without low rank and subdomains: upwind in x, in y, collision."""
    s, PHI = (np.arange(N) + 0.5) / N, np.arange(Nphi) * 2 * np.pi / Nphi
    f = np.repeat(LINESOURCE.initial(s, s[:, None])[..., None], Nphi, 2) / (2 * np.pi)
    for _ in range(n_steps):
        for axis, speed in ((1, np.cos(PHI)), (0, np.sin(PHI))):
            pad = [(1, 1) if a == axis else (0, 0) for a in range(3)]
            df = np.diff(np.pad(f, pad), axis=axis) * N  # inflow 0
            minus, plus = np.split(np.take(df, [*range(N), *range(1, N + 1)], axis), 2,
                                   axis)
            f = f - dt * speed * np.where(speed > 0, minus, plus)
        mean = f.mean(axis=2, keepdims=True)  # c_s = c_t = 1: rho stays
        f = mean + (f - mean) * np.exp(-dt)
    return f


def test_new_edges_equal_one_domain():
    """Full rank and "new": the domain decomposition does not change the result."""
    N, dt = 40, 0.5 / 40
    ref = one_domain(N, 8, dt, 8)
    grids = LINESOURCE.grids(N, N, 8, min_rank=8)
    new, old = (integrate(LINESOURCE, grids, 8 * dt, dt, 1e-14, y_edges, progress=False)
                for y_edges in ("new", "old"))
    assert error(new.f(), ref) < 1e-8  # RK4 against exp
    assert error(old.f(), ref) > 1e-2


def test_last_step_ends_at_t_f():
    grids = LINESOURCE.grids(16, 16, 8, min_rank=3)
    res = integrate(LINESOURCE, grids, 0.1, 0.03, progress=False)
    np.testing.assert_allclose(res.time, [0, 0.03, 0.06, 0.09, 0.1])
    assert np.shape(list(res.ranks.values())) == (64, 5)


@pytest.mark.slow
@pytest.mark.parametrize("name, N, limit", [
    ("lattice", 42, 1e-2), ("hohlraum", 80, 1e-2), ("linesource", 40, 1e-1)])
def test_legacy_reference(name, N, limit):
    """
    "old" = the original solver up to its round-off sensitivity, for the linesource a
    few percent: there scaling the input of the original already changes f by 2 %.
    """
    scale = 32 / (2 * np.pi) if name == "linesource" else 1.0  # f = peak / Nphi there
    ref = np.load(REFERENCE)[f"{name}_dd/f"].reshape(N, N, 32) * scale
    problem = PROBLEMS[name]
    res = integrate(problem, problem.grids(N, N, 32), 0.3, 0.5 / N, 1e-8 * scale, "old",
                    progress=False)
    assert error(res.f(), ref) < limit
