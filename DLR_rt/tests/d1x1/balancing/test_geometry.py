"""
Tests for DLR_rt/src/d1x1/balancing/geometry.py: split and merge are exact without
truncation, with drop_tol the error is bounded.
"""
import copy

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing.geometry import merge_domains, split_domain, split_sub
from DLR_rt.src.d1x1.domains import setup
from DLR_rt.tests.d1x1.conftest import glued, orthonormal, run, subs_of

EXACT = 1e-12


def l2(f, grid) -> float:
    return np.sqrt(np.sum(f**2) * grid.dx * grid.dmu)


@pytest.fixture(scope="module")
def state():
    """One subdomain, beam from the left at t = 0.2: rank > 5, f is not trivial."""
    res = run(1, Nx=128, Nmu=32, t_f=0.2)
    lr, grid = res.lrs[0], res.grids[0]
    assert lr.r > 5
    return lr, grid


@pytest.mark.parametrize("m", [10, 32, 64, 65, 118])
def test_split_merge_exact(state, m):
    lr, grid = state
    (la, ga), (lb, gb) = split_domain(lr, grid, m)
    assert np.abs(np.vstack([la.full(), lb.full()]) - lr.full()).max() < EXACT
    assert orthonormal(la, ga) and orthonormal(lb, gb) and la.r == lb.r == lr.r
    assert np.array_equal(ga.X, grid.X[:m]) and np.array_equal(gb.X, grid.X[m:])
    for g in (ga, gb):  # dx = X[1] - X[0]: round-off depends on the position
        assert np.isclose(g.dx, grid.dx, rtol=1e-12)
        assert (g.dmu, g.Nmu, g.coeff, g.min_rank) == \
            (grid.dmu, grid.Nmu, grid.coeff, grid.min_rank)

    lm, gm = merge_domains(la, ga, lb, gb)
    assert np.abs(lm.full() - lr.full()).max() < EXACT
    assert orthonormal(lm, gm) and lm.r == 2 * lr.r
    assert np.array_equal(gm.X, grid.X) and gm.min_rank == grid.min_rank


def test_truncation_bound(state):
    """The dropped part of a child has L2 norm <= drop_tol * sqrt(|domain|)."""
    lr, grid = state
    drop_tol, f = 1e-4, lr.full()
    children = split_domain(lr, grid, 64, drop_tol)
    for (lc, gc), rows in zip(children, (slice(0, 64), slice(64, None))):
        bound = drop_tol * np.sqrt(gc.Nx * gc.Nmu * gc.dx * gc.dmu)
        assert l2(lc.full() - f[rows], gc) <= bound * (1 + 1e-8)
        assert orthonormal(lc, gc) and lc.r <= lr.r
    (la, ga), (lb, gb) = children
    lm, gm = merge_domains(la, ga, lb, gb, drop_tol)
    assert orthonormal(lm, gm) and lm.r <= la.r + lb.r


def test_recursive_split_and_merge(state):
    lr, grid = state
    (a, ga), (b, gb) = split_domain(lr, grid, 64)
    parts = [*split_domain(a, ga, 32), *split_domain(b, gb, 32)]
    f, X = glued(*zip(*parts))
    assert np.abs(f - lr.full()).max() < EXACT and np.array_equal(X, grid.X)
    # the rank doubles per merge, 4 r > Nmu: truncate at round-off
    left = merge_domains(*parts[0], *parts[1], drop_tol=1e-12)
    right = merge_domains(*parts[2], *parts[3], drop_tol=1e-12)
    lm, gm = merge_domains(*left, *right, drop_tol=1e-12)
    assert np.abs(lm.full() - lr.full()).max() < 1e-10
    assert orthonormal(lm, gm) and lm.r == lr.r


def test_bad_input(state):
    lr, grid = state
    (la, ga), (lb, gb) = split_domain(lr, grid)
    with pytest.raises(AssertionError):
        split_domain(lr, grid, 1)
    with pytest.raises(AssertionError):
        split_domain(lr, grid, lr.r - 1)  # child smaller than the rank
    with pytest.raises(AssertionError):
        merge_domains(lb, gb, la, ga)      # wrong order
    a, b = setup(64, 8, 5, 2)              # 5 + 5 > Nmu = 8
    with pytest.raises(AssertionError):
        merge_domains(a.lr, a.grid, b.lr, b.grid)


def test_split_sub(state):
    """The left child keeps rng and timer, the right one gets new ones."""
    lr, grid = state
    (parent,) = subs_of([lr], [grid])
    parent.timer.times["PSI"], parent.busy0 = 2.0, 1.5
    twin = copy.deepcopy(parent)

    left, right = split_sub(parent, 50)
    assert np.abs(np.vstack([left.lr.full(), right.lr.full()]) - lr.full()).max() \
        < EXACT
    assert (left.Nx, right.Nx) == (50, 78)
    for child in (left, right):  # one entry per time, the last one its own rank
        assert child.rank_hist == [5, 5, child.r]
    assert left.rng is parent.rng and left.timer is parent.timer and left.busy0 == 1.5
    assert right.rng is not parent.rng and right.timer.times == {} and right.busy0 == 0
    # the new generator is deterministic, it moves with its subdomain
    left2, right2 = split_sub(twin, 50)
    assert np.array_equal(right.rng.random(5), right2.rng.random(5))
    assert np.array_equal(left.rng.random(5), left2.rng.random(5))
    assert not np.array_equal(left.rng.random(5), right.rng.random(5))
