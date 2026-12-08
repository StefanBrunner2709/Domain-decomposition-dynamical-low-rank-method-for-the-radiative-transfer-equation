"""
Tests for DLR_rt/src/d1x1/balancing/geometry.py.

split_domain / merge_domains are exact without truncation and keep the
orthonormality; with drop_tol the error is bounded. split_sub keeps rng, timer and
rank history consistent.
"""
import copy

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from DLR_rt.src.d1x1.balancing.geometry import (  # noqa: E402
    merge_domains,
    split_domain,
    split_sub,
)
from DLR_rt.src.d1x1.domains import setup_domains  # noqa: E402
from DLR_rt.tests.balancing_helpers import (  # noqa: E402
    EXACT,
    glued,
    l2,
    orthonormal,
    run_serial,
    subs_of,
)


@pytest.fixture(scope="module")
def state():
    """One subdomain, beam from the left at t = 0.2: rank > 5, f is not trivial."""
    res = run_serial(128, 1, 0.2)
    lr, grid = res.lrs[0], res.grids[0]
    assert lr.r > 5
    return lr, grid


def test_split_merge_exact(state):
    lr, grid = state
    f = lr.full()
    lo = max(2, lr.r)
    for m in (lo, 32, 64, 65, grid.Nx - lo):
        (la, ga), (lb, gb) = split_domain(lr, grid, m)
        assert np.abs(np.vstack([la.full(), lb.full()]) - f).max() < EXACT
        assert orthonormal(la, ga) and orthonormal(lb, gb)
        assert la.r == lb.r == lr.r
        assert np.array_equal(ga.X, grid.X[:m]) and np.array_equal(gb.X, grid.X[m:])
        for g in (ga, gb):
            assert np.isclose(g.dx, grid.dx) and np.isclose(g.dmu, grid.dmu)
            assert g.Nmu == grid.Nmu and g.coeff == grid.coeff
            assert g.min_rank == grid.min_rank == 5  # the floor, not the rank > 5

        lm, gm = merge_domains(la, ga, lb, gb)
        assert np.abs(lm.full() - f).max() < EXACT
        assert orthonormal(lm, gm) and lm.r == 2 * lr.r
        assert gm.min_rank == 5
        assert np.array_equal(gm.X, grid.X) and gm.Nx == grid.Nx


def test_split_truncation_bound(state):
    """The dropped part of a child has L2 norm <= drop_tol * sqrt(|domain|)."""
    lr, grid = state
    f = lr.full()
    drop_tol = 1e-4
    children = split_domain(lr, grid, 64, drop_tol)
    for (lc, gc), rows in zip(children, (slice(0, 64), slice(64, None))):
        bound = drop_tol * np.sqrt(gc.Nx * gc.Nmu * gc.dx * gc.dmu)
        assert l2(lc.full() - f[rows], gc) <= bound * (1 + 1e-8)
        assert orthonormal(lc, gc) and gc.r == lc.r <= lr.r
    (la, ga), (lb, gb) = children
    lm, gm = merge_domains(la, ga, lb, gb, drop_tol)
    assert orthonormal(lm, gm) and gm.r == lm.r <= la.r + lb.r


def test_recursive_split_and_merge(state):
    lr, grid = state
    (a, ga), (b, gb) = split_domain(lr, grid, 64)
    parts = [*split_domain(a, ga, 32), *split_domain(b, gb, 32)]
    f, X = glued(*zip(*parts))
    assert np.abs(f - lr.full()).max() < EXACT and np.array_equal(X, grid.X)
    # without truncation the rank doubles per merge, 4 r > Nmu: truncate at 1e-12
    lm, gm = merge_domains(*merge_domains(*parts[0], *parts[1], drop_tol=1e-12),
                           *merge_domains(*parts[2], *parts[3], drop_tol=1e-12),
                           drop_tol=1e-12)
    assert np.abs(lm.full() - lr.full()).max() < 1e-10 and orthonormal(lm, gm)
    assert lm.r == lr.r


def test_bad_input_is_rejected(state):
    lr, grid = state
    (la, ga), (lb, gb) = split_domain(lr, grid)
    with pytest.raises(AssertionError):
        split_domain(lr, grid, 1)
    with pytest.raises(AssertionError):
        split_domain(lr, grid, lr.r - 1)            # child smaller than the rank
    with pytest.raises(AssertionError):
        merge_domains(lb, gb, la, ga)                # wrong order
    grids, lrs, _ = setup_domains(64, 8, 5, 2)       # 5 + 5 > Nmu = 8
    with pytest.raises(AssertionError):
        merge_domains(lrs[0], grids[0], lrs[1], grids[1])


def test_split_sub(state):
    lr, grid = state
    (parent,) = subs_of([lr], [grid])
    parent.timer.times["PSI"] = 2.0
    parent.busy0 = 1.5
    twin = copy.deepcopy(parent)

    left, right = split_sub(parent, 50)
    assert np.abs(np.vstack([left.lr.full(), right.lr.full()]) - lr.full()).max() \
        < EXACT
    assert (left.Nx, right.Nx) == (50, 78)
    # history: same length (one entry per time), the last entry is the own rank
    for child in (left, right):
        assert child.rank_hist[:-1] == [5, 5] and child.rank_hist[-1] == child.r
    # the left child keeps rng and timer, the right one gets new ones
    assert left.rng is parent.rng and left.timer is parent.timer
    assert left.busy0 == 1.5
    assert right.rng is not parent.rng and right.timer.times == {}
    assert right.busy0 == 0.0 and right.busy == 0.0

    # the new generator is deterministic (it moves with the subdomain like every rng)
    left2, right2 = split_sub(twin, 50)
    assert np.array_equal(right.rng.random(5), right2.rng.random(5))
    assert np.array_equal(left.rng.random(5), left2.rng.random(5))
    assert not np.array_equal(left.rng.random(5), right.rng.random(5))
