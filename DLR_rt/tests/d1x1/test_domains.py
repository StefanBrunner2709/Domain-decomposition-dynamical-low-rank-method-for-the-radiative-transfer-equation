"""Tests for DLR_rt/src/d1x1/domains.py: Timer, Subdomain, initial_lr and setup."""
import numpy as np
import pytest

from DLR_rt.src.d1x1 import domains
from DLR_rt.src.d1x1.balancing.partition import even_bounds, slice_of
from DLR_rt.src.d1x1.domains import Subdomain, Timer, initial_lr, setup
from DLR_rt.tests.d1x1.conftest import orthonormal


def same(a: Subdomain, b: Subdomain) -> bool:
    """Bit-identical grid, LR and generator state."""
    return (np.array_equal(a.grid.X, b.grid.X) and a.grid.coeff == b.grid.coeff
            and all(np.array_equal(x, y) for x, y in
                    ((a.lr.U, b.lr.U), (a.lr.S, b.lr.S), (a.lr.V, b.lr.V)))
            and a.rng.bit_generator.state == b.rng.bit_generator.state)


### Timer and Subdomain

def test_timer_sums_phases(monkeypatch):
    """Seconds per phase are summed, also when the block raises."""
    monkeypatch.setattr(domains, "perf_counter", iter([0, 1, 1, 3, 3, 7, 7, 8]).__next__)
    timer = Timer()
    for phase in ("PSI", "F_b", "PSI"):
        with timer(phase):
            pass
    with pytest.raises(ValueError), timer("F_b"):
        raise ValueError
    assert timer.times == {"PSI": 5, "F_b": 3} and timer.total == 8


def test_subdomain_defaults_not_shared():
    """Every subdomain has its own timer and rank history."""
    a, b = setup(64, 16, 5, 2)
    a.timer.times["PSI"] = 1.0
    a.rank_hist.append(6)
    assert b.timer.times == {} and b.rank_hist == [5]
    assert (a.Nx, a.r) == (a.grid.Nx, a.lr.r) == (32, 5)


### initial_lr

@pytest.mark.parametrize("r", [1, 5, 16])
def test_initial_lr_is_zero_with_orthonormal_bases(r):
    grid = setup(64, 16, 5, 1)[0].grid
    lr = initial_lr(grid, r, np.random.default_rng(0))
    assert lr.U.shape == (64, r) and lr.V.shape == (16, r) and lr.r == r
    assert not lr.full().any() and orthonormal(lr, grid)


### setup

def test_setup_layout():
    subs = setup(256, 16, 8, 4, sizes=[40, 8, 8, 200], coeffs=[1, 2, 2, 1], min_rank=5)
    assert [s.Nx for s in subs] == [40, 8, 8, 200]
    assert [s.grid.coeff for s in subs] == [1, 2, 2, 1]
    assert all(s.r == 8 and s.rank_hist == [8] and s.grid.min_rank == 5 for s in subs)
    assert all(s.grid.min_rank == 8 for s in setup(256, 16, 8, 4))  # default r0


def test_setup_generators():
    """
    Subdomain i depends only on (seed, i): (seed, i, 1) for the initial condition,
    (seed, i) for add_basis, untouched by the setup.
    """
    seed = 3
    for i, s in enumerate(setup(64, 16, 5, 4, seed=seed)):
        ic = initial_lr(s.grid, 5, np.random.default_rng([seed, i, 1]))
        assert np.array_equal(s.lr.U, ic.U) and np.array_equal(s.lr.V, ic.V)
        assert s.rng.bit_generator.state == \
            np.random.default_rng([seed, i]).bit_generator.state
    a, b = setup(64, 16, 5, 2, seed=0), setup(64, 16, 5, 2, seed=1)
    assert not np.array_equal(a[0].lr.U, b[0].lr.U)


@pytest.mark.parametrize("p", [1, 2, 3, 8])
def test_setup_mine_equals_slice_of_all(p):
    """Every MPI rank builds only its own subdomains, bit-identical to the full setup."""
    kw = dict(seed=4, sizes=[16, 48, 32, 32, 40, 24, 32, 32], coeffs=list(range(1, 9)))
    everything = setup(256, 16, 5, 8, **kw)
    bounds = even_bounds(8, p)
    for rank in range(p):
        mine = slice_of(bounds, rank)
        part = setup(256, 16, 5, 8, mine=mine, **kw)
        assert len(part) == bounds[rank + 1] - bounds[rank]
        assert all(same(a, b) for a, b in zip(everything[mine], part, strict=True))
