"""Tests for DLR_rt/src/d2x1/problems.py: the same setup as in the original solver."""
import numpy as np
import pytest

from DLR_rt.legacy.grid import Grid_2x1d
from DLR_rt.legacy.initial_condition import (
    setInitialCondition_2x1d_lr,
    setInitialCondition_2x1d_lr_subgrids,
)
from DLR_rt.src.d2x1.problems import HOHLRAUM, LATTICE, LINESOURCE, PROBLEMS

NX = dict(lattice=42, hohlraum=80, linesource=40)
SPLIT = dict(lattice=dict(option_coeff="lattice"),
             hohlraum=dict(option_split="hohlraum"),
             linesource=dict(n_split_x=8, n_split_y=8))
NPHI = 32


def original(name):
    """The subgrids of the original solver as a list of rows."""
    grid = Grid_2x1d(NX[name], NX[name], NPHI, _option_dd="dd")
    return grid.split_grid_into_subgrids(**SPLIT[name])


@pytest.mark.parametrize("name", PROBLEMS)
def test_equals_original_materials(name):
    ref = [g for row in original(name) for g in row]
    for g, r in zip(PROBLEMS[name].grids(NX[name], NX[name], NPHI), ref, strict=True):
        np.testing.assert_allclose(g.X, r.X, atol=1e-14)
        np.testing.assert_allclose(g.Y, r.Y, atol=1e-14)
        assert [1.0, g.c_s, g.c_t] == r.coeff


def test_source_only_in_the_middle_of_the_lattice():
    source = [g.source for g in LATTICE.grids(42, 42, NPHI)]
    assert source[24] == 1.0 and sum(source) == 1.0  # block (3, 3) is 3 * 7 + 3
    assert not any(g.source for p in (HOHLRAUM, LINESOURCE) for g in p.grids(80, 80, 8))


def test_equals_original_hohlraum_inflow():
    """Without phi = 3 pi / 2: it runs along the wall and carries nothing in."""
    r = original("hohlraum")[2][0]
    lr = setInitialCondition_2x1d_lr(
        Grid_2x1d(r.Nx, r.Ny, NPHI, 1, _X=r.X, _Y=r.Y, _option_dd="dd"),
        option_cond="one_inflow_left")
    edge = (lr.U @ lr.S @ lr.V.T)[:: r.Nx]
    along = np.arange(NPHI) == 3 * NPHI // 4
    f = HOHLRAUM.inflow("left", r.Y, r.PHI)
    np.testing.assert_allclose(f[:, ~along], edge[:, ~along], atol=1e-13)
    assert f.shape == (r.Ny, NPHI) and f.sum() == r.Ny * (NPHI // 2 - 1)


def test_no_other_inflow():
    s, PHI = np.linspace(0, 1, 5), np.arange(NPHI) * 2 * np.pi / NPHI
    for problem in PROBLEMS.values():
        for side in ("left", "right", "bottom", "top"):
            f = problem.inflow(side, s, PHI)
            assert f.shape == (5, NPHI)
            assert f.any() == (problem is HOHLRAUM and side == "left")


def test_equals_original_linesource_peak():
    """The original has f = peak / Nphi, here it is f = peak / (2 pi)."""
    rows = original("linesource")
    lrs = setInitialCondition_2x1d_lr_subgrids(rows, option_cond="linesource")
    for g, lr in zip((g for row in rows for g in row), (x for row in lrs for x in row)):
        rho = LINESOURCE.initial(g.X, g.Y[:, None]).ravel()  # x runs fastest
        f = lr.U @ lr.S @ lr.V.T
        np.testing.assert_allclose(f, np.tile(rho[:, None] / NPHI, NPHI), atol=1e-9)
    assert not LATTICE.initial(g.X, g.Y[:, None]).any()


@pytest.mark.parametrize("name, N", [("lattice", 40), ("hohlraum", 30),
                                     ("linesource", 42)])
def test_blocks_have_to_fit(name, N):
    with pytest.raises(AssertionError):
        PROBLEMS[name].grids(N, N, NPHI, min_rank=1)
