"""Tests for DLR_rt/src/d1x1/grid.py: Grid and subgrids."""
import numpy as np
import pytest

from DLR_rt.src.d1x1.grid import Grid, subgrids


def full_X(Nx: int) -> np.ndarray:
    """Points of the full grid: k / (Nx + 1), k = 1..Nx, without 0 and 1."""
    return np.linspace(0.0, 1.0, Nx + 1, endpoint=False)[1:]


### Grid

def test_grid_attributes():
    g = Grid(full_X(8), Nmu=4, coeff=2.0, min_rank=3)
    assert g.Nx == 8 and g.dx == g.X[1] - g.X[0]
    np.testing.assert_allclose(g.MU, [-1.0, -1 / 3, 1 / 3, 1.0], rtol=0, atol=1e-15)
    assert g.dmu == 0.5 and g.coeff == 2.0 and g.min_rank == 3


@pytest.mark.parametrize("Nmu", [2, 8, 64])
def test_mu_weights_sum_to_two(Nmu):
    """dmu = 2/Nmu, so the weights sum to 2 = int_{-1}^{1} dmu (not 2/(Nmu - 1))."""
    g = Grid(full_X(16), Nmu, min_rank=1)
    assert np.isclose(g.dmu * g.Nmu, 2.0, rtol=0, atol=1e-14)
    assert g.MU[0] == -1.0 and g.MU[-1] == 1.0
    assert np.all(g.MU[: Nmu // 2] < 0) and np.all(g.MU[Nmu // 2:] > 0)


def test_discrete_scattering_conserves_mass():
    """
    Test if the discrete scattering operator L = 0.5 * dmu * ones @ ones.T - I conserves mass 
    """
    g = Grid(full_X(16), 16)
    ones = np.ones(g.Nmu)
    L = 0.5 * g.dmu * np.outer(ones, ones) - np.eye(g.Nmu)
    np.testing.assert_allclose(L @ ones, 0.0, atol=1e-14)
    np.testing.assert_allclose(ones @ L * g.dmu, 0.0, atol=1e-14)
    eig = np.linalg.eigvalsh(L)
    assert eig.max() <= 1e-14 and np.isclose(eig.min(), -1.0)


@pytest.mark.parametrize("X, Nmu, min_rank", [
    (full_X(1), 16, 5),   # fewer than 2 points, dx undefined
    (full_X(8), 15, 5),   # odd Nmu: the halves mu < 0 / mu > 0 do not exist
    (full_X(8), 16, 0),   # min_rank below 1
    (full_X(8), 16, 17),  # min_rank above Nmu
])
def test_invalid_grid(X, Nmu, min_rank):
    with pytest.raises(AssertionError):
        Grid(X, Nmu, min_rank=min_rank)


### subgrids

@pytest.mark.parametrize("Nx, n", [(256, 1), (256, 4), (100, 3), (10, 5), (2049, 16)])
def test_subgrids_cover_full_grid(Nx, n):
    """
    Glued together they give exactly the full grid, the first Nx % n are longer.
    """
    grids = subgrids(Nx, 16, n)
    assert np.array_equal(np.concatenate([g.X for g in grids]), full_X(Nx))
    assert [g.Nx for g in grids] == [Nx // n + (i < Nx % n) for i in range(n)]
    assert all(np.isclose(g.dx, 1 / (Nx + 1), rtol=1e-12) for g in grids)


def test_subgrids_sizes_coeffs_min_rank():
    """ 
    Test that the sizes, coeffs and min_rank are correctly set in the subgrids.
    """
    grids = subgrids(64, 16, 3, sizes=[40, 4, 20], coeffs=[1.0, 2.0, 0.5], min_rank=2)
    assert [g.Nx for g in grids] == [40, 4, 20]
    assert np.array_equal(np.concatenate([g.X for g in grids]), full_X(64))
    assert [g.coeff for g in grids] == [1.0, 2.0, 0.5]
    assert all(g.min_rank == 2 and g.Nmu == 16 for g in grids)


@pytest.mark.parametrize("mine", [slice(0, 1), slice(2, 5), slice(7, 8)])
def test_mine_equals_slice_of_all(mine):
    """
    One MPI rank builds only its own subgrids, bit-identical to the full split.
    """
    kw = dict(sizes=[10, 20, 30, 40, 50, 60, 70, 76], coeffs=list(range(1, 9)))
    all_grids = subgrids(356, 16, 8, **kw)
    for a, b in zip(subgrids(356, 16, 8, mine=mine, **kw), all_grids[mine],
                    strict=True):
        assert np.array_equal(a.X, b.X) and a.dx == b.dx and a.coeff == b.coeff


@pytest.mark.parametrize("kw", [
    dict(Nx=6, n=4),                                 # fewer than 2 points each
    dict(Nx=64, n=3, sizes=[32, 32]),                # wrong length
    dict(Nx=64, n=3, sizes=[30, 30, 3]),             # wrong sum
    dict(Nx=64, n=3, sizes=[62, 1, 1]),              # subgrid with 1 point
    dict(Nx=64, n=2, coeffs=[1.0, 2.0, 3.0]),        # wrong number of coeffs
])
def test_invalid_subgrids(kw):
    with pytest.raises(AssertionError):
        subgrids(Nmu=16, **kw)
