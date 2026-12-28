"""Tests for DLR_rt/src/d2x1/grid.py: Grid and subgrids."""
import numpy as np
import pytest

from DLR_rt.legacy.grid import Grid_2x1d
from DLR_rt.src.d2x1.grid import Grid, subgrids

X = (np.arange(8) + 0.5) / 8


### Grid

def test_grid_attributes():
    g = Grid(X, X[:4], 16, c_s=0.0, c_t=10.0, source=1.0, min_rank=3)
    assert (g.Nx, g.Ny, g.dx, g.dy) == (8, 4, 0.125, 0.125)
    assert (g.c_s, g.c_t, g.source, g.min_rank) == (0.0, 10.0, 1.0, 3)


@pytest.mark.parametrize("Nphi", [4, 32, 200])
def test_phi_quadrature(Nphi):
    """The weights integrate 1, cos, sin and cos^2 over [0, 2 pi] exactly."""
    g = Grid(X, X, Nphi, min_rank=1)
    integrals = [np.sum(f) * g.dphi for f in (np.ones(Nphi), np.cos(g.PHI),
                                              np.sin(g.PHI), np.cos(g.PHI) ** 2)]
    np.testing.assert_allclose(integrals, [2 * np.pi, 0, 0, np.pi], atol=1e-13)


@pytest.mark.parametrize("X, Y, Nphi, min_rank", [
    (X[:1], X, 16, 5),      # fewer than 2 points, dx undefined
    (X, X[:1], 16, 5),
    (X, X, 18, 5),          # quadrants of different size
    (X, X, 16, 0),
    (X, X, 16, 17),         # min_rank above Nphi
    (X[:2], X[:2], 16, 5),  # min_rank above Nx * Ny
])
def test_invalid_grid(X, Y, Nphi, min_rank):
    with pytest.raises(AssertionError):
        Grid(X, Y, Nphi, min_rank=min_rank)


### subgrids

@pytest.mark.parametrize("kw, shapes", [
    (dict(nx=3), [(4, 10), (3, 10), (3, 10)]),          # only x, even
    (dict(ny=2), [(10, 5), (10, 5)]),                   # only y, even
    (dict(nx=2, sizes_x=[2, 8]), [(2, 10), (8, 10)]),   # only x, own sizes
    (dict(nx=2, ny=2, sizes_y=[3, 7]), [(5, 3), (5, 3), (5, 7), (5, 7)]),
])
def test_split_in_x_and_y(kw, shapes):
    assert [(g.Nx, g.Ny) for g in subgrids(10, 10, 16, **kw)] == shapes


@pytest.mark.parametrize("kw", [
    dict(nx=6),                       # fewer than 2 points each
    dict(nx=3, sizes_x=[5, 5]),       # wrong length
    dict(ny=2, sizes_y=[5, 4]),       # wrong sum
    dict(nx=2, c_t=[1.0, 2.0, 3.0]),  # wrong number of coefficients
])
def test_invalid_subgrids(kw):
    with pytest.raises((AssertionError, ValueError)):
        subgrids(10, 10, 16, **kw)


HOHLRAUM = [4, 16, 40, 16, 4]


@pytest.mark.parametrize("N, n, sizes, old", [
    (42, 7, None, dict(option_coeff="lattice")),
    (80, 5, HOHLRAUM, dict(option_split="hohlraum")),
    (40, 8, None, dict(n_split_x=8, n_split_y=8)),
], ids=["lattice", "hohlraum", "linesource"])
def test_equals_original_grid(N, n, sizes, old):
    """The same points and order as the subgrids of the original solver."""
    ref = Grid_2x1d(N, N, 32, _option_dd="dd").split_grid_into_subgrids(**old)
    ref = [g for row in ref for g in row]
    c_s, c_t = (np.reshape([g.coeff[k] for g in ref], (n, n)) for k in (1, 2))
    new = subgrids(N, N, 32, n, n, sizes, sizes, c_s, c_t)
    for g, r in zip(new, ref, strict=True):
        for a in ("X", "Y", "PHI", "dx", "dy", "dphi"):
            np.testing.assert_allclose(getattr(g, a), getattr(r, a), atol=1e-14)
        assert [1.0, g.c_s, g.c_t] == r.coeff


def test_order_and_mine():
    """x runs fastest, one MPI rank builds only its own part of the chain."""
    source = np.arange(6).reshape(2, 3)
    grids = subgrids(12, 10, 16, nx=3, ny=2, source=source)
    assert [g.source for g in grids] == [0, 1, 2, 3, 4, 5]
    assert grids[1].X[0] > grids[0].X[-1] and grids[3].Y[0] > grids[0].Y[-1]
    mine = subgrids(12, 10, 16, nx=3, ny=2, source=source, mine=slice(2, 5))
    for a, b in zip(mine, grids[2:5], strict=True):
        assert np.array_equal(a.X, b.X) and np.array_equal(a.Y, b.Y)
        assert a.source == b.source


###### Test every function against the original counterpart in (DLR_rt/legacy/grid.py)

def assert_same(new, old):
    """The same points, spacings and number of points."""
    for a in ("X", "Y", "PHI", "dx", "dy", "dphi"):
        np.testing.assert_allclose(getattr(new, a), getattr(old, a), atol=1e-14)
    assert (new.Nx, new.Ny, new.Nphi) == (old.Nx, old.Ny, old.Nphi)


def legacy_grid(Nx, Ny):
    return Grid_2x1d(Nx, Ny, 32, _option_dd="dd")


def test_legacy_Grid():
    """Grid = Grid_2x1d, from the same points X and Y."""
    old = legacy_grid(20, 12)
    assert_same(Grid(old.X, old.Y, 32), old)


def test_legacy_one_domain():
    """subgrids without splitting = the full Grid_2x1d."""
    assert_same(subgrids(20, 12, 32)[0], legacy_grid(20, 12))


def test_legacy_split_x():
    """subgrids(nx=2) = Grid_2x1d.split_x: left, right."""
    for new, old in zip(subgrids(20, 12, 32, nx=2), legacy_grid(20, 12).split_x(),
                        strict=True):
        assert_same(new, old)


def test_legacy_split_y():
    """subgrids(ny=2) = Grid_2x1d.split_y: bottom, top."""
    for new, old in zip(subgrids(20, 12, 32, ny=2), legacy_grid(20, 12).split_y(),
                        strict=True):
        assert_same(new, old)


HOHLRAUM = [4, 16, 40, 16, 4]


@pytest.mark.parametrize("N, n, sizes, option", [
    (42, 7, None, dict(option_coeff="lattice")),
    (80, 5, HOHLRAUM, dict(option_split="hohlraum")),
    (40, 8, None, dict(n_split_x=8, n_split_y=8)),
], ids=["lattice", "hohlraum", "linesource"])
def test_legacy_split_grid_into_subgrids(N, n, sizes, option):
    """subgrids(nx, ny) = Grid_2x1d.split_grid_into_subgrids, also the coefficients."""
    rows = legacy_grid(N, N).split_grid_into_subgrids(**option)
    c_s = [[g.coeff[1] for g in row] for row in rows]
    c_t = [[g.coeff[2] for g in row] for row in rows]
    new = subgrids(N, N, 32, n, n, sizes, sizes, c_s, c_t)
    old = [g for row in rows for g in row]  # row by row from the bottom left
    for g, r in zip(new, old, strict=True):
        assert_same(g, r)
        assert [1.0, g.c_s, g.c_t] == r.coeff

