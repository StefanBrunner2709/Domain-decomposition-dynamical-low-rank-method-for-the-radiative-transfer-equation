"""Tests for DLR_rt/src/d2x1/lr.py: edges, add_basis and drop_basis."""
import copy

import numpy as np
import pytest

from DLR_rt.legacy import lr as original
from DLR_rt.src.d2x1.grid import subgrids
from DLR_rt.src.d2x1.lr import LR, Edge, add_basis, drop_basis, edge

TOL = 1e-4
OPTION = {"x": "left_right", "y": "top_bottom"}


def state(r=6, seed=0, Nphi=32, sizes_x=(8, 5, 7), min_rank=1):
    """The middle one of three subdomains and its neighbours, S = 1 ... 1e-5."""
    grids = subgrids(20, 10, Nphi, 3, 1, sizes_x=list(sizes_x), min_rank=min_rank)
    rng = np.random.default_rng(seed)

    def random_lr(g, r):
        U = np.linalg.qr(rng.random((g.Nx * g.Ny, r)))[0] / np.sqrt(g.dx * g.dy)
        V = np.linalg.qr(rng.random((Nphi, r)))[0] / np.sqrt(g.dphi)
        return LR(U, np.diag(np.logspace(0, -5, r)), V)

    lrs = [random_lr(g, k) for g, k in zip(grids, (4, r, 5))]
    return grids[1], lrs[1], (lrs[0], grids[0]), (lrs[2], grids[2])


def orthonormal(lr, grid) -> bool:
    I = np.eye(lr.r)
    return (np.allclose(lr.U.T @ lr.U * grid.dx * grid.dy, I, atol=1e-10)
            and np.allclose(lr.V.T @ lr.V * grid.dphi, I, atol=1e-10))


def test_edge():
    """The edges are the outer points of f, x runs fastest."""
    grid, lr, _, _ = state()
    f = lr.full().reshape(grid.Ny, grid.Nx, grid.Nphi)
    for side, ref in (("left", f[:, 0]), ("right", f[:, -1]),
                      ("bottom", f[0]), ("top", f[-1])):
        e = edge(lr, grid, side)
        np.testing.assert_allclose(e.K @ e.V.T, ref, atol=1e-12)
        assert e.h == (grid.dy if side in ("left", "right") else grid.dx)


@pytest.mark.parametrize("sweep", ["x", "y"])
@pytest.mark.parametrize("seed", range(3))
def test_add_basis_equals_original(sweep, seed):
    grid, lr, (lr_1, g_1), (lr_2, g_2) = state(seed=seed)
    if sweep == "x":
        edges = edge(lr_1, g_1, "right"), edge(lr_2, g_2, "left")
    else:  # original: lr_1 is above, lr_2 is below
        edges = edge(lr_1, g_1, "bottom"), edge(lr_2, g_2, "top")
    new = add_basis(lr, grid, *edges, TOL, np.random.default_rng(1))
    g = copy.copy(grid)
    g.r = lr.r
    old, _ = original.add_basis_functions_v2(
        original.LR(lr.U, lr.S, lr.V), g, TOL, lr_1, lr_2, OPTION[sweep],
        grid_1=g_1, grid_2=g_2, rng=np.random.default_rng(1))
    assert lr.r < new.r == g.r
    for a in "USV":
        np.testing.assert_allclose(getattr(new, a), getattr(old, a), atol=1e-10)


def test_add_basis_contains_f_and_edges():
    """f and the edges are in the new basis up to the tolerance."""
    grid, lr, (lr_1, g_1), (lr_2, g_2) = state()
    edges = edge(lr_1, g_1, "right"), edge(lr_2, g_2, "left")
    new = add_basis(lr, grid, *edges, TOL, np.random.default_rng(1))
    assert orthonormal(new, grid) and np.array_equal(new.U[:, :lr.r], lr.U)
    thr = TOL * np.sqrt(grid.Nx * grid.Ny * grid.Nphi * grid.dx * grid.dy * grid.dphi)
    w = grid.dx * grid.dy * grid.dphi
    assert np.linalg.norm(new.full() - lr.full()) * np.sqrt(w) < thr
    for e in edges:
        f = e.K @ e.V.T
        rest = f - f @ new.V @ new.V.T * grid.dphi
        assert np.linalg.norm(rest) * np.sqrt(e.h * grid.dphi) < thr


def test_add_basis_dark_edges():
    """Nothing comes in: the rank and f stay the same."""
    grid, lr, _, _ = state()
    dark = Edge(np.zeros((grid.Ny, 1)), np.ones((grid.Nphi, 1)), grid.dy)
    new = add_basis(lr, grid, dark, dark, TOL, np.random.default_rng(1))
    assert new.r == lr.r and orthonormal(new, grid)
    np.testing.assert_allclose(new.full(), lr.full(), atol=1e-12)


@pytest.mark.parametrize("Nphi, sizes_x", [(8, (8, 5, 7)), (32, (9, 2, 9))])
def test_add_basis_largest_rank(Nphi, sizes_x):
    """The rank stays <= Nphi (8) and <= Nx * Ny (2 * 10)."""
    grid, lr, (lr_1, g_1), (lr_2, g_2) = state(8 if Nphi == 8 else 18, 0, Nphi, sizes_x)
    edges = edge(lr_1, g_1, "right"), edge(lr_2, g_2, "left")
    new = add_basis(lr, grid, *edges, 1e-14, np.random.default_rng(1))
    assert new.r == min(Nphi, grid.Nx * grid.Ny) and orthonormal(new, grid)


@pytest.mark.parametrize("min_rank", [1, 5])
@pytest.mark.parametrize("tol", [1e-1, 1e-3, 1e-12])
def test_drop_basis_equals_original(tol, min_rank):
    grid, lr, _, _ = state(min_rank=min_rank)
    new, g = drop_basis(lr, grid, tol), copy.copy(grid)
    old, _ = original.drop_basis_functions(original.LR(lr.U, lr.S, lr.V), g, tol,
                                           min_rank, dimensions="2x1d")
    assert min_rank <= new.r == g.r <= lr.r and orthonormal(new, grid)
    np.testing.assert_allclose(new.full(), old.U @ old.S @ old.V.T, atol=1e-10)


def test_drop_basis_zero():
    """f = 0 keeps min_rank orthonormal columns."""
    grid, lr, _, _ = state(min_rank=3)
    new = drop_basis(LR(lr.U, 0 * lr.S, lr.V), grid, TOL)
    assert new.r == 3 and orthonormal(new, grid) and not new.full().any()


def equal(new, old):
    np.testing.assert_allclose(new, old, rtol=0, atol=1e-10)


def legacy_input(lr, grid):
    """Copies for the original: it changes lr and keeps the rank in the grid."""
    grid = copy.copy(grid)
    grid.r = lr.r
    return original.LR(lr.U, lr.S, lr.V), grid


def test_legacy_edge_x():
    """The edges in x = the inflow part of computeF_b_2x1d_X."""
    grid, lr, (lr_l, grid_l), (lr_r, grid_r) = state()
    F_b = original.computeF_b_2x1d_X(lr.full(), grid, lr_l.full(), lr_r.full(),
                                     grid_left=grid_l, grid_right=grid_r)
    left, right = edge(lr_l, grid_l, "right"), edge(lr_r, grid_r, "left")
    to_right, to_left = np.cos(grid.PHI) > 1e-9, np.cos(grid.PHI) < -1e-9
    equal((left.K @ left.V.T)[:, to_right], F_b[:grid.Ny, to_right])
    equal((right.K @ right.V.T)[:, to_left], F_b[grid.Ny:, to_left])


def test_legacy_edge_y():
    """The edges in y = the inflow part of computeF_b_2x1d_Y."""
    grid, lr, _, _ = state()
    lr_below, lr_above = state(seed=1)[1], state(seed=2)[1]  # on the same grid
    F_b = original.computeF_b_2x1d_Y(lr.full(), grid, lr_below.full(), lr_above.full(),
                                     grid_bottom=grid, grid_top=grid)
    below, above = edge(lr_below, grid, "top"), edge(lr_above, grid, "bottom")
    up, down = np.sin(grid.PHI) > 1e-9, np.sin(grid.PHI) < -1e-9
    equal((below.K @ below.V.T)[:, up], F_b[:grid.Nx, up])
    equal((above.K @ above.V.T)[:, down], F_b[grid.Nx:, down])


def test_legacy_orthonormal_new_columns():
    """_orthonormal_new_columns = the function of the same name."""
    grid, lr, _, _ = state()
    X, w = np.random.default_rng(1).random((len(lr.U), 3)), grid.dx * grid.dy
    equal(_orthonormal_new_columns(lr.U, X, w),
          original._orthonormal_new_columns(lr.U, X, w))


@pytest.mark.parametrize("tol", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("sweep", ["x", "y"])
def test_legacy_add_basis(sweep, tol):
    """add_basis = add_basis_functions_v2, with the same random numbers."""
    grid, lr, (lr_1, grid_1), (lr_2, grid_2) = state()
    if sweep == "x":
        option, sides = "left_right", ("right", "left")
    else:  # the original takes first the neighbour above, then the one below
        option, sides = "top_bottom", ("bottom", "top")
    new = add_basis(lr, grid, edge(lr_1, grid_1, sides[0]),
                    edge(lr_2, grid_2, sides[1]), tol, np.random.default_rng(1))
    old, grid_old = original.add_basis_functions_v2(
        *legacy_input(lr, grid), tol, lr_1, lr_2, option, grid_1=grid_1, grid_2=grid_2,
        rng=np.random.default_rng(1))
    assert new.r == grid_old.r
    for a in "USV":
        equal(getattr(new, a), getattr(old, a))


@pytest.mark.parametrize("min_rank", [1, 5])
@pytest.mark.parametrize("tol", [1e-1, 1e-3, 1e-12])
def test_legacy_drop_basis(tol, min_rank):
    """drop_basis = drop_basis_functions."""
    grid, lr, _, _ = state(min_rank=min_rank)
    new = drop_basis(lr, grid, tol)
    old, grid_old = original.drop_basis_functions(*legacy_input(lr, grid), tol,
                                                  min_rank, dimensions="2x1d")
    assert new.r == grid_old.r
    for a in "USV":
        equal(getattr(new, a), getattr(old, a))