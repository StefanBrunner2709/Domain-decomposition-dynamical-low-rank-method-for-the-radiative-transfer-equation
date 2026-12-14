"""Tests for DLR_rt/src/d1x1/lowrank.py: the low-rank step of one subdomain."""
import copy

import numpy as np
import pytest
from numba.core.dispatcher import Dispatcher

from DLR_rt.src.d1x1 import lowrank
from DLR_rt.src.d1x1.domains import initial_lr
from DLR_rt.src.d1x1.grid import Grid
from DLR_rt.src.d1x1.lowrank import LR, add_basis, boundary_values, drop_basis, psi_step
from DLR_rt.tests.d1x1.conftest import orthonormal, rel_l2

TOL = 1e-5


def state(r=5, Nx=64, Nmu=16, coeff=1.0, min_rank=5, seed=0):
    """Grid of [0, 1] and a random LR of rank r, singular values 1 ... 1e-3."""
    grid = Grid(np.arange(1, Nx + 1) / (Nx + 1), Nmu, coeff, min_rank)
    lr = initial_lr(grid, r, np.random.default_rng(seed))
    return grid, LR(lr.U, np.diag(np.logspace(0, -3, r)), lr.V)


def inflow_F_b(lr, grid, value=1.0):
    ones = np.full(grid.Nmu, value)
    return boundary_values(lr, grid, ones, ones)


### LR and boundary_values

def test_edge_rows():
    grid, lr = state()
    f = lr.full()
    np.testing.assert_allclose(lr.first_row(), f[0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(lr.last_row(), f[-1], rtol=0, atol=1e-14)


def test_boundary_values():
    """Incoming directions take the inflow, outgoing ones are extrapolated."""
    grid, lr = state()
    f = lr.full()
    left, right = np.full(grid.Nmu, 1.5), np.full(grid.Nmu, -2.0)
    F_b = boundary_values(lr, grid, left, right)
    pos, neg = grid.MU > 0, grid.MU < 0
    assert np.array_equal(F_b[0, pos], left[pos])
    assert np.array_equal(F_b[1, neg], right[neg])
    np.testing.assert_allclose(F_b[0, neg], (2 * f[0] - f[1])[neg], atol=1e-14)
    np.testing.assert_allclose(F_b[1, pos], (2 * f[-1] - f[-2])[pos], atol=1e-14)


### psi_step

@pytest.mark.parametrize("coeff", [1.0, 20.0])
def test_psi_step_keeps_rank_and_orthonormality(coeff):
    grid, lr = state(coeff=coeff)
    new = psi_step(lr, grid, inflow_F_b(lr, grid), 1e-3)
    assert new.r == lr.r and orthonormal(new, grid)


@pytest.mark.parametrize("coeff", [1.0, 20.0])
def test_psi_step_constant_state(coeff):
    """
    Uniform f = 1 with inflow 1: no transport, and the discrete scattering
    1/2 int f dmu - f is 0 (the mu weights sum to 2), so f stays 1 exactly.
    """
    grid = Grid(np.arange(1, 65) / 65, 16, coeff, min_rank=1)
    lr = LR(np.ones((grid.Nx, 1)) / np.sqrt(grid.Nx * grid.dx),
            np.array([[np.sqrt(grid.Nx * grid.dx * grid.Nmu * grid.dmu)]]),
            np.ones((grid.Nmu, 1)) / np.sqrt(grid.Nmu * grid.dmu))
    for _ in range(10):
        lr = psi_step(lr, grid, inflow_F_b(lr, grid), 1e-3)
    np.testing.assert_allclose(lr.full(), 1.0, rtol=1e-12)


### add_basis

def test_add_basis_keeps_f_and_old_columns():
    """New orthonormal columns, the old ones and f do not change, S is zero padded."""
    grid, lr = state()
    new = add_basis(lr, grid, inflow_F_b(lr, grid), TOL, np.random.default_rng(1))
    assert new.r > lr.r and orthonormal(new, grid)
    np.testing.assert_allclose(new.full(), lr.full(), rtol=0, atol=1e-12)
    assert np.array_equal(new.U[:, :lr.r], lr.U)
    assert np.array_equal(new.V[:, :lr.r], lr.V)
    assert np.array_equal(new.S[:lr.r, :lr.r], lr.S) and not new.S[lr.r:].any()


def test_add_basis_nothing_to_add():
    """F_b = 0: the same U, S, V come back, no random numbers are drawn."""
    grid, lr = state()
    rng = np.random.default_rng(1)
    state0 = rng.bit_generator.state
    new = add_basis(lr, grid, np.zeros((2, grid.Nmu)), TOL, rng)
    assert all(map(np.array_equal, (new.U, new.S, new.V), (lr.U, lr.S, lr.V)))
    assert rng.bit_generator.state == state0


@pytest.mark.parametrize("Nx, r", [(64, 15), (64, 16), (8, 7), (8, 8)])
def test_add_basis_rank_at_most_Nx_and_Nmu(Nx, r):
    """F_b has 2 directions above tol, but the rank stays <= min(Nx, Nmu)."""
    grid, lr = state(r=r, Nx=Nx, Nmu=16)
    new = add_basis(lr, grid, inflow_F_b(lr, grid), TOL, np.random.default_rng(1))
    assert new.r == min(Nx, 16) and orthonormal(new, grid)


@pytest.mark.parametrize("exact", [False, True])
def test_orthonormal_new_columns_in_span(exact):
    """
    A new column inside span(B) still gives an orthonormal extension: up to
    round-off by Gram-Schmidt, exactly in span (nothing left) by the fallback QR.
    """
    rng = np.random.default_rng(1)
    w = 0.25  # B^T B w = I
    if exact:
        B = np.eye(64)[:, :5] / np.sqrt(w)
        dependent = B[:, :1].copy()
    else:
        B = np.linalg.qr(rng.random((64, 5)))[0] / np.sqrt(w)
        dependent = B @ rng.random((5, 1))
    Q = lowrank._orthonormal_new_columns(B, np.hstack([dependent, rng.random((64, 1))]),
                                         w)
    full = np.hstack([B, Q])
    np.testing.assert_allclose(full.T @ full * w, np.eye(7), atol=1e-12)


### drop_basis

@pytest.mark.parametrize("min_rank, r", [(None, 5), (1, 2), (3, 3), (8, 8)])
def test_drop_basis_min_rank(min_rank, r):
    """S of rank 2 on r = 8: cut to 2, but at least min_rank (default grid.min_rank)."""
    grid, lr = state(r=8, min_rank=5)
    lr = LR(lr.U, np.diag([1.0, 0.5, 0, 0, 0, 0, 0, 0]), lr.V)
    new = drop_basis(lr, grid, TOL, min_rank)
    assert new.r == r and orthonormal(new, grid)
    np.testing.assert_allclose(new.full(), lr.full(), rtol=0, atol=1e-12)


def test_drop_basis_truncation():
    """The smallest rank whose dropped singular values have a norm below tol (scaled)."""
    grid, lr = state(r=8, min_rank=1)
    sing_val = np.logspace(0, -7, 8)
    lr = LR(lr.U, np.diag(sing_val), lr.V)
    thr = TOL * np.sqrt(grid.Nx * grid.Nmu * grid.dx * grid.dmu)
    dropped = np.sqrt(np.cumsum(sing_val[::-1]**2))[::-1]  # norm of sing_val[k:]
    new = drop_basis(lr, grid, TOL)
    assert new.r == np.argmax(dropped < thr) == 5
    error = np.sqrt(np.sum((new.full() - lr.full())**2) * grid.dx * grid.dmu)
    assert error < thr


### numba: every kernel as its plain Python version

def kernel_args():
    grid, lr = state()
    K, F_b = lr.U @ lr.S, inflow_F_b(lr, grid)
    ones, X = np.ones(grid.Nmu), np.random.default_rng(1).random((grid.Nmu, 2))
    return dict(
        _boundary_values=(lr.U, lr.S, lr.V, grid.MU, ones, ones),
        _k_boundary=(K, lr.V, F_b, grid.dmu),
        _dx_centered=(K, K[0], K[-1], grid.dx),
        _dx_upwind=(K, K[0], K[-1], np.linspace(-1, 1, lr.r), grid.dx),
        _rk4=(K, K, lr.S, 1e-3),
        _coefficients=(lr.V, grid.MU, grid.dmu),
        _psi_step=(lr.U, lr.S, lr.V, F_b, grid.MU, grid.dx, grid.dmu, grid.coeff, 1e-3),
        _svd=(F_b,),
        _orthonormal_new_columns=(lr.V[:, :3].copy(), X, grid.dmu),
        _add_basis=(lr.U, lr.S, lr.V, F_b, grid.dx, grid.dmu, TOL,
                    np.random.default_rng(2)),
        _drop_basis=(lr.U, lr.S, lr.V, grid.dx, grid.dmu, TOL, grid.min_rank),
    )


def test_all_kernels_tested():
    jitted = {k for k, v in vars(lowrank).items() if isinstance(v, Dispatcher)}
    assert jitted == set(kernel_args())


@pytest.mark.parametrize("name", list(kernel_args()))
def test_kernel_matches_python(name):
    kernel, args = getattr(lowrank, name), kernel_args()[name]
    py_args = copy.deepcopy(args)  # its own rng for _add_basis
    jit, py = kernel(*args), kernel.py_func(*py_args)
    if not isinstance(jit, tuple):
        jit, py = (jit,), (py,)
    for a, b in zip(jit, py, strict=True):
        assert rel_l2(a, b) < 1e-12
