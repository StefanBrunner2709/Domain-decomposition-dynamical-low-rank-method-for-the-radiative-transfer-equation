"""
Tests for DLR_rt/src/d2x1/sweeps.py: every function against its counterpart in the
original solver (DLR_rt/legacy), in x and y, then checks without the original.
"""
import numpy as np
import pytest

from DLR_rt.legacy import lr as legacy
from DLR_rt.legacy.integrators import RK4
from DLR_rt.legacy.util import computeD_cendiff_2x1d, computeD_upwind_2x1d
from DLR_rt.src.d2x1 import sweeps
from DLR_rt.src.d2x1.grid import subgrids
from DLR_rt.src.d2x1.lr import LR, Edge, edge


DT = 0.01

def equal(new, old):
    np.testing.assert_allclose(new, old, rtol=0, atol=1e-11)

def random_lr(grid, r, rng):
    """ 
    Random orthonormal U and V
    """
    U = np.linalg.qr(rng.random((grid.Nx * grid.Ny, r)))[0]
    V = np.linalg.qr(rng.random((grid.Nphi, r)))[0]
    return LR(U / np.sqrt(grid.dx * grid.dy), np.diag(np.logspace(0, -3, r)),
              V / np.sqrt(grid.dphi))


class Case:
    """The middle one of 3 x 3 random subdomains, as input for both solvers."""

    def __init__(self, axis, r=6, Nphi=32, sizes_x=(8, 5, 7), sizes_y=(4, 6, 4),
                 seed=0):
        rng = np.random.default_rng(seed)
        grids = subgrids(20, 14, Nphi, 3, 3, sizes_x, sizes_y, min_rank=1)
        ranks = [3, 4, 5, 4, r, 5, 3, 5, 4]
        lrs = [random_lr(g, k, rng) for g, k in zip(grids, ranks)]
        below, left, middle, right, above = 1, 3, 4, 5, 7  # block (i, j) is j * 3 + i
        self.grid, self.lr = grids[middle], lrs[middle]

        # New: the direction and the two touching edges
        self.d = sweeps.direction(self.grid, axis)
        low, high = (left, right) if axis == "x" else (below, above)
        sides = ("right", "left") if axis == "x" else ("top", "bottom")
        self.edges = (edge(lrs[low], grids[low], sides[0]),
                      edge(lrs[high], grids[high], sides[1]))

        # Old: x is number 0, y number 1. Rank and coefficients are in the grid
        self.i = "xy".index(axis)
        self.grid.r, self.grid.coeff = r, [1.0, 1.0, 1.0]
        self.near = dict(
            lr_left=lrs[left], lr_right=lrs[right], lr_bottom=lrs[below],
            lr_top=lrs[above], grid_left=grids[left], grid_right=grids[right],
            grid_bottom=grids[below], grid_top=grids[above])
        self.D = computeD_cendiff_2x1d(self.grid, "dd")      # DX, DY
        self.D_up = computeD_upwind_2x1d(self.grid, "dd")    # DX_0, DX_1, DY_0, DY_1
        self.C1 = legacy.computeC(self.lr, self.grid, "2x1d")[0]
        self.K_bdry = (
            legacy.computeK_bdry_2x1d_X(self.lr, self.grid, lrs[left], lrs[right],
                                        grids[left], grids[right]),
            legacy.computeK_bdry_2x1d_Y(self.lr, self.grid, lrs[above], lrs[below],
                                        grids[above], grids[below]))

    # The original functions that need all the neighbours
    def old_D1(self, lr):
        return legacy.computeD(lr, self.grid, DX=self.D[0], DY=self.D[1],
                               dimensions="2x1d", option_dd="dd", **self.near)

    def old_Kstep(self, lr):
        Kstep = (legacy.Kstep1, legacy.Kstep2)[self.i]
        return Kstep(self.C1, self.grid, lr, *self.D, "upwind", *self.D_up, **self.near)

SETUPS = {"seed0": {}, "seed1": dict(seed=1), "thin_x": dict(sizes_x=(9, 2, 9)),
          "thin_y": dict(sizes_y=(6, 2, 6)), "full_rank": dict(r=8, Nphi=8)}


@pytest.fixture(params=[(axis, name) for axis in "xy" for name in SETUPS],
                ids=lambda p: f"{p[0]}-{p[1]}")
def case(request):
    axis, name = request.param
    return Case(axis, **SETUPS[name])


### Every function against the original

def test_legacy_computeC(case):
    equal(sweeps.computeC(case.lr, case.grid, case.d), case.C1[case.i])


def test_legacy_computeK_bdry(case):
    """computeK_bdry = computeK_bdry_2x1d_X / _Y"""
    new = sweeps.computeK_bdry(case.lr, case.grid, case.d, *case.edges)
    for a, b in zip(new, case.K_bdry[case.i], strict=True):
        equal(a, b)


def test_legacy_computedK_upwind(case):
    """computedK_upwind = computedxK_2x1d_upwind"""
    eig = [np.linalg.eigh(C) for C in case.C1]  # eigvals, P in x and y
    old = legacy.computedxK_2x1d_upwind(case.lr, *case.K_bdry[0], *case.K_bdry[1],
                                        case.grid, *case.D_up, *eig[0], *eig[1])
    eigvals, P = eig[case.i]
    K_bdry_1, K_bdry_2 = case.K_bdry[case.i]
    new = sweeps.computedK_upwind(case.lr.U @ case.lr.S @ P, K_bdry_1 @ P, K_bdry_2 @ P,
                                  case.d, eigvals)
    equal(new, old[case.i])


def test_legacy_computedK_cendiff(case):
    """computedK_cendiff = computedxK_2x1d"""
    old = legacy.computedxK_2x1d(case.lr, *case.K_bdry[0], *case.K_bdry[1], case.grid,
                                 *case.D)
    new = sweeps.computedK_cendiff(case.lr.U @ case.lr.S, *case.K_bdry[case.i], case.d)
    equal(new, old[case.i])


def test_legacy_computeD(case):
    new = sweeps.computeD(case.lr, case.grid, case.d, *case.edges)
    equal(new, case.old_D1(case.lr)[case.i])


def test_legacy_Kstep(case):
    """Kstep = Kstep1 / Kstep2"""
    new = sweeps.Kstep(case.C1[case.i], case.lr, case.grid, case.d, *case.edges)
    equal(new, case.old_Kstep(case.lr))


def test_legacy_Sstep(case):
    """Sstep = Sstep1 / Sstep2"""
    D1, old = case.old_D1(case.lr), (legacy.Sstep1, legacy.Sstep2)[case.i]
    equal(sweeps.Sstep(case.C1[case.i], D1[case.i]), old(case.C1, D1, case.grid))


def test_legacy_Lstep(case):
    """Lstep = Lstep1 / Lstep2"""
    D1, old = case.old_D1(case.lr), (legacy.Lstep1, legacy.Lstep2)[case.i]
    equal(sweeps.Lstep(case.lr, D1[case.i], case.d), old(case.lr, D1, case.grid))


def test_legacy_sweep(case):
    """sweep = the K, S and L step with RK4 as in PSI_splitting_lie, step 1 / step 2"""
    grid, C1, w = case.grid, case.C1, case.grid.dx * case.grid.dy
    Sstep = (legacy.Sstep1, legacy.Sstep2)[case.i]
    Lstep = (legacy.Lstep1, legacy.Lstep2)[case.i]
    lr = legacy.LR(case.lr.U, case.lr.S, case.lr.V)
    K = lr.U @ lr.S
    K = K + DT * RK4(K, lambda K: case.old_Kstep(lr), DT)
    U, S = np.linalg.qr(K)
    lr.U, lr.S = U / np.sqrt(w), S * np.sqrt(w)
    D1 = case.old_D1(lr)
    lr.S = lr.S + DT * RK4(lr.S, lambda S: Sstep(C1, D1, grid), DT)
    L = lr.V @ lr.S.T
    L = L + DT * RK4(L, lambda L: Lstep(lr, D1, grid), DT)

    before = case.lr.full()
    new = sweeps.sweep(case.lr, grid, "xy"[case.i], *case.edges, DT)
    equal(new.full(), lr.U @ L.T)
    I = np.eye(new.r)
    equal(new.U.T @ new.U * w, I)
    equal(new.V.T @ new.V * grid.dphi, I)
    assert np.array_equal(case.lr.full(), before)    # the input does not change
    assert np.abs(new.full() - before).max() > 1e-3  # but f does


### Without the original

@pytest.mark.parametrize("axis", ["x", "y"])
def test_full_rank_is_upwind(axis):
    """With all directions in V a sweep is one upwind step of the full f."""
    case = Case(axis, r=8, Nphi=8)
    grid, (e1, e2) = case.grid, case.edges
    f = case.lr.full().reshape(grid.Ny, grid.Nx, 8)
    if axis == "y":
        f = f.swapaxes(0, 1)  # the second index is now along the axis
    f = np.concatenate(((e1.K @ e1.V.T)[:, None], f, (e2.K @ e2.V.T)[:, None]), axis=1)
    speed, h = ((np.cos(grid.PHI), grid.dx), (np.sin(grid.PHI), grid.dy))[case.i]
    df = np.where(speed > 0, f[:, 1:-1] - f[:, :-2], f[:, 2:] - f[:, 1:-1]) / h
    ref = f[:, 1:-1] - DT * speed * df
    if axis == "y":
        ref = ref.swapaxes(0, 1)
    equal(sweeps.sweep(case.lr, grid, axis, e1, e2, DT).full(), ref.reshape(-1, 8))


def test_constant_state():
    """f = 1 with inflow 1 stays 1. The inflow as an Edge: K = I, V = f^T."""
    grid = subgrids(12, 10, 16, min_rank=1)[0]
    lr = LR(np.ones((120, 1)), np.array([[np.sqrt(2 * np.pi)]]),
            np.ones((16, 1)) / np.sqrt(2 * np.pi))
    in_x = Edge(np.eye(grid.Ny), np.ones((16, grid.Ny)), grid.dy)
    in_y = Edge(np.eye(grid.Nx), np.ones((16, grid.Nx)), grid.dx)
    for _ in range(10):
        lr = sweeps.sweep(lr, grid, "x", in_x, in_x, DT)
        lr = sweeps.sweep(lr, grid, "y", in_y, in_y, DT)
    equal(lr.full(), 1.0)


### Collision and source against the original

MATERIALS = {"scattering": (1.0, 1.0, 0.0), "absorber": (0.0, 10.0, 0.0),
             "source": (1.0, 1.0, 1.0), "all": (2.0, 5.0, 3.0),
             "vacuum": (0.0, 0.0, 0.0)}


@pytest.fixture(params=MATERIALS)
def material(request):
    """The case with c_s, c_t and source, and the source as the original wants it."""
    case = Case("x")
    grid = case.grid
    grid.c_s, grid.c_t, grid.source = MATERIALS[request.param]
    grid.coeff = [1.0, grid.c_s, grid.c_t]
    case.source = np.full((grid.Nx * grid.Ny, 1), grid.source) if grid.source else None
    case.C2 = legacy.computeC(case.lr, grid, "2x1d")[1]
    return case


def test_legacy_computeC2(case):
    equal(sweeps.computeC2(case.lr, case.grid),
          legacy.computeC(case.lr, case.grid, "2x1d")[1])


def test_legacy_computeB(case):
    L = case.lr.V @ case.lr.S.T
    equal(sweeps.computeB(L, case.grid), legacy.computeB(L, case.grid, "2x1d"))


def test_legacy_RK4():
    f = np.linspace(0, 1, 5)
    equal(sweeps.RK4(f, np.cos, 0.1), f + 0.1 * RK4(f, np.cos, 0.1))


def test_legacy_Kstep3(material):
    lr, grid, C2 = material.lr, material.grid, material.C2
    K = lr.U @ lr.S
    equal(sweeps.Kstep3(K, C2, grid), legacy.Kstep3(K, C2, grid, lr, material.source))


def test_legacy_Sstep3(material):
    lr, grid, C2 = material.lr, material.grid, material.C2
    equal(sweeps.Sstep3(lr.S, C2, sweeps.computeQ(lr, grid), grid),
          legacy.Sstep3(lr.S, C2, grid, lr, material.source))


def test_legacy_Lstep3(material):
    lr, grid = material.lr, material.grid
    L = lr.V @ lr.S.T
    B1 = legacy.computeB(L, grid, "2x1d")
    equal(sweeps.Lstep3(L, B1, sweeps.computeQ(lr, grid), grid),
          legacy.Lstep3(L, B1, grid, lr, material.source))


def test_legacy_collision(material):
    """collision = step 3 of PSI_splitting_lie"""
    grid, C2, source = material.grid, material.C2, material.source
    w = grid.dx * grid.dy
    lr = legacy.LR(material.lr.U, material.lr.S, material.lr.V)
    K = lr.U @ lr.S
    K = K + DT * RK4(K, lambda K: legacy.Kstep3(K, C2, grid, lr, source), DT)
    U, S = np.linalg.qr(K)
    lr.U, lr.S = U / np.sqrt(w), S * np.sqrt(w)
    lr.S = lr.S + DT * RK4(lr.S, lambda S: legacy.Sstep3(S, C2, grid, lr, source), DT)
    L = lr.V @ lr.S.T
    B1 = legacy.computeB(L, grid, "2x1d")
    L = L + DT * RK4(L, lambda L: legacy.Lstep3(L, B1, grid, lr, source), DT)

    before = material.lr.full()
    equal(sweeps.collision(material.lr, grid, DT).full(), lr.U @ L.T)
    assert np.array_equal(material.lr.full(), before)  # the input does not change


### Collision without the original

def test_collision_exact_solution():
    """c_s = c_t = c, full rank: rho stays, f -> rho / (2 pi) like exp(-c t)."""
    case = Case("x", r=8, Nphi=8)
    grid, c = case.grid, 5.0
    grid.c_s = grid.c_t = c
    f = case.lr.full()
    mean = f.mean(axis=1, keepdims=True)  # rho / (2 pi)
    new = sweeps.collision(case.lr, grid, DT).full()
    np.testing.assert_allclose(new, mean + (f - mean) * np.exp(-c * DT), atol=1e-7)
