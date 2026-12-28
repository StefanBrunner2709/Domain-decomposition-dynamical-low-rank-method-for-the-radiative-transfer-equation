""" 
Transport in x of one 2x1d subdomain: df/dt = - cos(phi) df /dx 

    lr = add_basis(lr, grid, left, right, tol, rng)     # lr.py
    lr = x_sweep(lr, grid, left, right, dt)             # K, S and L step
    lr = drop_basis(lr, grid, tol)

left, right: the touching edges of two neighbours
"""
from dataclasses import dataclass

import numpy as np

from DLR_rt.src.d2x1.lr import LR, Edge


# functions can be combined for x and y as there is not
# that much differing
@dataclass
class Direction:
    speed: np.ndarray    # cos(phi) or sin(phi)
    forward: np.ndarray  # (Nphi, 1), 1 for phi to the right (up), 0 for left (down)
    h: float             # dx or dy
    step: int            # rows of U between two neighbouring points
    first: slice         # rows of U on the low edge (left, bottom)
    second: slice        # ... one point further inside
    second_last: slice
    last: slice          # rows of U on the high edge (right, top)


def direction(grid, axis: str) -> Direction:
    Nx, Nphi, n = grid.Nx, grid.Nphi, grid.Nx * grid.Ny
    forward = np.ones((Nphi, 1))
    if axis == "x":
        forward[Nphi // 4: 3 * Nphi // 4] = 0  # to the right: first and last quarter
        return Direction(np.cos(grid.PHI), forward, grid.dx, 1,
                         slice(0, n, Nx), slice(1, n, Nx),
                         slice(Nx - 2, n, Nx), slice(Nx - 1, n, Nx))
    forward[Nphi // 2:] = 0  # up: first half
    return Direction(np.sin(grid.PHI), forward, grid.dy, Nx,
                     slice(0, Nx), slice(Nx, 2 * Nx),
                     slice(n - 2 * Nx, n - Nx), slice(n - Nx, n))


### Coefficients

def computeC(lr: LR, grid, d: Direction) -> np.ndarray:
    """C1 = int speed V V^T dphi, shape (r, r)"""
    return (lr.V.T * d.speed) @ lr.V * grid.dphi


def computeK_bdry(lr: LR, grid, d: Direction, edge_1: Edge, edge_2: Edge):
    """
    Values of K just outside the low and the high edge.

    Inflow: from the neighbour. Outflow: K extrapolated from the inside.
    """
    # 1. Directions
    forward, backward = d.forward, 1 - d.forward

    # 2. Integrals <V_1, V>, <V_2, V> (inflow) and <V, V> (outflow)
    int_V_1 = ((edge_1.V * forward).T @ lr.V) * grid.dphi
    int_V_2 = ((edge_2.V * backward).T @ lr.V) * grid.dphi
    int_V_out_1 = ((lr.V * backward).T @ lr.V) * grid.dphi
    int_V_out_2 = ((lr.V * forward).T @ lr.V) * grid.dphi

    # 3. Extrapolated values for K at the boundary
    K = lr.U @ lr.S
    K_ex_1 = 2 * K[d.first] - K[d.second]
    K_ex_2 = 2 * K[d.last] - K[d.second_last]

    # 4. Boundary values: inflow from the neighbour + outflow from the inside
    K_bdry_1 = edge_1.K @ int_V_1 + K_ex_1 @ int_V_out_1
    K_bdry_2 = edge_2.K @ int_V_2 + K_ex_2 @ int_V_out_2
    return K_bdry_1, K_bdry_2

# Compute the derivatives of K
# The neigbours of row k are the rows k - step and k+ step
# expect on the edges the boundary values are used
def computedK_upwind(K, K_bdry_1, K_bdry_2, d: Direction, eigvals) -> np.ndarray:
    """
    Upwind: D- for the columns with eigenvalue > 0, D+ for the others.
    """
    s = d.step
    DK_0 = np.empty_like(K)  # D-: K[k] - K[k - s]
    DK_0[s:] = K[s:] - K[:-s]
    DK_0[d.first] = K[d.first] - K_bdry_1

    DK_1 = np.empty_like(K)  # D+: K[k + s] - K[k]
    DK_1[:-s] = K[s:] - K[:-s]
    DK_1[d.last] = K_bdry_2 - K[d.last]

    return np.where(eigvals > 0, DK_0, DK_1) / d.h

def computedK_cendiff(K, K_bdry_1, K_bdry_2, d: Direction) -> np.ndarray:
    """Centered differences: (K[k + s] - K[k - s]) / 2h"""
    s = d.step
    DK = np.empty_like(K)
    DK[s:-s] = K[2 * s:] - K[:-2 * s]
    DK[d.first] = K[d.second] - K_bdry_1
    DK[d.last] = K_bdry_2 - K[d.second_last]
    return DK / (2 * d.h)


def computeD(lr: LR, grid, d: Direction, edge_1: Edge, edge_2: Edge) -> np.ndarray:
    """D1 = int U^T DK dx dy, shape (r, r)"""
    K_bdry_1, K_bdry_2 = computeK_bdry(lr, grid, d, edge_1, edge_2)
    DK = computedK_cendiff(lr.U @ lr.S, K_bdry_1, K_bdry_2, d)
    return lr.U.T @ DK * grid.dx * grid.dy

def Kstep(C1, lr: LR, grid, d: Direction, edge_1: Edge, edge_2: Edge) -> np.ndarray:
    """dK/dt = -DK C1, upwind in the eigenbasis of C1"""
    K_bdry_1, K_bdry_2 = computeK_bdry(lr, grid, d, edge_1, edge_2)
    eigvals, P = np.linalg.eigh(C1)  # C1 = P diag(eigvals) P^T
    DKP = computedK_upwind(lr.U @ lr.S @ P, K_bdry_1 @ P, K_bdry_2 @ P, d, eigvals)
    return -(DKP * eigvals) @ P.T

def Sstep(C1, D1) -> np.ndarray:
    """dS/dt = +D1 C1"""
    return D1 @ C1

def Lstep(lr: LR, D1, d: Direction) -> np.ndarray:
    """dL/dt = -speed V D1^T"""
    return -d.speed[:, None] * lr.V @ D1.T

def sweep(lr: LR, grid, axis: str, edge_1: Edge, edge_2: Edge, dt: float) -> LR:
    """
    One time step of the transport in x or y, the rank stays the same.

    The right-hand sides do not depend on the K, S or L that is updated. RK4 as in the
    original then has four equal stages, that is one explicit Euler step.
    """
    d = direction(grid, axis)
    lr = LR(lr.U, lr.S, lr.V)  # the lr of the caller does not change

    # K step
    C1 = computeC(lr, grid, d)
    K = lr.U @ lr.S
    K += dt * Kstep(C1, lr, grid, d, edge_1, edge_2)
    lr.U, lr.S = np.linalg.qr(K)
    lr.U /= np.sqrt(grid.dx * grid.dy)
    lr.S *= np.sqrt(grid.dx * grid.dy)

    # S step
    D1 = computeD(lr, grid, d, edge_1, edge_2)
    lr.S += dt * Sstep(C1, D1)

    # L step
    L = lr.V @ lr.S.T
    L += dt * Lstep(lr, D1, d)
    lr.V, St = np.linalg.qr(L)
    lr.S = St.T
    lr.V /= np.sqrt(grid.dphi)
    lr.S *= np.sqrt(grid.dphi)
    return lr