"""
Low-rank state f = U S V^T and one time step of a subdomain, 1x1d inflow.

U^T U dx = I, V^T V dmu = I. One step (solver.step):

    F_b = boundary_values(lr, grid, left, right)
    lr = add_basis(lr, grid, F_b, tol, rng)
    lr = psi_step(lr, grid, F_b, dt)       # Lie splitting K -> S -> L, RK4
    lr = drop_basis(lr, grid, tol)

The public functions take LR and Grid and only unpack them; the kernels (_name)
take arrays and floats, so numba compiles them. MU sorted, Nmu even: mu < 0 in the
first half, mu > 0 in the second. Debug without numba: NUMBA_DISABLE_JIT=1.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class LR:
    """
    f = U S V^T, U: (Nx, r), S: (r, r), V: (Nmu, r)
    """
    U: np.ndarray
    S: np.ndarray
    V: np.ndarray

    @property
    def r(self) -> int:
        return self.S.shape[0]

    def full(self) -> np.ndarray:
        return self.U @ self.S @ self.V.T

    def first_row(self) -> np.ndarray:
        return self.U[0] @ self.S @ self.V.T

    def last_row(self) -> np.ndarray:
        return self.U[-1] @ self.S @ self.V.T


### Boundary

def boundary_values(lr: LR, grid, inflow_left, inflow_right) -> np.ndarray:
    """
    Values of f just outside the subdomain, F_b of shape (2, Nmu).

    F_b[0] left, F_b[1] right. Incoming directions (mu > 0 left, mu < 0 right) take
    the inflow, i.e. the edge row of the neighbour or the physical boundary condition.
    Outgoing directions are extrapolated linearly from the inside, mu = 0 stays 0.
    """
    return _boundary_values(lr.U, lr.S, lr.V, grid.MU, inflow_left, inflow_right)


@njit(cache=True)
def _boundary_values(U, S, V, MU, inflow_left, inflow_right):
    Nx = U.shape[0]
    rows = U[np.array([0, 1, Nx - 2, Nx - 1])] @ S @ V.T  # only the first two and last two rows are needed
    pos = MU > 0
    neg = MU < 0

    F_b = np.zeros((2, len(MU)))
    F_b[0, pos] = inflow_left[pos]
    F_b[0, neg] = 2 * rows[0, neg] - rows[1, neg]
    F_b[1, pos] = 2 * rows[3, pos] - rows[2, pos]
    F_b[1, neg] = inflow_right[neg]
    return F_b


@njit(cache=True)
def _k_boundary(K, V, F_b, dmu):
    """
    Boundary values of K = U S projected onto V, the ghost points of dxK.

    Incoming half: the inflow F_b. Outgoing half: K extrapolated linearly.
    """
    half = V.shape[0] // 2  # mu < 0 | mu > 0
    V_neg, V_pos = V[:half], V[half:]

    K_extra_left = 2 * K[0] - K[1]
    K_extra_right = 2 * K[-1] - K[-2]

    K_left = (F_b[0, half:] @ V_pos) * dmu + (K_extra_left @ (V_neg.T @ V_neg) * dmu)
    K_right = (F_b[1, :half] @ V_neg) * dmu + (K_extra_right @ (V_pos.T @ V_pos) * dmu)
    return K_left, K_right


### Derivatives in x, O(Nx r) without difference matrices

@njit(cache=True)
def _dx_centered(K, K_left, K_right, dx):
    """(K[i+1] - K[i-1]) / 2dx, with the ghost points K_left, K_right."""
    dxK = np.empty_like(K)
    dxK[1:-1] = K[2:] - K[:-2]
    dxK[0] = K[1]
    dxK[-1] = -K[-2]
    dxK /= 2 * dx
    dxK[0, :] -= K_left / (2 * dx)
    dxK[-1, :] += K_right / (2 * dx)
    return dxK


@njit(cache=True)
def _dx_upwind(KP, KP_left, KP_right, eigvals, dx):
    """
    Upwind derivative of K P (columns in the eigenbasis of C1).

    Column j is transported with speed eigvals[j]: backward difference if > 0,
    forward difference otherwise.
    KP_left, KP_right are ghost points One pass only the difference each column needs

    """
    c = 1 / dx
    Nx, r = KP.shape
    dKP = np.empty_like(KP)
    for i in range(Nx):
        for j in range(r):
            if eigvals[j] > 0:  # backward: (KP[i] - KP[i-1]) / dx
                prev = KP_left[j] / dx if i == 0 else c * KP[i - 1, j]
                dKP[i, j] = c * KP[i, j] - prev
            else:               # forward: (KP[i+1] - KP[i]) / dx
                succ = KP_right[j] / dx if i == Nx - 1 else c * KP[i + 1, j]
                dKP[i, j] = -c * KP[i, j] + succ
    return dKP

@njit(cache=True)
def _rk4(y, F, A, dt):
    """
    Averaged slope of one classical RK4 step of y' = F + y A (F, A fixed),
    y_new = y + dt * _rk4(y, F, A, dt).
    """
    k0 = F + y @ A
    k1 = F + (y + dt * 0.5 * k0) @ A
    k2 = F + (y + dt * 0.5 * k1) @ A
    k3 = F + (y + dt * k2) @ A
    return 1.0 / 6.0 * k0 + 1.0 / 3.0 * k1 + 1.0 / 3.0 * k2 + 1.0 / 6.0 * k3


@njit(cache=True)
def _coefficients(V, MU, dmu):
    """C1 = int mu V V^T dmu, shape (r, r) and C2 = int V dmu, shape (1, r)."""
    C1 = ((V.T * MU) @ V) * dmu
    C2 = (V.T @ np.ones((len(MU), 1))).T * dmu
    return C1, C2


def psi_step(lr: LR, grid, F_b: np.ndarray, dt: float) -> LR:
    """
    One Lie splitting step K -> S -> L of
        df/dt = -coeff mu df/dx + coeff^2 (1/2 int f dmu - f)
    with the inflow F_b. Returns a new LR, the rank stays the same.
    """
    return LR(*_psi_step(lr.U, lr.S, lr.V, F_b, grid.MU, grid.dx, grid.dmu,
                         grid.coeff, dt))


@njit(cache=True)
def _psi_step(U, S, V, F_b, MU, dx, dmu, c, dt):
    C1, C2 = _coefficients(V, MU, dmu)
    I = np.eye(S.shape[0])

    # K step: K = U S, V fixed. Upwind in the eigenbasis of C1 = P diag(eigvals) P^T
    K = U @ S
    eigvals, P = np.linalg.eigh(C1)
    K_left, K_right = _k_boundary(K, V, F_b, dmu)
    dxKP = _dx_upwind(K @ P, K_left @ P, K_right @ P, eigvals, dx)
    transport = ((-c * dxKP) * eigvals) @ P.T  # = -c dxK C1
    # rhs(K) = transport + 0.5 c^2 K C2^T C2 - c^2 K
    K = K + dt * _rk4(K, transport, 0.5 * c**2 * C2.T @ C2 - c**2 * I, dt)
    Q, R = np.linalg.qr(K)  # Fortran order: copy, so the products below stay fast
    U = np.ascontiguousarray(Q) / np.sqrt(dx)
    S = np.ascontiguousarray(R) * np.sqrt(dx)

    # S step: U, V fixed. D1 = int U^T dx(U S) dx, centered differences
    K = U @ S
    K_left, K_right = _k_boundary(K, V, F_b, dmu)
    D1 = U.T @ _dx_centered(K, K_left, K_right, dx) * dx
    transport = c * D1 @ C1
    # rhs(S) = transport - 0.5 c^2 S C2^T C2 + c^2 S
    S = S + dt * _rk4(S, transport, -0.5 * c**2 * C2.T @ C2 + c**2 * I, dt)

    # L step: L = V S^T, U fixed
    L = V @ S.T
    B1 = (L.T @ np.ones((len(MU), 1))).T * dmu
    transport = ((-c * MU)[:, None] * V) @ D1.T
    scatter = 0.5 * c**2 * np.ones((len(MU), 1)) @ B1
    # rhs(L) = transport + scatter - c^2 L
    L = L + dt * _rk4(L, transport + scatter, -c**2 * I, dt)
    Q, R = np.linalg.qr(L)
    V = np.ascontiguousarray(Q) / np.sqrt(dmu)
    S = np.ascontiguousarray(R.T) * np.sqrt(dmu)
    return U, S, V


### Rank adaptivity

@njit(cache=True)
def _svd(A):
    """Reduced SVD, in numba: no Python overhead for the small matrices."""
    return np.linalg.svd(A, full_matrices=False)


@njit(cache=True)
def _orthonormal_new_columns(B, X, w):
    """
    New columns X made orthonormal to the basis B and among themselves.

    B is already orthonormal in the w-weighted inner product (B^T B w = I), so only
    the new columns are orthogonalised against it: classical Gram-Schmidt twice,
    then a small QR of the n x r_new block instead of a QR of the whole basis [B, X].
    A column (almost) inside span(B) cannot be normalised: only then the new columns
    come from a QR of the whole [B, X].
    """
    sw = np.sqrt(w)
    norm0 = np.sqrt((X**2).sum(axis=0))
    for _ in range(2):
        X = X - B @ (B.T @ X * w)
    if np.any(np.sqrt((X**2).sum(axis=0)) <= 1e-10 * norm0):
        Q = np.linalg.qr(np.hstack((B, X)) * sw)[0][:, B.shape[1]:]
    else:
        Q, _ = np.linalg.qr(X * sw)
    return Q / sw


def add_basis(lr: LR, grid, F_b: np.ndarray, tol: float,
              rng: np.random.Generator) -> LR:
    """
    Extend the basis by the dominant directions of the inflow F_b.

    V gets the right singular vectors of F_b with singular value above tol (scaled),
    U as many random vectors from rng. S is padded with zeros: f = U S V^T does not
    change. Every subdomain has its own rng, so the result does not depend on the
    order in which the subdomains are updated (serial vs. MPI).
    """
    return LR(*_add_basis(lr.U, lr.S, lr.V, F_b, grid.dx, grid.dmu, tol, rng))

@njit(cache=True)
def _add_basis(U, S, V, F_b, dx, dmu, tol, rng):
    """ 
    Numba version of the add_basis function
    """
    Nx, Nmu, r = U.shape[0], V.shape[0], S.shape[0]
    _, sing_val, QT = _svd(F_b)
    sing_val = sing_val * np.sqrt(dx * dmu)
    thr = tol * np.sqrt(Nx * Nmu * (dx * dmu))
    r_b = min(int(np.sum(sing_val > thr)), min(Nx, Nmu) - r)  # r <= Nx, Nmu
    if r_b == 0:
        return U, S, V

    V_new = _orthonormal_new_columns(V, np.ascontiguousarray(QT[:r_b].T), dmu)
    U_new = _orthonormal_new_columns(U, rng.random((Nx, r_b)), dx)
    S_new = np.zeros((r + r_b, r + r_b))
    S_new[:r, :r] = S
    return np.hstack((U, U_new)), S_new, np.hstack((V, V_new))


def drop_basis(lr: LR, grid, tol: float, min_rank: int | None = None) -> LR:
    """
    Truncate to the smallest rank whose dropped singular values of S have a
    2-norm below tol (scaled), but keep at least min_rank.
    """
    min_rank = grid.min_rank if min_rank is None else min_rank
    return LR(*_drop_basis(lr.U, lr.S, lr.V, grid.dx, grid.dmu, tol, min_rank))


@njit(cache=True)
def _drop_basis(U, S, V, dx, dmu, tol, min_rank):
    W, sing_val, ZT = _svd(S)
    threshold = (tol * np.sqrt(U.shape[0] * V.shape[0] * (dx * dmu)))**2
    r = len(sing_val)
    sum_drop = sing_val[-1]**2
    while sum_drop < threshold and r > 0:
        r -= 1
        sum_drop += sing_val[r - 1]**2
    r = max(r, min_rank)
    # numba multiplies only contiguous arrays
    return (U @ np.ascontiguousarray(W[:, :r]), np.diag(sing_val[:r]),
            V @ np.ascontiguousarray(ZT.T[:, :r]))
