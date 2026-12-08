"""
Exact geometry changes of low-rank subdomains, no MPI in here.

    split_domain    one subdomain -> two (QR of the cut U, exact)
    merge_domains   two neighbours -> one (block-diagonal U, QR of [V_a, V_b], exact)
    split_sub       split_domain on a Subdomain, with rng, timer and rank history

Without drop_tol all operations are exact; with it the result is truncated with
drop_basis.
"""
import numpy as np

from DLR_rt.src.d1x1.balancing.state import Subdomain
from DLR_rt.src.d1x1.domains import PhaseTimer
from DLR_rt.src.d1x1.lowrank import LR, drop_basis
from DLR_rt.src.grid import Grid_1x1d


def _subgrid(grid: Grid_1x1d, X: np.ndarray, r: int) -> Grid_1x1d:
    """
    Grid on the points X, same Nmu, coefficient and min_rank as grid.
    r is the current rank, so min_rank has to be passed on explicitly.
    """
    return Grid_1x1d(len(X), grid.Nmu, r, _X=X.copy(), _coeff=grid.coeff,
                     _min_rank=grid.min_rank)


def _orthonormalize_U(U: np.ndarray, S: np.ndarray, dx: float):
    """Write U S = U' S' with U'^T U' dx = I (QR with the dx weight)."""
    Q, R = np.linalg.qr(U * np.sqrt(dx), mode="reduced")
    return Q / np.sqrt(dx), R @ S


def split_domain(lr: LR, grid: Grid_1x1d, m: int | None = None,
                 drop_tol: float | None = None):
    """
    Split a subdomain at grid point m into left [:m] and right [m:].

    f_left = U[:m] S V^T, U[:m] is no longer orthonormal:
    QR U[:m] = Q R  ->  U_left = Q, S_left = R S, V_left = V. Same on the right.
    m = None splits in the middle. Both children need >= max(2, r) points.

    Returns (lr_left, grid_left), (lr_right, grid_right).
    """
    m = grid.Nx // 2 if m is None else m
    min_size = max(2, lr.r)
    assert min_size <= m <= grid.Nx - min_size, \
        f"both children need at least {min_size} grid points (>= 2 and >= rank)"

    children = []
    for rows in (slice(0, m), slice(m, None)):
        U, S = _orthonormalize_U(lr.U[rows], lr.S, grid.dx)
        child_lr = LR(U, S, lr.V.copy())
        child_grid = _subgrid(grid, grid.X[rows], child_lr.r)
        if drop_tol is not None:
            child_lr = drop_basis(child_lr, child_grid, drop_tol)
            child_grid.r = child_lr.r
        children.append((child_lr, child_grid))
    return children


def merge_domains(lr_a: LR, grid_a: Grid_1x1d, lr_b: LR, grid_b: Grid_1x1d,
                  drop_tol: float | None = None):
    """
    Merge two neighbouring subdomains (a directly left of b) into one.

    U = [U_a chi_a, U_b chi_b] is block diagonal (disjoint supports), so already
    orthonormal. The two V are combined with a QR, [V_a, V_b] = V R, then
    S = [S_a R_a^T ; S_b R_b^T]. Rank r_a + r_b before truncation.
    """
    assert np.isclose(grid_a.dx, grid_b.dx), "merge needs the same dx"
    assert grid_a.Nmu == grid_b.Nmu, "merge needs the same mu grid"
    assert grid_a.coeff == grid_b.coeff, "merge needs the same coefficient"
    assert np.isclose(grid_a.X[-1] + grid_a.dx, grid_b.X[0]), \
        "a has to be the direct left neighbour of b"
    ra, rb = lr_a.r, lr_b.r
    assert ra + rb <= grid_a.Nmu, "merged rank r_a + r_b must be <= Nmu"
    dmu = grid_a.dmu

    Q, R = np.linalg.qr(np.hstack([lr_a.V, lr_b.V]) * np.sqrt(dmu), mode="reduced")
    V = Q / np.sqrt(dmu)  # V_a = V R[:, :ra],  V_b = V R[:, ra:]

    U = np.zeros((grid_a.Nx + grid_b.Nx, ra + rb))
    U[:grid_a.Nx, :ra] = lr_a.U
    U[grid_a.Nx:, ra:] = lr_b.U
    S = np.vstack([lr_a.S @ R[:, :ra].T, lr_b.S @ R[:, ra:].T])

    lr = LR(U, S, V)
    grid = _subgrid(grid_a, np.concatenate([grid_a.X, grid_b.X]), lr.r)
    if drop_tol is not None:
        lr = drop_basis(lr, grid, drop_tol)
        grid.r = lr.r
    return lr, grid


def split_sub(s: Subdomain, m: int | None = None, drop_tol: float | None = None):
    """
    Split a Subdomain at grid point m into two Subdomains.

    The left child keeps the rng and timer of the parent; the right one gets a new
    generator drawn from the parent's (deterministic) and a fresh timer. Both
    inherit the rank history; the last entry (current time) is their own rank.
    """
    (la, ga), (lb, gb) = split_domain(s.lr, s.grid, m, drop_tol)
    hist = s.rank_hist[:-1]
    rng_right = np.random.default_rng(int(s.rng.integers(2**63)))
    return (Subdomain(la, ga, s.rng, s.timer, [*hist, la.r], s.busy0),
            Subdomain(lb, gb, rng_right, PhaseTimer(), [*hist, lb.r]))
