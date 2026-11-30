"""
Implementation of a rebalancing based on splitting one
existing subdomains into further parts
"""

import numpy as np

from DLR_rt.src.d1x1.lowrank import LR, drop_basis
from DLR_rt.src.grid import Grid_1x1d

# We need to think about a cost model here?


def imbalance(rank_costs) -> float:
    """
    Load imbalance max/mean -1, 0 means perfectly balances
    """
    c = np.asarray(rank_costs, dtype=float)
    return float(c.max() / c.mean() - 1.0)


def _subgrid(grid: Grid_1x1d, X: np.ndarray, r: int) -> Grid_1x1d:
    """
    Grid on the points X, same Nmu and coefficient as grid
    """
    return Grid_1x1d(len(X), grid.Nmu, r, _X=X.copy(), _coeff=grid.coeff)


def _orthonormalize_U(U: np.ndarray, S: np.ndarray, dx: float):
    """
    Write U S = U' S' with U'^T U' dx = I (QR with the dx weight)
    """
    Q, R = np.linalg.qr(U * np.sqrt(dx), mode="reduced")
    return Q / np.sqrt(dx), R @ S


def split_domain(lr: LR, grid: Grid_1x1d, m: int | None = None,
                 drop_tol: float | None = None):
    """
    Split a domain at grid point m into left[:m] and right[m:]

    f_left = U[:m] S V^T  --> U[:m] is no longer orthonormal
    QR: U[:m] = Q R --> U_left = Q, S_left = R * S, V_left  = V
    same for the right side

    Parameters
    ----------
    lr: LR
        Low-Rank object of the subdomain
    grid: Grid_1x1d
        Grid of the subdomain
    m: int or None
        Number of grid points of the left child, None splits at middle
    drop_tol: float or None
        Rank of each child is truncated with drop_basis

    Returns
    (lr_left, grid_left), (lr_right, grid_right)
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
    Merge two neighbouring subdomains (a left of b) into one

    U = [U_a chi_a, U_b chi_b] is block diagonal
    (indicator functions of the two subdomains) the supports
    are disjoint meaning U is already orthonormal
    The two V are then combined into one Basis with a QR
    [V_a,V_b] = V R --> S = [S_A R_A^T ; S_b R_b^T]
    The rank is r_a + r_b before truncation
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


if __name__ == "__main__":
    # Checks: split / merge are exact without truncation, keep the orthonormality,
    # the truncation error is bounded by drop_tol, and a run that is split in the
    # middle of the time integration stays close to the runs without a split.
    from DLR_rt.src.d1x1.domains import PhaseTimer, block_step, integrate_serial, \
        setup_domains
    from DLR_rt.src.d1x1.inflow import beam

    Nx, Nmu, r0 = 256, 64, 5
    dt = 0.25 / (Nx + 1)
    tol_sing_val = drop_tol = 1e-5
    exact = 1e-12

    def run(n_domains, t_f):
        grids, lrs, rngs = setup_domains(Nx=Nx, Nmu=Nmu, r=r0, n_domains=n_domains)
        res = integrate_serial(lrs, grids, rngs, t_f=t_f, dt=dt,
                               tol_sing_val=tol_sing_val, drop_tol=drop_tol,
                               inflow=beam, progress=False)
        return res.lrs, res.grids

    def orthonormal(lr, g):
        return (np.allclose(lr.U.T @ lr.U * g.dx, np.eye(lr.r), atol=1e-10)
                and np.allclose(lr.V.T @ lr.V * g.dmu, np.eye(lr.r), atol=1e-10))

    def l2(f, g):
        """Discrete L2 norm with the dx dmu weights, = ||S||_F for f = U S V^T."""
        return np.sqrt(np.sum(f**2) * g.dx * g.dmu)

    def check_grid(child, parent, X):
        assert child.Nx == len(X) and np.array_equal(child.X, X)
        assert np.isclose(child.dx, parent.dx) and np.isclose(child.dmu, parent.dmu)
        assert child.Nmu == parent.Nmu and child.coeff == parent.coeff

    (lr,), (grid,) = run(1, t_f=0.2)
    f = lr.full()
    print(f"parent: Nx {grid.Nx}, rank {lr.r}, max|f| {np.abs(f).max():.2f}")

    # 1) exact split and merge back at several positions, incl. the extremes
    min_size = max(2, lr.r)
    for m in (min_size, 64, 128, 129, 192, Nx - min_size):
        (la, ga), (lb, gb) = split_domain(lr, grid, m)
        err_split = np.abs(np.vstack([la.full(), lb.full()]) - f).max()
        assert err_split < exact, err_split
        assert orthonormal(la, ga) and orthonormal(lb, gb)
        check_grid(ga, grid, grid.X[:m])
        check_grid(gb, grid, grid.X[m:])
        assert la.r == lb.r == lr.r

        lm, gm = merge_domains(la, ga, lb, gb)
        err_merge = np.abs(lm.full() - f).max()
        assert err_merge < exact and orthonormal(lm, gm) and lm.r == 2 * lr.r
        check_grid(gm, grid, grid.X)

        # 2) truncation: the dropped part has L2 norm <= drop_tol*sqrt(|domain|)
        children = split_domain(lr, grid, m, drop_tol)
        for (lc, gc), rows in zip(children, (slice(0, m), slice(m, None))):
            bound = drop_tol * np.sqrt(gc.Nx * gc.Nmu * gc.dx * gc.dmu)
            assert l2(lc.full() - f[rows], gc) <= bound * (1 + 1e-8)
            assert orthonormal(lc, gc) and gc.r == lc.r <= lr.r
        (la, ga), (lb, gb) = children
        lm, gm = merge_domains(la, ga, lb, gb, drop_tol)
        assert orthonormal(lm, gm) and gm.r == lm.r
        err_drop = np.abs(np.vstack([la.full(), lb.full()]) - f).max()
        print(f"m={m:3d}: split err {err_split:.1e}, merge err {err_merge:.1e} | "
              f"truncated: child ranks {la.r:2d},{lb.r:2d} (err {err_drop:.1e}), "
              f"merged rank {lm.r} (err {np.abs(lm.full() - f).max():.1e})")

    # 3) recursive split into 4 and merge back, the way an adaptive balancer would
    (a, ga), (b, gb) = split_domain(lr, grid, 128)
    (a1, ga1), (a2, ga2) = split_domain(a, ga, 64)
    (b1, gb1), (b2, gb2) = split_domain(b, gb, 64)
    parts = [(a1, ga1), (a2, ga2), (b1, gb1), (b2, gb2)]
    assert np.abs(np.vstack([p.full() for p, _ in parts]) - f).max() < exact
    assert np.array_equal(np.concatenate([g.X for _, g in parts]), grid.X)
    lm, gm = merge_domains(*merge_domains(a1, ga1, a2, ga2),
                           *merge_domains(b1, gb1, b2, gb2))
    assert np.abs(lm.full() - f).max() < exact and orthonormal(lm, gm)

    # 4) a child that sees (almost) nothing: right part of the beam at early time
    (le,), (ge,) = run(1, t_f=0.02)
    (la, ga), (lb, gb) = split_domain(le, ge, Nx - min_size)
    assert orthonormal(la, ga) and orthonormal(lb, gb)
    assert np.abs(np.vstack([la.full(), lb.full()]) - le.full()).max() < exact
    print(f"rank deficient child: max|f| right child {np.abs(lb.full()).max():.1e}, "
          "still orthonormal")

    # 5) wrong input is rejected
    for bad in (lambda: split_domain(lr, grid, 1),
                lambda: split_domain(lr, grid, Nx - 1),
                lambda: merge_domains(lb, gb, la, ga)):  # wrong order
        try:
            bad()
        except AssertionError:
            pass
        else:
            raise RuntimeError("bad input was not rejected")

    # 6) dynamic: 1 domain until t_s, split into 2, continue until t_f.
    # Compare against 1 and 2 domains for the whole time, the split run should be
    # as close to them as they are to each other (all are DLR + DD approximations).
    t_s, t_f = 0.2, 0.4
    lrs_s, grids_s = run(1, t_s)
    lrs_c, grids_c = map(list, zip(*split_domain(lrs_s[0], grids_s[0], drop_tol=drop_tol)))
    rngs = [np.random.default_rng([1, i]) for i in range(2)]
    timers = [PhaseTimer() for _ in range(2)]
    t = t_s
    n_steps = round((t_f - t_s) / dt)
    for _ in range(n_steps):
        block_step(lrs_c, grids_c, rngs, timers, t, dt, tol_sing_val, drop_tol, beam)
        t += dt
    # the reference runs do the same steps (integrate_serial cuts the last dt)
    t_ref = t
    f_split = np.vstack([l.full() for l in lrs_c])
    f1 = np.vstack([l.full() for l in run(1, t_ref)[0]])
    f2 = np.vstack([l.full() for l in run(2, t_ref)[0]])
    d_1_2, d_s_1, d_s_2 = (l2(x - y, grid) / l2(f1, grid)
                           for x, y in ((f1, f2), (f_split, f1), (f_split, f2)))
    print(f"t={t_ref:.3f}, relative L2 differences: 1 vs 2 domains {d_1_2:.1e}, "
          f"split vs 1 {d_s_1:.1e}, split vs 2 {d_s_2:.1e}, "
          f"ranks after split run {[l.r for l in lrs_c]}")
    assert max(d_s_1, d_s_2) < 10 * max(d_1_2, 1e-6)

    print("imbalance([1, 1, 1]) =", imbalance([1, 1, 1]),
          ", imbalance([2, 1, 1]) =", round(imbalance([2, 1, 1]), 3))
    assert imbalance([1, 1, 1]) == 0 and np.isclose(imbalance([2, 1, 1]), 0.5)

    print("All checks passed")
