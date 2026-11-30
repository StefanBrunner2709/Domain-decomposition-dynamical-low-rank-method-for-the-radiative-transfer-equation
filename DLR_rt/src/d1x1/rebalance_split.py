"""
Implementation of a rebalancing based on splitting one
existing subdomains into further parts

Three layers, no MPI in here (balancer.SplitBalancer does the communication):
    split_domain / merge_domains   exact operations on one low-rank factorisation
    split_local / merge_local      the same on the per-domain lists of one rank
    plan_splits / plan_merges      decisions from the global weights, run identically
                                   on every rank, so no extra communication is needed
"""

import numpy as np

from DLR_rt.src.d1x1.domains import PhaseTimer
from DLR_rt.src.d1x1.lowrank import LR, drop_basis
from DLR_rt.src.d1x1.partition import balanced_bounds, block_costs, max_block
from DLR_rt.src.grid import Grid_1x1d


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

### Per-domain lists of one rank
# domains: dict "lrs", "grids", "rngs", "timers", "rank_hist" of lists, left to right
# (the same dict that mpi.integrate_mpi hands to the balancer).

def split_local(domains: dict, j: int, m: int | None = None,
                drop_tol: float | None = None):
    """
    Split the local domain j into two at grid point m, update all per-domain lists.

    rank_hist: both children inherit the history of the parent (every row keeps
    len(time) entries), the last entry (the current time) is the child's own rank.
    rngs: the left child keeps the generator of the parent, the right one gets a new
    one drawn from it. Deterministic, and it moves with its domain like every rng.
    timers: the left child keeps the timer of the parent, the right one starts new.
    """
    d = domains
    (la, ga), (lb, gb) = split_domain(d["lrs"][j], d["grids"][j], m, drop_tol)
    hist, rng, tm = d["rank_hist"][j], d["rngs"][j], d["timers"][j]
    rng_right = np.random.default_rng(int(rng.integers(2**63)))
    d["lrs"][j:j + 1] = [la, lb]
    d["grids"][j:j + 1] = [ga, gb]
    d["rngs"][j:j + 1] = [rng, rng_right]
    d["rank_hist"][j:j + 1] = [[*hist[:-1], la.r], [*hist[:-1], lb.r]]
    d["timers"][j:j + 1] = [tm, PhaseTimer()]


def merge_local(domains: dict, j: int, drop_tol: float | None = None,
                merged: tuple[LR, Grid_1x1d] | None = None):
    """
    Merge the local domains j and j+1 (both on this rank), update all lists.

    merged: the result of merge_domains for this pair if it is already computed
    (e.g. to check the merged rank before deciding), else it is computed here.
    rank_hist: elementwise max of both histories, last entry the merged rank.
    rngs: the generator of the left one. timers: summed into the left one.
    """
    d = domains
    lm, gm = merged if merged is not None else merge_domains(
        d["lrs"][j], d["grids"][j], d["lrs"][j + 1], d["grids"][j + 1], drop_tol)
    hist = [max(a, b) for a, b in zip(d["rank_hist"][j], d["rank_hist"][j + 1])]
    hist[-1] = lm.r
    tm, tm_b = d["timers"][j], d["timers"][j + 1]
    for k, v in tm_b.times.items():
        tm.times[k] = tm.times.get(k, 0.0) + v
    for k, v in tm_b.mem_peak.items():
        tm.mem_peak[k] = max(tm.mem_peak.get(k, 0), v)
    d["lrs"][j:j + 2] = [lm]
    d["grids"][j:j + 2] = [gm]
    d["rngs"][j:j + 2] = [d["rngs"][j]]
    d["rank_hist"][j:j + 2] = [hist]
    d["timers"][j:j + 2] = [tm]


### Planning, no communication: every rank gets the same global arrays and decides
# the same. w, Nx, r: weight, grid points and current rank of every global domain.

def model_cost(Nx, Nmu, r):
    """Cost model of one step, (Nx + Nmu) r^2 + r^3, as partition.model_weights."""
    r = np.asarray(r, dtype=float)
    return (np.asarray(Nx, dtype=float) + Nmu) * r**2 + r**3


def _cost(cost, Nmu: int):
    """cost(Nx, r) of a subdomain: the given one (calibrated) or the plain model."""
    return cost if cost is not None else (lambda Nx, r: model_cost(Nx, Nmu, r))


def child_weight(w: float, Nx: int, r: int, Nx_c: int, r_c: int, Nmu: int,
                 cost=None) -> float:
    """
    Estimated weight of a child (Nx_c points, rank r_c) of a parent with weight w.

    The parent's weight scaled with the cost model, w cost(child) / cost(parent).
    cost: cost(Nx, r), e.g. the calibrated costmodel.CostModel; None = the plain
    model. For model weights this is exactly cost(child); for measured weights it
    keeps the measured level. The two children together cost more than the parent
    (the fixed cost and the Nmu r^2 + r^3 part are paid twice), a split is not free.
    """
    c = _cost(cost, Nmu)
    return float(w * c(Nx_c, r_c) / c(Nx, r))


def merged_weight(w_a: float, w_b: float, Nx_a: int, r_a: int, Nx_b: int, r_b: int,
                  r_m: int, Nmu: int, cost=None) -> float:
    """
    Estimated weight of the merge of a and b with the (truncated) merged rank r_m.

    (w_a + w_b) cost(merged) / (cost(a) + cost(b)), exactly cost(merged) for model
    weights; cost as in child_weight. Merging only pays if r_m stays close to
    max(r_a, r_b); without truncation r_m = r_a + r_b and the merged domain is much
    more expensive.
    """
    c = _cost(cost, Nmu)
    cost_ab = c(Nx_a, r_a) + c(Nx_b, r_b)
    return float((w_a + w_b) * c(Nx_a + Nx_b, r_m) / cost_ab)


def can_split(Nx: int, r: int, min_size: int) -> bool:
    """Both halves of a split at Nx // 2 have >= min_size, >= 2 and >= r points."""
    return Nx // 2 >= max(min_size, r, 2)


def plan_splits(w, Nx, r, p: int, Nmu: int, eps: float, min_size: int,
                max_new: int, min_gain: float = 0.0, cost=None) -> list[int]:
    """
    Global indices of the domains to split (in the middle) this round, sorted.

    Greedy: as long as the best contiguous split (balanced_bounds) has a largest
    block above (1 + eps) * mean, split the heaviest splittable domain in that
    largest block, children estimated with child_weight (rank of the parent).
    Every domain is split at most once per round (no grandchildren), at most
    max_new splits. Splits that do not help right away are allowed (two halves of
    a block may be needed), at the end only the shortest prefix with the smallest
    bottleneck is kept, and only if it lowers the bottleneck by more than min_gain.
    cost: cost(Nx, r) for the children (calibrated model), None = plain model.
    """
    w, Nx, r = list(map(float, w)), list(map(int, Nx)), list(map(int, r))
    orig = list(range(len(w)))  # original index, -1 for a child of this round
    bounds = balanced_bounds(w, p)
    start = best = max_block(w, bounds)
    todo, n_keep = [], 0
    while len(todo) < max_new and max_block(w, bounds) > (1 + eps) * sum(w) / p:
        k = int(np.argmax(block_costs(w, bounds)))
        cand = [i for i in range(bounds[k], bounds[k + 1])
                if orig[i] >= 0 and can_split(Nx[i], r[i], min_size)]
        if not cand:
            break
        i = max(cand, key=lambda i: w[i])
        m = Nx[i] // 2
        children = [child_weight(w[i], Nx[i], r[i], n, r[i], Nmu, cost=cost)
                    for n in (m, Nx[i] - m)]
        todo.append(orig[i])
        w[i:i + 1], Nx[i:i + 1] = children, [m, Nx[i] - m]
        r[i:i + 1], orig[i:i + 1] = [r[i], r[i]], [-1, -1]
        bounds = balanced_bounds(w, p)
        if max_block(w, bounds) < best:
            best, n_keep = max_block(w, bounds), len(todo)
    if best > (1 - min_gain) * start:
        return []
    return sorted(todo[:n_keep])


def plan_merges(w, Nx, r, bounds: list[int], Nmu: int, frac: float,
                protected=()) -> list[int]:
    """
    Global indices j of the candidate pairs (j, j + 1) to merge this round, sorted.

    Only neighbours on the same rank (inside one block of bounds), so no data moves
    and every rank keeps its outer domains (exchange partners). A pair is a
    candidate if its summed weight is below frac * mean block cost and the merged
    rank before truncation r_j + r_j+1 fits into Nmu. Pairs do not overlap, greedy
    left to right. protected: indices that must not be merged (children of this
    round). The owner still checks the merged rank (accept_merge), the merged
    domain can be much more expensive than the two parts.
    """
    w = np.asarray(w, dtype=float)
    target = w.sum() / (len(bounds) - 1)
    protected = set(protected)
    pairs = []
    for lo, hi in zip(bounds, bounds[1:]):
        j = lo
        while j < hi - 1:
            if (j not in protected and j + 1 not in protected
                    and w[j] + w[j + 1] < frac * target and r[j] + r[j + 1] <= Nmu):
                pairs.append(j)
                j += 2
            else:
                j += 1
    return pairs


def accept_merge(w_merged: float, w_a: float, w_b: float, block: float,
                 limit: float, cap: float) -> bool:
    """
    Accept a merge on the owner, after the merged rank is known.

    The merged domain is still cheap (w_merged < cap = frac * mean block) and the
    block of this rank (cost block before the merge) does not become more expensive
    than limit (the slowest block), so a merge never slows down the slowest rank.
    """
    return w_merged < cap and block + w_merged - w_a - w_b <= limit


def bounds_after_splits(bounds: list[int], todo) -> list[int]:
    """Bounds in the new numbering after the domains todo are split into two."""
    return [int(b + sum(g < b for g in todo)) for b in bounds]


def bounds_after_merges(bounds: list[int], pairs) -> list[int]:
    """Bounds in the new numbering after the pairs (j, j + 1) are merged."""
    return [int(b - sum(j < b for j in pairs)) for b in bounds]


def children_of(todo) -> list[int]:
    """Indices of the children (new numbering) of the split domains todo (sorted)."""
    return [g + k + c for k, g in enumerate(todo) for c in (0, 1)]


if __name__ == "__main__":
    # Checks: split / merge are exact without truncation, keep the orthonormality,
    # the truncation error is bounded by drop_tol, and a run that is split in the
    # middle of the time integration stays close to the runs without a split.
    from DLR_rt.src.d1x1.domains import block_step, integrate_serial, setup_domains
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
