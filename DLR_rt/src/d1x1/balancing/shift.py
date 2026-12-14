r"""
Strategy 3: move the interfaces between neighbouring ranks by whole grid rows.

Every rank keeps its subdomains (best: one per rank, the cheapest layout, because
every subdomain has a fixed cost of ~0.9 ms per step). To balance, the donor cuts a
slice of rows off its edge subdomain (geometry.split_domain) and sends it to the
neighbour, which glues it to its own edge subdomain (merge_domains):

    rank k:   [ ...... | s rows ]      rank k+1:  [ ........ ]
                         \_______________________^
    rank k:   [ ...... ]               rank k+1:  [ s rows ........ ]

The number of subdomains, the owners, rngs and timers stay the same, only the
geometry changes. How many rows: plan_shifts, from the measured busy times and the
calibrated cost model (cost of one row). Not bit-identical to serial.

    bal = ShiftBalancer(comm, bounds, every=50, drop_tol=1e-7)
    local = integrate(subs, t_f, dt, comm=comm, balancer=bal)
"""
import numpy as np

from DLR_rt.src.d1x1.balancing.base import BaseBalancer
from DLR_rt.src.d1x1.balancing.costmodel import CostModel, calibrate
from DLR_rt.src.d1x1.balancing.geometry import merge_domains, split_domain


def plan_shifts(load, edge, cost, Nmu: int, eps: float = 0.05, damping: float = 0.3,
                max_frac: float = 0.5, min_size: int = 16) -> list[int]:
    """
    Rows to move across every interface k (between rank k and k + 1), + = to the right.

    load: busy seconds per step of every rank. edge[k]: dict of rank k with
    n (subdomains), Nx_first/r_first/w_first and Nx_last/r_last/w_last of its first
    and last subdomain (w = busy seconds per step). cost: costmodel.CostModel (its
    plain fallback works too, only ratios are used).

    The work that has to cross interface k for equal loads is the prefix excess
    T_k = sum_{i <= k} (load_i - mean), exact for a chain. It is converted to rows
    with the cost of one row of the donor's edge subdomain, cost.row_share times its
    measured weight. damping < 1: the receiver's rank may grow and the load moves
    with the solution, without damping the interfaces oscillate (measured on the
    beam: damping 0.7 moved 4.5x more rows than 0.3 and was slower).

    Constraints: the slice needs >= r rows (split_domain), the donor keeps
    >= max(min_size, r) rows, at most max_frac of it moves per round, and the merged
    rank r_donor + r_receiver must fit into Nmu. Nothing moves if the largest load is
    below (1 + eps) * mean.
    """
    load = np.asarray(load, dtype=float)
    p = len(load)
    rows = [0] * (p - 1)
    if load.max() <= (1 + eps) * load.mean():
        return rows
    T = np.cumsum(load - load.mean())[:-1]
    for k, Tk in enumerate(T):
        donor, side, recv, rside = (k, "last", k + 1, "first") if Tk > 0 else \
                                   (k + 1, "first", k, "last")
        e = edge[donor]
        Nx, r, w = e[f"Nx_{side}"], e[f"r_{side}"], e[f"w_{side}"]
        per_row = w * cost.row_share(Nx, r)
        s = int(damping * abs(Tk) / per_row) if per_row > 0 else 0
        s = min(s, int(max_frac * Nx), Nx - max(min_size, r))
        if s < max(r, 2) or r + edge[recv][f"r_{rside}"] > Nmu:
            s = 0
        rows[k] = s if Tk > 0 else -s
    # a single subdomain that gives on both sides has to keep min_size rows
    for k in range(1, p - 1):
        e = edge[k]
        give_l, give_r = max(0, -rows[k - 1]), max(0, rows[k])
        if e["n"] == 1 and give_l and give_r and \
                e["Nx_first"] - give_l - give_r < max(min_size, e["r_first"]):
            rows[k] = 0  # keep the left one, the next round does the rest
    return rows


def apply_shifts(comm, subs, rows: list[int], drop_tol: float | None):
    """
    Move the rows: the donor splits its edge subdomain, the slice goes to the
    neighbour (one alltoall, only neighbours get something), which glues it on.
    subs are changed in place and returned; the last rank_hist entry is updated.
    """
    rank, p = comm.Get_rank(), comm.Get_size()
    send = [[] for _ in range(p)]
    if rank < p - 1 and rows[rank] > 0:  # give to the right: last subdomain
        s = subs[-1]
        (s.lr, s.grid), piece = split_domain(s.lr, s.grid, s.Nx - rows[rank], drop_tol)
        send[rank + 1].append(("from_left", piece))
    if rank > 0 and rows[rank - 1] < 0:  # give to the left: first subdomain
        s = subs[0]
        piece, (s.lr, s.grid) = split_domain(s.lr, s.grid, -rows[rank - 1], drop_tol)
        send[rank - 1].append(("from_right", piece))
    for side, (lr, g) in (x for part in comm.alltoall(send) for x in part):
        if side == "from_left":  # in front of my first subdomain
            s = subs[0]
            s.lr, s.grid = merge_domains(lr, g, s.lr, s.grid, drop_tol)
        else:                    # behind my last subdomain
            s = subs[-1]
            s.lr, s.grid = merge_domains(s.lr, s.grid, lr, g, drop_tol)
    for s in subs:
        s.rank_hist[-1] = s.r
    return subs


class ShiftBalancer(BaseBalancer):
    """
    Parameters (plus every of BaseBalancer)
    ----------
    eps : float
        Tolerated imbalance, nothing moves below (1 + eps) * mean load.
    damping : float
        Fraction of the computed transfer that is moved per round.
    max_frac : float
        At most this fraction of an edge subdomain moves per round.
    min_size : int
        Grid points a donor keeps at least (and at least its rank).
    drop_tol : float or None
        Truncation of the slices and the glued subdomains, None = exact.
    """
    name = "shift"

    def __init__(self, comm, bounds, eps: float = 0.05, damping: float = 0.3,
                 max_frac: float = 0.5, min_size: int = 16,
                 drop_tol: float | None = 1e-6, **kw):
        super().__init__(comm, bounds, eps=eps, **kw)
        assert eps >= 0 and 0 < damping <= 1 and 0 < max_frac < 1
        self.damping, self.max_frac = damping, max_frac
        self.min_size, self.drop_tol = min_size, drop_tol
        self.cost: CostModel | None = None
        self.shifts = []  # (t, interface k, rows; + = from rank k to k + 1)

    def rebalance(self, t, subs, w):
        Nmu = subs[0].grid.Nmu
        self.cost = self.cost or CostModel(Nmu)
        calibrate(self.comm, self.cost, subs, w, self.n_steps)
        first, last = subs[0], subs[-1]
        edge = dict(n=len(subs), Nx_first=first.Nx, r_first=first.r,
                    w_first=float(w[0]), Nx_last=last.Nx, r_last=last.r,
                    w_last=float(w[-1]))
        allr = self.comm.allgather((float(w.sum()), edge))
        rows = plan_shifts([ld for ld, _ in allr], [e for _, e in allr], self.cost, Nmu,
                           self.eps, self.damping, self.max_frac, self.min_size)
        if any(rows):
            subs = apply_shifts(self.comm, subs, rows, self.drop_tol)
            self.shifts += [(t, k, int(s)) for k, s in enumerate(rows) if s]
        return subs, 0  # no subdomain changes its owner

    def extra(self):
        coef = None if self.cost is None or self.cost.coef is None \
            else [float(c) for c in self.cost.coef]
        return dict(damping=self.damping, max_frac=self.max_frac,
                    min_size=self.min_size, drop_tol=self.drop_tol,
                    n_shifts=len(self.shifts),
                    rows_moved=int(sum(abs(s[2]) for s in self.shifts)),
                    shifts=self.shifts, cost_coef=coef)
