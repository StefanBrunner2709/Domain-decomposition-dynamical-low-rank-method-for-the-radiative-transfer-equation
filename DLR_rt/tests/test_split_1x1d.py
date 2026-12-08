"""
Tests for DLR_rt/src/d1x1/balancing/split.py (SplitBalancer).

    plan_splits / split_weights   the decisions, pure functions without MPI
    SplitBalancer.step            on fake ranks in threads, real subdomains,
                                  controlled busy times
    integrate_mpi + SplitBalancer full run on fake ranks, compared with serial

Unlike reassign the split runs are not bit-identical to serial (the decomposition
changes), they have to stay close to it. The real MPI run is `mpi.py 3 split`.
"""
import json

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from DLR_rt.src.d1x1.balancing.costmodel import CostModel, plain_cost  # noqa: E402
from DLR_rt.src.d1x1.balancing.split import (  # noqa: E402
    SplitBalancer,
    can_split,
    plan_splits,
    split_weights,
)
from DLR_rt.src.d1x1.domains import setup_domains  # noqa: E402
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.mpi import integrate_mpi  # noqa: E402
from DLR_rt.tests.balancing_helpers import (  # noqa: E402
    EXACT,
    TOL,
    add_busy,
    glued,
    glued_subs,
    l2,
    orthonormal,
    run_procs,
    run_serial,
    subs_of,
    synthetic,
)

### Planning

def test_can_split():
    assert can_split(32, 5, 16) and not can_split(31, 5, 16)
    assert not can_split(64, 33, 16)       # halves smaller than the rank
    assert not can_split(3, 1, 0)          # halves need at least 2 points


def test_split_weights():
    cm = CostModel(32)
    w = split_weights([3.0, 1.0, 2.0], [128, 64, 64], [10, 5, 5], [0, 2], cm)
    assert len(w) == 5 and w[2] == 1.0
    assert w[0] == w[1] == cm.scale(3.0, 128, 10, 64, 10)
    assert w[3] == w[4] == cm.scale(2.0, 64, 5, 32, 5)


def test_plan_splits_balanced_needs_nothing():
    Nx, r = [256] * 4, [5] * 4
    w = plain_cost(Nx, 32, r)
    assert plan_splits(w, Nx, r, p=2, eps=0.1, min_size=8, max_new=10,
                       cost=CostModel(32)) == []


def test_plan_splits_heavy_domain():
    """A subdomain heavier than all others together is split, the bottleneck drops."""
    Nx, r, cm = [256] * 4, [30, 5, 5, 5], CostModel(32)
    w = plain_cost(Nx, 32, r)
    kw = dict(eps=0.1, cost=cm)
    assert plan_splits(w, Nx, r, p=2, min_size=8, max_new=10, **kw) == [0]
    # each subdomain at most once per round: 4 ranks would want more, still [0]
    assert plan_splits(w, Nx, r, p=4, min_size=8, max_new=10, **kw) == [0]
    # limits
    assert plan_splits(w, Nx, r, p=2, min_size=8, max_new=0, **kw) == []
    assert plan_splits(w, Nx, r, p=2, min_size=129, max_new=10, **kw) == []
    assert plan_splits(w, [40] * 4, r, p=2, min_size=8, max_new=10, **kw) == []


def test_plan_splits_two_steps_needed():
    """
    Three equal subdomains on 2 ranks (blocks 2 : 1). One split alone does not help,
    two do (blocks 1.5 : 1.5): both kept with max_new >= 2, nothing with max_new 1.
    """
    Nx, r, cm = [1000] * 3, [1] * 3, CostModel(1)  # a child costs almost half
    w = plain_cost(Nx, 1, r)
    kw = dict(p=2, min_size=8, cost=cm)
    assert plan_splits(w, Nx, r, eps=0.05, max_new=10, **kw) == [0, 1]
    assert plan_splits(w, Nx, r, eps=0.05, max_new=1, **kw) == []
    # 2 : 1 -> 1.5 : 1.5 is a gain of 25 %, below eps = 0.3 it is not worth it
    assert plan_splits(w, Nx, r, eps=0.3, max_new=10, **kw) == []


### SplitBalancer.step on fake ranks, real subdomains, no time steps

def run_split_balancer(p, start, lrs, grids, steps, busy, **kw):
    """
    SplitBalancer.step on p fake ranks, every rank starts with its slice of lrs,
    grids. busy(step, subs) -> busy seconds per local subdomain since the last step.
    """
    def fn(comm):
        rank = comm.Get_rank()
        bal = SplitBalancer(comm, start, **kw)
        subs = subs_of(lrs[start[rank]:start[rank + 1]],
                       grids[start[rank]:start[rank + 1]], first=start[rank])
        for step in steps:
            add_busy(subs, busy(step, subs))
            subs = bal.step(step, 0.01 * step, subs)
        return bal, subs
    return run_procs(p, fn)


def check_consistent(out, lrs, grids, f_tol):
    """Same bounds everywhere, matching local counts, geometry and f preserved."""
    bounds = out[0][0].bounds
    for rank, (bal, subs) in enumerate(out):
        assert bal.bounds == bounds and len(subs) == bounds[rank + 1] - bounds[rank]
        assert all(len(s.rank_hist) == len(subs[0].rank_hist) for s in subs)
        assert all(s.rank_hist[-1] == s.r for s in subs)
    subs = [s for _, local in out for s in local]
    f_new, X_new = glued_subs(subs)
    f, X = glued(lrs, grids)
    assert np.array_equal(X_new, X) and np.abs(f_new - f).max() <= f_tol
    assert all(orthonormal(s.lr, s.grid) for s in subs)
    json.dumps(out[0][0].summary())  # goes into the benchmark JSON
    return subs


def model_busy(step, subs):
    """Busy seconds that follow the plain model exactly (deterministic)."""
    return [1e-6 * float(plain_cost(s.Nx, s.grid.Nmu, s.r)) for s in subs]


def test_step_splits_heavy_domain():
    """The heavy left subdomain (rank 20) is split, one half moves to rank 1."""
    lrs, grids = synthetic()
    out = run_split_balancer(2, [0, 1, 4], lrs, grids, steps=[1], busy=model_busy,
                             every=1, drop_tol=TOL, min_size=8)
    subs = check_consistent(out, lrs, grids, f_tol=1e-6)
    bal = out[0][0]
    assert [sp[1:] for sp in bal.splits] == [(0, 256, 20)]
    assert bal.n_domains == 5 and bal.bounds == [0, 1, 5] and bal.n_moved == 1
    assert bal.layout == [(0.0, [256] * 4, [0, 1, 4]),
                          (0.01, [128, 128, 256, 256, 256], [0, 1, 5])]
    assert [s.r for s in subs] == [20, 20, 5, 5, 5]
    s = bal.summary()
    assert s["name"] == "split" and s["n_splits"] == 1 and s["cost_coef"] is None


def test_step_measured_weights():
    """
    The measured busy times decide: subdomain 2 is slow, although the four are
    equal in size and rank. In the second window all are equal again; the busy
    time of the first window must not count any more (no further split).
    """
    grids, lrs, _ = setup_domains(512, 32, 5, 4)
    x2 = grids[2].X[0]

    def busy(step, subs):
        if step == 1:  # global subdomain 2 is 10 times slower
            return [10.0 if s.grid.X[0] == x2 else 1.0 for s in subs]
        return [1.0] * len(subs)

    out = run_split_balancer(2, [0, 2, 4], lrs, grids, steps=[1, 2], busy=busy,
                             every=1, drop_tol=None, min_size=8)
    check_consistent(out, lrs, grids, f_tol=EXACT)
    bal = out[0][0]
    assert [sp[1:3] for sp in bal.splits] == [(2, 128)]  # only in the first window
    # [1, 1 | 10 -> ~6, ~6, 1] -> [1, 1, 6 | 6, 1]
    assert bal.history[1] == (0.01, [0, 3, 5])
    assert bal.bounds == [0, 3, 5] and len(bal.events) == 2


def test_step_only_every_k_and_limits():
    lrs, grids = synthetic()
    out = run_split_balancer(2, [0, 1, 4], lrs, grids, steps=[0, 1, 2],
                             busy=model_busy, every=3)
    assert all(b.events == [] and b.bounds == [0, 1, 4] for b, _ in out)
    # max_domains reached: no split, the heavy subdomain stays alone
    out = run_split_balancer(2, [0, 1, 4], lrs, grids, steps=[1], busy=model_busy,
                             every=1, max_domains=4)
    assert all(b.splits == [] and b.bounds == [0, 1, 4] for b, _ in out)


### Full run: integrate_mpi on fake ranks (ThreadComm has Sendrecv)

def test_integrate_mpi_with_splits_close_to_serial():
    """
    Beam on 3 ranks, 6 subdomains. Timing in threads is noisy, so only
    consistency: grid and history intact, sizes match the layout, close to serial.
    """
    Nx, Nmu, n0, t_f = 256, 32, 6, 0.2

    def fn(comm):
        rank = comm.Get_rank()
        grids, lrs, rngs = setup_domains(Nx, Nmu, 5, n0)
        start = [0, 2, 4, 6]
        bal = SplitBalancer(comm, start, every=10, drop_tol=TOL, min_size=8)
        s = slice(start[rank], start[rank + 1])
        res = integrate_mpi(lrs[s], grids[s], rngs[s], t_f, 0.25 / (Nx + 1),
                            comm=comm, tol_sing_val=TOL, drop_tol=TOL, inflow=beam,
                            progress=False, balancer=bal)
        return res, bal

    out = run_procs(3, fn, timeout=120)
    res = [r for r, _ in out]
    bal = out[0][1]
    ser = run_serial(Nx, n0, t_f)
    f, X = glued([lr for x in res for lr in x.lrs], [g for x in res for g in x.grids])
    assert np.array_equal(X, np.concatenate([g.X for g in ser.grids]))
    assert all(len(h) == len(ser.time) for x in res for h in x.rank_hist)
    assert [g.Nx for x in res for g in x.grids] == bal.layout[-1][1]
    assert bal.n_domains == sum(len(x.lrs) for x in res) >= 3
    assert l2(f - ser.f(), ser.grids[0]) / l2(ser.f(), ser.grids[0]) < 1e-3
    assert len(res[0].busy_t) == len(bal.events)  # busy windows = update windows
