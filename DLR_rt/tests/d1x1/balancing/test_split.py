"""
Tests for DLR_rt/src/d1x1/balancing/split.py: plan_splits (pure), SplitBalancer.step
on fake processes with controlled busy times, and a full run. Not bit-identical to
serial (the decomposition changes), only close to it.
"""
import json

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing.costmodel import CostModel, complexity_cost
from DLR_rt.src.d1x1.balancing.split import SplitBalancer, plan_splits
from DLR_rt.src.d1x1.domains import setup
from DLR_rt.tests.d1x1.conftest import (
    TOL,
    add_busy,
    glued,
    orthonormal,
    rel_l2,
    run,
    run_procs,
    run_ranks,
    subs_of,
    synthetic,
)


### plan_splits

def plan(w, Nx, r, p=2, eps=0.1, min_size=8, max_new=10, Nmu=32):
    return plan_splits(w, Nx, r, p, eps, min_size, max_new, CostModel(Nmu))


def test_plan_balanced_needs_nothing():
    Nx, r = [256] * 4, [5] * 4
    w = complexity_cost(Nx, 32, r)
    todo, w_new = plan(w, Nx, r)
    assert todo == [] and np.array_equal(w_new, w)


def test_plan_heavy_domain():
    """A subdomain heavier than all others together is split, children estimated."""
    Nx, r = [256] * 4, [30, 5, 5, 5]
    w = complexity_cost(Nx, 32, r)
    todo, w_new = plan(w, Nx, r)
    child = CostModel(32).scale(w[0], 256, 30, 128, 30)
    assert todo == [0] and np.allclose(w_new, [child, child, *w[1:]])
    assert plan(w, Nx, r, p=4)[0] == [0]  # every subdomain at most once per round


@pytest.mark.parametrize("kw", [dict(max_new=0), dict(min_size=129), dict(Nx=[40] * 4)])
def test_plan_limits(kw):
    Nx, r = kw.pop("Nx", [256] * 4), [30, 5, 5, 5]
    assert plan(complexity_cost(Nx, 32, r), Nx, r, **kw)[0] == []


def test_plan_two_splits_needed():
    """
    Three equal subdomains on 2 processes (2 : 1). One split alone does not help,
    two do (1.5 : 1.5). 25 % gain: kept for eps = 0.05, not for eps = 0.3.
    """
    Nx, r = [1000] * 3, [1] * 3
    w = complexity_cost(Nx, 1, r)
    assert plan(w, Nx, r, eps=0.05, Nmu=1)[0] == [0, 1]
    assert plan(w, Nx, r, eps=0.05, max_new=1, Nmu=1)[0] == []
    assert plan(w, Nx, r, eps=0.3, Nmu=1)[0] == []


### SplitBalancer.step on fake processes

def run_split(start, lrs, grids, steps, busy, **kw):
    """busy(step, subs): seconds per local subdomain added before every step."""
    def fn(comm):
        k = comm.Get_rank()
        bal = SplitBalancer(comm, start, **kw)
        subs = subs_of(lrs[start[k]:start[k + 1]], grids[start[k]:start[k + 1]],
                       first=start[k])
        for step in steps:
            add_busy(subs, busy(step, subs))
            subs = bal.step(step, 0.01 * step, subs)
        return bal, subs
    return run_procs(len(start) - 1, fn)


def consistent(out, lrs, grids, f_tol):
    """Same bounds everywhere, local counts, histories, grid and f preserved."""
    bounds = out[0][0].bounds
    for k, (bal, subs) in enumerate(out):
        assert bal.bounds == bounds and len(subs) == bounds[k + 1] - bounds[k]
        assert all(len(s.rank_hist) == 3 and s.rank_hist[-1] == s.r for s in subs)
    subs = [s for _, local in out for s in local]
    f_new, X_new = glued([s.lr for s in subs], [s.grid for s in subs])
    f, X = glued(lrs, grids)
    assert np.array_equal(X_new, X) and np.abs(f_new - f).max() <= f_tol
    assert all(orthonormal(s.lr, s.grid) for s in subs)
    json.dumps(out[0][0].summary())
    return subs


def model_busy(step, subs):
    """Busy seconds exactly as the complexity model (deterministic)."""
    return [1e-6 * float(complexity_cost(s.Nx, s.grid.Nmu, s.r)) for s in subs]


def test_step_splits_heavy_domain():
    """The heavy left subdomain (rank 20) is split, one half moves to process 1."""
    lrs, grids = synthetic()
    out = run_split([0, 1, 4], lrs, grids, [1], model_busy, every=1, drop_tol=TOL,
                    min_size=8)
    subs = consistent(out, lrs, grids, f_tol=1e-6)
    bal = out[0][0]
    assert [sp[1:] for sp in bal.splits] == [(0, 256, 20)]
    assert bal.bounds == [0, 1, 5] and bal.n_moved == 1
    assert bal.layout == [(0.0, [256] * 4, [0, 1, 4]),
                          (0.01, [128, 128, 256, 256, 256], [0, 1, 5])]
    assert [s.r for s in subs] == [20, 20, 5, 5, 5]
    s = bal.summary()
    assert (s["name"], s["n_splits"], s["n_domains"], s["cost_coef"]) == \
        ("split", 1, 5, None)


def test_step_measured_weights():
    """
    The measured times decide: subdomain 2 is 10 times slower, although all four
    are equal. In the second window all are equal: no further split.
    """
    subs0 = setup(512, 32, 5, 4)
    lrs, grids = [s.lr for s in subs0], [s.grid for s in subs0]
    x2 = grids[2].X[0]

    def busy(step, subs):
        return [10.0 if step == 1 and s.grid.X[0] == x2 else 1.0 for s in subs]

    out = run_split([0, 2, 4], lrs, grids, [1, 2], busy, every=1, drop_tol=None,
                    min_size=8)
    consistent(out, lrs, grids, f_tol=1e-12)
    bal = out[0][0]
    assert [sp[1:3] for sp in bal.splits] == [(2, 128)]
    # [1, 1 | 10 -> ~6, ~6, 1] -> [1, 1, 6 | 6, 1]
    assert bal.history[1] == (0.01, [0, 3, 5]) and bal.bounds == [0, 3, 5]
    assert bal.n_rebalances == 2


def test_step_only_every_k_and_max_domains():
    lrs, grids = synthetic()
    for bal, _ in run_split([0, 1, 4], lrs, grids, [0, 1, 2], model_busy, every=3):
        assert bal.n_rebalances == 0 and bal.bounds == [0, 1, 4]
    for bal, _ in run_split([0, 1, 4], lrs, grids, [1], model_busy, every=1,
                            max_domains=4):
        assert bal.splits == [] and bal.bounds == [0, 1, 4]


### Full run on fake processes

def test_integrate_close_to_serial():
    """Measured times in threads are noisy: only consistency and close to serial."""
    kw = dict(Nx=256, Nmu=32, t_f=0.2)
    res = run_ranks(3, n=6, balance=dict(strategy="split", every=10, drop_tol=TOL,
                                         min_size=8), **kw)
    ref = run(6, **kw)
    assert np.array_equal(np.concatenate([g.X for g in res.grids]),
                          np.concatenate([g.X for g in ref.grids]))
    assert all(len(h) == len(ref.time) for h in res.rank_hist)
    assert [g.Nx for g in res.grids] == res.balance["layout"][-1][1]
    assert res.balance["n_domains"] == res.n_domains >= 6
    assert rel_l2(res.f(), ref.f()) < 1e-3
