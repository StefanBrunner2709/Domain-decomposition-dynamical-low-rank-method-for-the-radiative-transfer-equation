"""
Tests for DLR_rt/src/d1x1/balancing/shift.py: plan_shifts (pure), apply_shifts and
ShiftBalancer.step on fake processes, and a full run. Not bit-identical to serial.
"""
import json

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing.shift import Edge, ShiftBalancer, apply_shifts, plan_shifts
from DLR_rt.tests.d1x1.conftest import (
    glued,
    orthonormal,
    rel_l2,
    run,
    run_procs,
    run_ranks,
    subs_of,
    synthetic,
)

NMU = 32


class RowCost:
    """Stub cost model: one row is the fraction `share` of its subdomain."""

    def __init__(self, share):
        self.share, self.Nmu = share, NMU

    def row_share(self, Nx, r):
        return self.share


def plan(load, Nx, r, share, **kw):
    """plan_shifts with one subdomain per process, its busy time = the load."""
    edges = [Edge(n, k, w) for n, k, w in zip(Nx, r, load)]
    return plan_shifts(load, [1] * len(load), edges, edges, RowCost(share), **kw)


### plan_shifts

def test_plan_balanced_moves_nothing():
    assert plan([1.0, 1.02, 0.99], [256] * 3, [10] * 3, 1 / 256) == [0, 0]
    assert plan([1.04, 0.96], [100] * 2, [5] * 2, 1e-3, eps=0.05) == [0]  # below eps


def test_plan_direction_and_size():
    """Process 0 has 0.5 too much: damping * 0.5 / (cost of a row) rows to the right."""
    rows = int(0.5 * 0.5 / (1.5 / 256))
    assert plan([1.5, 0.5], [256] * 2, [10] * 2, 1 / 256, damping=0.5) == [rows]
    assert plan([0.5, 1.5], [256] * 2, [10] * 2, 1 / 256, damping=0.5) == [-rows]


def test_plan_prefix_flows_on_a_chain():
    """
    Process 0 heavy, 1 and 2 light: work crosses both interfaces to the right
    (T_0 = 1, T_1 = 0.5). Process 1 is cheap per row, it hands on more rows for
    less work, capped by max_frac.
    """
    rows = plan([2.0, 0.5, 0.5], [512] * 3, [10] * 3, 1 / 512, damping=1.0,
                max_frac=0.9)
    assert rows == [256, int(0.9 * 512)]


@pytest.mark.parametrize("r, share, kw, rows", [
    (10, 1.0, dict(max_frac=0.3), 0),                 # slice smaller than the rank
    (10, 1e-3, dict(max_frac=0.3), 30),               # at most max_frac of the donor
    (10, 1e-3, dict(max_frac=0.9, min_size=40), 60),  # the donor keeps min_size
    (20, 1e-3, {}, 0),                                # merged rank 40 > Nmu
])
def test_plan_limits(r, share, kw, rows):
    assert plan([3.0, 0.1], [100] * 2, [r] * 2, share, damping=1.0, **kw) == [rows]


def test_plan_single_domain_giving_on_both_sides():
    """The middle process would give to both sides, but has to keep min_size rows."""
    rows = plan([0.1, 3.0, 0.1], [64] * 3, [5] * 3, 1e-3, damping=1.0, max_frac=0.9,
                min_size=16)
    assert rows[0] < 0 and rows[1] == 0 and 64 + rows[0] >= 16


### apply_shifts and step on fake processes

@pytest.mark.parametrize("rows", [[64], [-64], [40, -30], [40, 50]])
def test_apply_shifts_preserves_f(rows):
    """Exact without truncation: the same f and grid, one subdomain per process."""
    p = len(rows) + 1
    lrs, grids = synthetic(256 * p, NMU, ranks=(5,) * p, shared_V=True)

    def fn(comm):
        k = comm.Get_rank()
        return apply_shifts(comm, subs_of(lrs[k:k + 1], grids[k:k + 1]), rows, None)

    subs = [s for local in run_procs(p, fn) for s in local]
    f_new, X_new = glued([s.lr for s in subs], [s.grid for s in subs])
    f, X = glued(lrs, grids)
    assert np.array_equal(X_new, X) and np.abs(f_new - f).max() < 1e-12
    sizes = [256] * p
    for k, n in enumerate(rows):
        sizes[k], sizes[k + 1] = sizes[k] - n, sizes[k + 1] + n
    assert [s.Nx for s in subs] == sizes
    assert all(s.rank_hist[-1] == s.r and orthonormal(s.lr, s.grid) for s in subs)


def test_step_moves_rows_from_the_slow_process():
    lrs, grids = synthetic(1024, NMU, ranks=(5,) * 2, shared_V=True)

    def fn(comm):
        k = comm.Get_rank()
        bal = ShiftBalancer(comm, [0, 1, 2], every=10, drop_tol=1e-10)
        subs = bal.step(0, 0.0, subs_of(lrs[k:k + 1], grids[k:k + 1]))  # never at 0
        subs[0].timer.times["PSI"] = [3.0, 1.0][k]  # busy seconds in 10 steps
        return bal, bal.step(10, 0.1, subs)

    out = run_procs(2, fn)
    bal = out[0][0]
    (t, k, s), = bal.shifts
    assert (t, k) == (0.1, 0) and s > 0  # from process 0 to 1
    assert [local[0].Nx for _, local in out] == [512 - s, 512 + s]
    assert bal.layout == [(0.0, [512, 512], [0, 1, 2]),
                          (0.1, [512 - s, 512 + s], [0, 1, 2])]
    summary = bal.summary()
    assert (summary["name"], summary["rows_moved"], summary["n_moved"]) == \
        ("shift", s, 0)
    json.dumps(summary)


### Full run on fake processes

def test_integrate_close_to_serial():
    """Measured times in threads are noisy: only consistency and close to serial."""
    kw = dict(Nx=512, Nmu=NMU, t_f=0.3)
    res = run_ranks(2, n=2, balance=dict(strategy="shift", every=10, drop_tol=1e-7,
                                         min_size=8, eps=0.0), **kw)
    ref = run(2, **kw)
    assert np.array_equal(np.concatenate([g.X for g in res.grids]),
                          np.concatenate([g.X for g in ref.grids]))
    assert all(len(h) == len(ref.time) for h in res.rank_hist)
    assert [g.Nx for g in res.grids] == res.balance["layout"][-1][1]
    assert rel_l2(res.f(), ref.f()) < 1e-3
