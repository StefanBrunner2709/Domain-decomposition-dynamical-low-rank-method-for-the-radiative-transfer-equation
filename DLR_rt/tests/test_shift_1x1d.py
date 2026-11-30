"""
Tests for DLR_rt/src/d1x1/shift.py (InterfaceBalancer).

    plan_shifts          pure function: direction, size and limits of the transfers
    apply_shifts         on fake ranks (threads): geometry and f preserved
    InterfaceBalancer    step with controlled busy times, and full integrate_mpi runs

The real MPI run is the self-check `mpi.py 3 shift` in test_mpi_1x1d.
"""
import json

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from DLR_rt.src.d1x1.costmodel import CostModel  # noqa: E402
from DLR_rt.src.d1x1.domains import integrate_serial, setup_domains  # noqa: E402
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.mpi import integrate_mpi  # noqa: E402
from DLR_rt.src.d1x1.shift import (  # noqa: E402
    InterfaceBalancer,
    apply_shifts,
    plan_shifts,
    sizes_after_shifts,
)
from DLR_rt.tests.test_balancer_1x1d import run_ranks  # noqa: E402
from DLR_rt.tests.test_rebalance_split_1x1d import (  # noqa: E402
    domains_of,
    glued,
    orthonormal,
    synthetic,
)

Nmu = 32


class RowCost:
    """Stub cost model: every row costs the share `share` of its subdomain."""

    def __init__(self, share):
        self.share = share

    def row_share(self, Nx, r):
        return self.share


def edges(Nx, r, w, n=None):
    """edge dicts for ranks with one subdomain each (Nx, r, busy w per rank)."""
    n = n or [1] * len(Nx)
    return [dict(n=k, Nx_first=a, Nx_last=a, r_first=b, r_last=b, w_first=c, w_last=c)
            for a, b, c, k in zip(Nx, r, w, n)]


### plan_shifts

def test_plan_balanced_moves_nothing():
    load = [1.0, 1.02, 0.99]
    assert plan_shifts(load, edges([256] * 3, [10] * 3, load), RowCost(1 / 256),
                       Nmu) == [0, 0]


def test_plan_direction_and_size():
    """Rank 0 has 0.5 too much: 0.5 / (cost of a row) * damping rows to the right."""
    load = [1.5, 0.5]
    rows = plan_shifts(load, edges([256, 256], [10, 10], load), RowCost(1 / 256), Nmu,
                       damping=0.5)
    per_row = 1.5 / 256
    assert rows == [int(0.5 * 0.5 / per_row)] and rows[0] > 0
    # mirrored: rank 1 is heavy, rows go to the left
    rows = plan_shifts(load[::-1], edges([256, 256], [10, 10], load[::-1]),
                       RowCost(1 / 256), Nmu, damping=0.5)
    assert rows == [-int(0.5 * 0.5 / per_row)]


def test_plan_prefix_flows_on_a_chain():
    """
    Rank 0 heavy, ranks 1 and 2 light: work flows across both interfaces to the
    right (T_0 = 1, T_1 = 0.5). The rows follow from the donor's cost per row: rank 1
    is cheap per row, so it hands on more rows for less work (capped by max_frac).
    """
    load = [2.0, 0.5, 0.5]
    rows = plan_shifts(load, edges([512] * 3, [10] * 3, load), RowCost(1 / 512), Nmu,
                       damping=1.0, max_frac=0.9)
    assert rows == [256, int(0.9 * 512)]  # 1 / (2 / 512) rows, 0.5 / (0.5 / 512) capped


def test_plan_limits():
    load = [3.0, 0.1]
    kw = dict(damping=1.0)
    # at most max_frac of the donor, and it keeps >= max(min_size, r) rows
    rows = plan_shifts(load, edges([100, 100], [10, 10], load), RowCost(1.0), Nmu,
                       max_frac=0.3, **kw)
    assert rows == [0]  # 1.45 / 3 rows < r = 10: the slice would be smaller than r
    rows = plan_shifts(load, edges([100, 100], [10, 10], load), RowCost(1e-3), Nmu,
                       max_frac=0.3, **kw)
    assert rows == [30]
    rows = plan_shifts(load, edges([100, 100], [10, 10], load), RowCost(1e-3), Nmu,
                       max_frac=0.9, min_size=40, **kw)
    assert rows == [60]
    # merged rank r_donor + r_receiver > Nmu: nothing moves
    rows = plan_shifts(load, edges([100, 100], [20, 20], load), RowCost(1e-3), Nmu,
                       **kw)
    assert rows == [0]
    # below the tolerance eps: nothing moves
    assert plan_shifts([1.04, 0.96], edges([100, 100], [5, 5], [1.04, 0.96]),
                       RowCost(1e-3), Nmu, eps=0.05) == [0]


def test_plan_single_domain_giving_on_both_sides():
    """The middle rank gives to both sides, but must keep min_size rows."""
    load = [0.1, 3.0, 0.1]
    rows = plan_shifts(load, edges([64, 64, 64], [5, 5, 5], load), RowCost(1e-3),
                       Nmu, damping=1.0, max_frac=0.9, min_size=16)
    assert rows[0] < 0  # left interface: from rank 1 to rank 0
    assert rows[1] == 0  # the right one waits for the next round
    assert 64 + rows[0] >= 16


def test_sizes_after_shifts():
    assert sizes_after_shifts([100, 100, 100], [0, 1, 2, 3], [10, -5]) == [90, 115, 95]
    assert sizes_after_shifts([50, 50, 100, 100], [0, 2, 4], [20]) == [50, 30, 120, 100]


### apply_shifts on fake ranks

@pytest.mark.parametrize("p, rows", [(2, [64]), (2, [-64]), (3, [40, -30]),
                                     (3, [40, 50])])
def test_apply_shifts_preserves_f(p, rows):
    """Exact without truncation: same glued f and grid, counts unchanged."""
    lrs, grids = synthetic(256 * p, Nmu, ranks=(5,) * p, shared_V=True)

    def fn(comm):
        k = comm.Get_rank()
        d = domains_of(lrs[k:k + 1], grids[k:k + 1])
        return apply_shifts(comm, d, rows, drop_tol=None)

    out = run_ranks(p, fn)
    f_new, X_new = glued([lr for d in out for lr in d["lrs"]],
                         [g for d in out for g in d["grids"]])
    f, X = glued(lrs, grids)
    assert np.array_equal(X_new, X) and np.abs(f_new - f).max() < 1e-12
    assert [g.Nx for d in out for g in d["grids"]] == \
        sizes_after_shifts([256] * p, list(range(p + 1)), rows)
    for d in out:
        assert all(len(v) == 1 for v in d.values())
        assert d["rank_hist"][0][-1] == d["lrs"][0].r
        assert orthonormal(d["lrs"][0], d["grids"][0])


### InterfaceBalancer.step with controlled busy times

def test_step_moves_rows_from_the_slow_rank():
    lrs, grids = synthetic(1024, Nmu, ranks=(5,) * 2, shared_V=True)
    busy = [3.0, 1.0]  # busy seconds of rank 0 and 1 per 10 steps

    def fn(comm):
        k = comm.Get_rank()
        bal = InterfaceBalancer(comm, [0, 1, 2], every=10, drop_tol=1e-10,
                                calibrate=False)
        d = domains_of(lrs[k:k + 1], grids[k:k + 1])
        d = bal.step(0, 0.0, d)  # step 0: never a rebalance
        d["timers"][0].times["PSI"] = busy[k]  # 10 steps later
        return bal, bal.step(10, 0.1, d)

    out = run_ranks(2, fn)
    bal = out[0][0]
    (step, t, k, s), = bal.shifts
    assert (step, k) == (10, 0) and s > 0  # rows from rank 0 to rank 1
    assert [d["grids"][0].Nx for _, d in out] == [512 - s, 512 + s]
    assert bal.layout == [(0.0, [512, 512], [0, 1, 2]),
                          (0.1, [512 - s, 512 + s], [0, 1, 2])]
    assert bal.loads == [(0.1, [0.3, 0.1])] and bal.n_moved == 0
    json.dumps(bal.summary())


### Full runs on fake ranks (ThreadComm has Sendrecv)

def test_integrate_mpi_with_shifts_close_to_serial():
    """
    Beam on 2 ranks, one subdomain each. Timing in threads is noisy, so only
    consistency: grid and history intact, sizes match the layout, close to serial.
    """
    Nx, t_f, tol = 512, 0.3, 1e-7
    dt = 0.25 / (Nx + 1)

    def fn(comm):
        k = comm.Get_rank()
        grids, lrs, rngs = setup_domains(Nx, Nmu, 5, 2)
        bal = InterfaceBalancer(comm, [0, 1, 2], every=10, drop_tol=tol, min_size=8,
                                eps=0.0)
        res = integrate_mpi(lrs[k:k + 1], grids[k:k + 1], rngs[k:k + 1], t_f, dt,
                            comm=comm, tol_sing_val=tol, drop_tol=tol, inflow=beam,
                            progress=False, balancer=bal)
        return res, bal

    out = run_ranks(2, fn, timeout=120)
    res = [r for r, _ in out]
    bal = out[0][1]
    g, l, r = setup_domains(Nx, Nmu, 5, 2)
    ser = integrate_serial(l, g, r, t_f, dt, tol, tol, inflow=beam, progress=False)
    f, X = glued([lr for x in res for lr in x.lrs], [gg for x in res for gg in x.grids])
    assert np.array_equal(X, np.concatenate([gg.X for gg in ser.grids]))
    assert all(len(h) == len(ser.time) for x in res for h in x.rank_hist)
    assert [gg.Nx for x in res for gg in x.grids] == bal.layout[-1][1]
    assert np.linalg.norm(f - ser.f()) / np.linalg.norm(ser.f()) < 1e-3
    assert len(res[0].busy_t) == len(bal.events)  # busy windows = update windows
    # every rebalance adds one sample per subdomain to the cost model. Whether the fit
    # succeeds depends on the (thread-distorted) timings: without a per-row cost it
    # falls back to the plain model, that is allowed
    assert len(bal.cost.y) == 2 * len(bal.events)
