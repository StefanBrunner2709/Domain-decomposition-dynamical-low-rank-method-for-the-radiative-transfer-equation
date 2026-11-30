"""
Tests for DLR_rt/src/d1x1/rebalance_split.py and balancer.SplitBalancer.

    split_domain / merge_domains   exact without truncation, orthonormal, error bound
    split_local / merge_local      bookkeeping of the per-domain lists of one rank
    plan_splits / plan_merges      the decisions, pure functions without MPI
    SplitBalancer.step             on fake ranks in threads (ThreadComm), real domains
    integrate_mpi + SplitBalancer  full runs on fake ranks, compared with serial

Unlike Balancer the split runs are not bit-identical to serial (the decomposition
changes), they have to stay close to it, as close as runs with other subdomains.
"""
import copy
import json

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from DLR_rt.src.d1x1.balancer import SplitBalancer  # noqa: E402
from DLR_rt.src.d1x1.domains import (  # noqa: E402
    PhaseTimer,
    integrate_serial,
    setup_domains,
)
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.lowrank import LR  # noqa: E402
from DLR_rt.src.d1x1.mpi import integrate_mpi  # noqa: E402
from DLR_rt.src.d1x1.partition import (  # noqa: E402
    block_costs,
    max_block,
    model_weights,
)
from DLR_rt.src.d1x1.rebalance_split import (  # noqa: E402
    accept_merge,
    bounds_after_merges,
    bounds_after_splits,
    can_split,
    child_weight,
    children_of,
    imbalance,
    merge_domains,
    merge_local,
    merged_weight,
    model_cost,
    plan_merges,
    plan_splits,
    split_domain,
    split_local,
)
from DLR_rt.tests.test_balancer_1x1d import run_ranks  # noqa: E402

TOL = 1e-7   # tol_sing_val = drop_tol of the runs, small enough for a rank > 5
EXACT = 1e-12


def run_serial(Nx, n_domains, t_f, Nmu=32):
    g, l, r = setup_domains(Nx, Nmu, 5, n_domains)
    return integrate_serial(l, g, r, t_f, 0.25 / (Nx + 1), TOL, TOL, inflow=beam,
                            progress=False)


def orthonormal(lr, g):
    return (np.allclose(lr.U.T @ lr.U * g.dx, np.eye(lr.r), atol=1e-10)
            and np.allclose(lr.V.T @ lr.V * g.dmu, np.eye(lr.r), atol=1e-10))


def l2(f, g):
    """Discrete L2 norm with the dx dmu weights."""
    return np.sqrt(np.sum(f**2) * g.dx * g.dmu)


def glued(lrs, grids):
    """Full f and X of a list of subdomains, left to right."""
    return (np.vstack([lr.full() for lr in lrs]),
            np.concatenate([g.X for g in grids]))


@pytest.fixture(scope="module")
def state():
    """One domain, beam from the left at t = 0.2: rank 10, f is not trivial."""
    res = run_serial(128, 1, 0.2)
    lr, grid = res.lrs[0], res.grids[0]
    assert lr.r > 5
    return lr, grid


def synthetic(Nx=1024, Nmu=32, ranks=(20, 5, 5, 5), shared_V=False, seed=1):
    """
    Even split of [0, 1] with random orthonormal factors of the given ranks and
    singular values 1 ... 1e-2 (not touched by drop_basis with TOL). Cheap, and with
    rank 20 on 256 points the cost model clearly wants to split the left domain:
    model 123200 vs 7325 for the others, children 72000 each.

    shared_V: all domains have the same angular basis (same rank), then a merge
    keeps the rank after truncation. Else the merged rank is the sum of the ranks.
    """
    rng = np.random.default_rng(seed)
    grids = setup_domains(Nx, Nmu, 5, len(ranks))[0]
    V0 = np.linalg.qr(rng.standard_normal((Nmu, ranks[0])))[0] / np.sqrt(grids[0].dmu)
    lrs = []
    for g, r in zip(grids, ranks):
        U = np.linalg.qr(rng.standard_normal((g.Nx, r)))[0] / np.sqrt(g.dx)
        V = V0 if shared_V else \
            np.linalg.qr(rng.standard_normal((g.Nmu, r)))[0] / np.sqrt(g.dmu)
        lrs.append(LR(U, np.diag(np.logspace(0, -2, r)), V.copy()))
    return lrs, grids


def domains_of(lrs, grids, n_hist=3, seed=0):
    """Per-domain lists as integrate_mpi hands them to the balancer (deep copies)."""
    lrs, grids = copy.deepcopy(list(lrs)), copy.deepcopy(list(grids))
    return dict(lrs=lrs, grids=grids,
                rngs=[np.random.default_rng([seed, i]) for i in range(len(lrs))],
                timers=[PhaseTimer() for _ in lrs],
                rank_hist=[[5] * (n_hist - 1) + [lr.r] for lr in lrs])


### split_domain / merge_domains

def test_split_merge_exact(state):
    lr, grid = state
    f = lr.full()
    lo = max(2, lr.r)
    for m in (lo, 32, 64, 65, grid.Nx - lo):
        (la, ga), (lb, gb) = split_domain(lr, grid, m)
        assert np.abs(np.vstack([la.full(), lb.full()]) - f).max() < EXACT
        assert orthonormal(la, ga) and orthonormal(lb, gb)
        assert la.r == lb.r == lr.r
        assert np.array_equal(ga.X, grid.X[:m]) and np.array_equal(gb.X, grid.X[m:])
        for g in (ga, gb):
            assert np.isclose(g.dx, grid.dx) and np.isclose(g.dmu, grid.dmu)
            assert g.Nmu == grid.Nmu and g.coeff == grid.coeff

        lm, gm = merge_domains(la, ga, lb, gb)
        assert np.abs(lm.full() - f).max() < EXACT
        assert orthonormal(lm, gm) and lm.r == 2 * lr.r
        assert np.array_equal(gm.X, grid.X) and gm.Nx == grid.Nx


def test_split_truncation_bound(state):
    """The dropped part of a child has L2 norm <= drop_tol * sqrt(|domain|)."""
    lr, grid = state
    f = lr.full()
    drop_tol = 1e-4
    children = split_domain(lr, grid, 64, drop_tol)
    for (lc, gc), rows in zip(children, (slice(0, 64), slice(64, None))):
        bound = drop_tol * np.sqrt(gc.Nx * gc.Nmu * gc.dx * gc.dmu)
        assert l2(lc.full() - f[rows], gc) <= bound * (1 + 1e-8)
        assert orthonormal(lc, gc) and gc.r == lc.r <= lr.r
    (la, ga), (lb, gb) = children
    lm, gm = merge_domains(la, ga, lb, gb, drop_tol)
    assert orthonormal(lm, gm) and gm.r == lm.r <= la.r + lb.r


def test_recursive_split_and_merge(state):
    lr, grid = state
    (a, ga), (b, gb) = split_domain(lr, grid, 64)
    parts = [*split_domain(a, ga, 32), *split_domain(b, gb, 32)]
    f, X = glued(*zip(*parts))
    assert np.abs(f - lr.full()).max() < EXACT and np.array_equal(X, grid.X)
    # without truncation the rank doubles per merge, 4 r > Nmu: truncate at 1e-12
    lm, gm = merge_domains(*merge_domains(*parts[0], *parts[1], drop_tol=1e-12),
                           *merge_domains(*parts[2], *parts[3], drop_tol=1e-12),
                           drop_tol=1e-12)
    assert np.abs(lm.full() - lr.full()).max() < 1e-10 and orthonormal(lm, gm)
    assert lm.r == lr.r


def test_bad_input_is_rejected(state):
    lr, grid = state
    (la, ga), (lb, gb) = split_domain(lr, grid)
    with pytest.raises(AssertionError):
        split_domain(lr, grid, 1)
    with pytest.raises(AssertionError):
        split_domain(lr, grid, lr.r - 1)            # child smaller than the rank
    with pytest.raises(AssertionError):
        merge_domains(lb, gb, la, ga)                # wrong order
    grids, lrs, _ = setup_domains(64, 8, 5, 2)       # 5 + 5 > Nmu = 8
    with pytest.raises(AssertionError):
        merge_domains(lrs[0], grids[0], lrs[1], grids[1])


def test_imbalance():
    assert imbalance([1, 1, 1]) == 0 and np.isclose(imbalance([2, 1, 1]), 0.5)


### split_local / merge_local

def test_split_local(state):
    lr, grid = state
    d = domains_of([lr, lr], [grid, grid])  # geometry irrelevant here
    parent_rng, parent_timer = d["rngs"][1], d["timers"][1]
    parent_timer.times["PSI"] = 2.0
    twin = copy.deepcopy(d)

    split_local(d, 1, 50)
    assert all(len(v) == 3 for v in d.values())
    assert np.abs(np.vstack([d["lrs"][1].full(), d["lrs"][2].full()])
                  - lr.full()).max() < EXACT
    assert [g.Nx for g in d["grids"]] == [128, 50, 78]
    # history: same length (one entry per time), the last entry is the own rank
    for h, child in zip(d["rank_hist"][1:], d["lrs"][1:]):
        assert len(h) == 3 and h[:-1] == [5, 5] and h[-1] == child.r
    # left child keeps rng and timer, the right one gets new ones
    assert d["rngs"][1] is parent_rng and d["rngs"][2] is not parent_rng
    assert d["timers"][1] is parent_timer and d["timers"][2].times == {}

    # the new generator is deterministic (moves with the domain like every rng)
    split_local(twin, 1, 50)
    assert np.array_equal(d["rngs"][2].random(5), twin["rngs"][2].random(5))
    assert np.array_equal(d["rngs"][1].random(5), twin["rngs"][1].random(5))
    assert not np.array_equal(d["rngs"][1].random(5), d["rngs"][2].random(5))


def test_merge_local():
    d = domains_of(*synthetic())
    d["timers"][1].times = {"PSI": 1.0, "F_b": 0.5}
    d["timers"][2].times = {"PSI": 2.0, "drop_basis": 1.0}
    d["timers"][1].mem_peak, d["timers"][2].mem_peak = {"PSI": 10}, {"PSI": 7}
    d["rank_hist"][1], d["rank_hist"][2] = [5, 9, 5], [7, 6, 5]
    f, X = glued(d["lrs"], d["grids"])
    rng_left = d["rngs"][1]

    merge_local(d, 1)
    assert all(len(v) == 3 for v in d.values())
    f2, X2 = glued(d["lrs"], d["grids"])
    assert np.abs(f2 - f).max() < EXACT and np.array_equal(X2, X)
    assert d["timers"][1].times == {"PSI": 3.0, "F_b": 0.5, "drop_basis": 1.0}
    assert d["timers"][1].mem_peak == {"PSI": 10}
    assert d["rank_hist"][1] == [7, 9, d["lrs"][1].r] and d["lrs"][1].r == 10
    assert d["rngs"][1] is rng_left


### Planning

def test_model_cost_and_child_weight():
    grids = [type("G", (), dict(Nx=n, Nmu=32))() for n in (64, 200)]
    assert np.allclose(model_cost([64, 200], 32, [7, 12]),
                       model_weights(grids, [[7], [12]]))
    # model weights: the child gets exactly its own model cost
    w = float(model_cost(128, 32, 10))
    assert np.isclose(child_weight(w, 128, 10, 64, 8, 32), model_cost(64, 32, 8))
    # measured weights: scaled with the same ratio, two children cost more than one
    left, right = (child_weight(3.0, 128, 10, n, 10, 32) for n in (64, 64))
    assert 1.5 < left == right < 3.0


def test_merged_weight_and_accept_merge():
    # model weights: exactly the model cost of the merged domain
    wa, wb = float(model_cost(64, 32, 5)), float(model_cost(64, 32, 5))
    assert np.isclose(merged_weight(wa, wb, 64, 5, 64, 5, 5, 32),
                      model_cost(128, 32, 5))
    # same rank after the merge: cheaper than both parts (Nmu r^2 + r^3 saved once)
    assert merged_weight(1.0, 1.0, 64, 5, 64, 5, 5, 32) < 2.0
    # rank doubles: much more expensive
    assert merged_weight(1.0, 1.0, 64, 5, 64, 5, 10, 32) > 4.0
    # accept: cheap and the block does not become the slowest
    assert accept_merge(1.5, 1.0, 1.0, block=5.0, limit=6.0, cap=2.0)
    assert accept_merge(2.5, 1.0, 1.0, block=5.0, limit=6.0, cap=3.0)      # block 5.5
    assert not accept_merge(2.5, 1.0, 1.0, block=5.0, limit=6.0, cap=2.0)  # > cap
    assert not accept_merge(2.0, 1.0, 1.0, block=5.0, limit=6.0, cap=2.0)  # not < cap
    assert not accept_merge(1.9, 0.1, 0.1, block=5.0, limit=6.0, cap=2.0)  # block 6.7


def test_can_split():
    assert can_split(32, 5, 16) and not can_split(31, 5, 16)
    assert not can_split(64, 33, 16)       # halves smaller than the rank
    assert not can_split(3, 1, 0)          # halves need at least 2 points


def test_plan_splits_balanced_needs_nothing():
    Nx, r = [256] * 4, [5] * 4
    w = model_cost(Nx, 32, r)
    assert plan_splits(w, Nx, r, p=2, Nmu=32, eps=0.1, min_size=8, max_new=10) == []


def test_plan_splits_heavy_domain():
    """A domain heavier than all others together is split, the bottleneck drops."""
    Nx, r, Nmu = [256] * 4, [30, 5, 5, 5], 32
    w = model_cost(Nx, Nmu, r)
    todo = plan_splits(w, Nx, r, p=2, Nmu=Nmu, eps=0.1, min_size=8, max_new=10)
    assert todo == [0]
    # each domain at most once per round: 4 ranks would want more, it is still [0]
    assert plan_splits(w, Nx, r, p=4, Nmu=Nmu, eps=0.1, min_size=8, max_new=10) == [0]
    # limits
    kw = dict(p=2, Nmu=Nmu, eps=0.1)
    assert plan_splits(w, Nx, r, min_size=8, max_new=0, **kw) == []
    assert plan_splits(w, Nx, r, min_size=129, max_new=10, **kw) == []
    assert plan_splits(w, [40] * 4, [30, 5, 5, 5], min_size=8, max_new=10, **kw) == []


def test_plan_splits_two_steps_needed():
    """
    Three equal domains on 2 ranks (blocks 2 : 1). One split alone does not help,
    two do (blocks 1.5 : 1.5): all kept with max_new >= 2, nothing with max_new = 1.
    """
    Nx, r = [1000] * 3, [1] * 3
    w = model_cost(Nx, 1, r)  # Nmu = 1, r = 1: a child costs almost half
    kw = dict(p=2, Nmu=1, eps=0.05, min_size=8)
    assert plan_splits(w, Nx, r, max_new=10, **kw) == [0, 1]
    assert plan_splits(w, Nx, r, max_new=1, **kw) == []
    # hysteresis: 2 : 1 -> 1.5 : 1.5 is a gain of 25 %
    assert plan_splits(w, Nx, r, max_new=10, min_gain=0.3, **kw) == []


def test_plan_merges():
    w = [1, 1, 1, 1, 10, 10, 0.1, 0.1]  # mean block 12.05, frac 0.25: below 3.01
    r = [5] * 8
    Nx = [32] * 8
    bounds = [0, 4, 8]
    assert plan_merges(w, Nx, r, bounds, Nmu=32, frac=0.25) == [0, 2, 6]
    # never across a rank boundary: (3, 4) would be cheap enough with w[4] = 1
    assert plan_merges([1] * 8, Nx, r, bounds, Nmu=32, frac=0.9) == [0, 2, 4, 6]
    assert plan_merges([1] * 8, Nx, r, [0, 3, 8], Nmu=32, frac=0.9) == [0, 3, 5]
    # protected children, merged rank must fit into Nmu, frac 0 merges nothing
    assert plan_merges(w, Nx, r, bounds, Nmu=32, frac=0.25, protected=[6]) == [0, 2]
    assert plan_merges(w, Nx, [20, 20, 5, 5, 5, 5, 5, 5], bounds, Nmu=32,
                       frac=0.25) == [1, 6]
    assert plan_merges(w, Nx, r, bounds, Nmu=32, frac=0.0) == []


def test_bounds_bookkeeping():
    assert bounds_after_splits([0, 2, 4], [1, 3]) == [0, 3, 6]
    assert bounds_after_splits([0, 2, 4], [0, 1]) == [0, 4, 6]
    assert children_of([1, 3]) == [1, 2, 4, 5]
    assert bounds_after_merges([0, 3, 6], [0, 4]) == [0, 2, 4]
    assert bounds_after_merges([0, 3, 6], [1]) == [0, 2, 5]


### SplitBalancer.step on fake ranks, real domains, no time steps

def run_split_balancer(p, start, lrs, grids, steps, busy=None, **kw):
    """
    SplitBalancer.step on p fake ranks, every rank starts with its slice of the
    global lrs, grids. busy(step) -> busy time per local domain added before step.
    """
    def fn(comm):
        rank = comm.Get_rank()
        s = slice(start[rank], start[rank + 1])
        bal = SplitBalancer(comm, start, **kw)
        d = domains_of(lrs[s], grids[s])
        for step in steps:
            if busy is not None:
                for tm, b in zip(d["timers"], busy(step, comm, bal, d)):
                    tm.times["PSI"] = tm.times.get("PSI", 0.0) + b
            d = bal.step(step, 0.01 * step, d)
        return bal, d
    return run_ranks(p, fn)


def check_consistent(out, lrs, grids, f_tol):
    """Same bounds everywhere, matching local counts, geometry and f preserved."""
    bounds = out[0][0].bounds
    for rank, (bal, d) in enumerate(out):
        assert bal.bounds == bounds
        n_local = bounds[rank + 1] - bounds[rank]
        assert all(len(v) == n_local for v in d.values())
        assert all(len(h) == len(d["rank_hist"][0]) for h in d["rank_hist"])
        assert all(h[-1] == lr.r for h, lr in zip(d["rank_hist"], d["lrs"]))
    new_lrs = [lr for _, d in out for lr in d["lrs"]]
    new_grids = [g for _, d in out for g in d["grids"]]
    f_new, X_new = glued(new_lrs, new_grids)
    f, X = glued(lrs, grids)
    assert np.array_equal(X_new, X)
    assert np.abs(f_new - f).max() <= f_tol
    assert all(orthonormal(lr, g) for lr, g in zip(new_lrs, new_grids))
    json.dumps(out[0][0].summary())  # goes into the benchmark JSON
    return new_lrs, new_grids


def test_step_splits_heavy_domain():
    """
    Model weights: the heavy left domain is split, one half moves to rank 1.
    The cheap pair (2, 3) on rank 1 is a merge candidate (7325 * 2 < 0.25 * mean),
    but the bases are independent: merged rank 10, model 55400, it is rejected.
    """
    lrs, grids = synthetic()
    w0 = model_weights(grids, [[lr.r] for lr in lrs])
    start = [0, 1, 4]
    out = run_split_balancer(2, start, lrs, grids, steps=[1], every=1,
                             weights="model", drop_tol=TOL, min_size=8)
    new_lrs, new_grids = check_consistent(out, lrs, grids, f_tol=1e-6)
    bal = out[0][0]
    assert [s[2:] for s in bal.splits] == [(0, 256, 20)]
    assert bal.merges == []
    assert bal.n_domains == 5 and bal.bounds == [0, 1, 5] and bal.n_moved == 1
    assert bal.layout == [(0.0, [256] * 4, [0, 1, 4]),
                          (0.01, [128, 128, 256, 256, 256], [0, 1, 5])]
    assert [lr.r for lr in new_lrs] == [20, 20, 5, 5, 5]
    w = model_weights(new_grids, [[lr.r] for lr in new_lrs])
    assert max_block(w, bal.bounds) < 0.8 * max_block(w0, start)
    assert max_block(w, bal.bounds) / np.mean(block_costs(w, bal.bounds)) \
        < max_block(w0, start) / np.mean(block_costs(w0, start))


def test_step_merges_cheap_neighbours():
    """
    Equal cheap domains with a shared angular basis: no split, the pairs on the
    same rank are merged and keep rank 5 (truncation at 1e-10, f unchanged).
    """
    lrs, grids = synthetic(256, 32, ranks=(5,) * 8, shared_V=True)
    out = run_split_balancer(2, [0, 4, 8], lrs, grids, steps=[1], every=1,
                             weights="model", drop_tol=1e-10, merge_frac=0.6)
    new_lrs, _ = check_consistent(out, lrs, grids, f_tol=1e-10)
    bal = out[0][0]
    assert bal.splits == [] and bal.n_moved == 0
    assert [m[2] for m in bal.merges] == [0, 2, 4, 6]
    assert bal.bounds == [0, 2, 4] and bal.layout[-1][1] == [64] * 4
    assert [lr.r for lr in new_lrs] == [5] * 4
    # timers of the merged domains are summed, rngs: the left one survives
    assert all(len(d["timers"]) == 2 for _, d in out)


def test_step_rejects_expensive_merges():
    """Independent bases: the merged rank would be 10, too expensive, no merge."""
    lrs, grids = synthetic(256, 32, ranks=(5,) * 8)
    out = run_split_balancer(2, [0, 4, 8], lrs, grids, steps=[1], every=1,
                             weights="model", drop_tol=TOL, merge_frac=0.6)
    check_consistent(out, lrs, grids, f_tol=EXACT)
    assert all(b.merges == [] and b.bounds == [0, 4, 8]
               and b.history == [(0.0, [0, 4, 8])] for b, _ in out)
    # merge_frac = 0: no candidates at all, also with a shared basis
    lrs, grids = synthetic(256, 32, ranks=(5,) * 8, shared_V=True)
    out = run_split_balancer(2, [0, 4, 8], lrs, grids, steps=[1], every=1,
                             weights="model", drop_tol=1e-10, merge_frac=0.0)
    assert all(b.merges == [] and b.bounds == [0, 4, 8] for b, _ in out)


def test_step_measured_weights():
    """
    Measured busy times decide: domain 2 is slow, although the model sees four
    equal domains. Next rebalance: the busy times since the last one are used
    (no mix-up of the per-domain counters after the split).
    """
    grids, lrs, _ = setup_domains(512, 32, 5, 4)

    def busy(step, comm, bal, d):
        if step == 1:  # global domain 2 is 10 times slower
            return [10.0 if g == 2 else 1.0
                    for g in range(bal.bounds[comm.Get_rank()],
                                   bal.bounds[comm.Get_rank() + 1])]
        return [1.0] * len(d["lrs"])  # afterwards all equal

    out = run_split_balancer(2, [0, 2, 4], lrs, grids, steps=[1, 2], busy=busy,
                             every=1, weights="measured", drop_tol=None,
                             merge_frac=0.0, min_size=8)
    check_consistent(out, lrs, grids, f_tol=EXACT)
    bal = out[0][0]
    assert [s[2:4] for s in bal.splits] == [(2, 128)]  # only in the first rebalance
    # first rebalance: [1, 1 | 10 -> ~5.6, ~5.6, 1] -> [1, 1, 5.6 | 5.6, 1]
    assert bal.history[1] == (0.01, [0, 3, 5])
    # second: all equal (1 each) -> 2 : 3 is the best split, < 5 % gain to move
    assert bal.bounds == [0, 3, 5] and len(bal.events) == 2


def test_step_only_every_k_and_limits():
    lrs, grids = synthetic()
    out = run_split_balancer(2, [0, 1, 4], lrs, grids, steps=[0, 1, 2], every=3,
                             weights="model")
    assert all(b.events == [] and b.bounds == [0, 1, 4] for b, _ in out)
    # max_domains reached: no split, the heavy domain stays alone
    out = run_split_balancer(2, [0, 1, 4], lrs, grids, steps=[1], every=1,
                             weights="model", max_domains=4, merge_frac=0.0)
    assert all(b.splits == [] and b.bounds == [0, 1, 4] for b, _ in out)


### Full runs: integrate_mpi on fake ranks (ThreadComm has Sendrecv)

def run_mpi_split(p, Nx, n0, t_f, Nmu=32, **kw):
    """integrate_mpi with a SplitBalancer on p fake ranks, glued result on rank 0."""
    def fn(comm):
        rank = comm.Get_rank()
        grids, lrs, rngs = setup_domains(Nx, Nmu, 5, n0)
        start = [n0 * k // p for k in range(p + 1)]
        bal = SplitBalancer(comm, start, drop_tol=TOL, min_size=8, **kw)
        s = slice(start[rank], start[rank + 1])
        res = integrate_mpi(lrs[s], grids[s], rngs[s], t_f, 0.25 / (Nx + 1), comm=comm,
                            tol_sing_val=TOL, drop_tol=TOL, inflow=beam,
                            progress=False, balancer=bal)
        return res, bal
    out = run_ranks(p, fn, timeout=120)
    lrs = [lr for res, _ in out for lr in res.lrs]
    grids = [g for res, _ in out for g in res.grids]
    hist = [h for res, _ in out for h in res.rank_hist]
    return lrs, grids, hist, out[0][0].time, out[0][1]


def test_integrate_mpi_with_splits_close_to_serial():
    """
    Beam from the left on 2 ranks, one domain each: the left one gets expensive,
    is split and half of it moves to rank 1. The result stays as close to the
    serial run as runs with other fixed decompositions are to each other.
    """
    Nx, t_f = 512, 0.3
    lrs, grids, hist, time, bal = run_mpi_split(2, Nx, 2, t_f, every=10,
                                                weights="model")
    ser2, ser4 = run_serial(Nx, 2, t_f), run_serial(Nx, 4, t_f)
    f, X = glued(lrs, grids)
    assert np.array_equal(X, np.concatenate([g.X for g in ser2.grids]))
    assert all(len(h) == len(time) == len(ser2.time) for h in hist)
    assert bal.summary()["n_splits"] >= 1 and bal.n_domains == len(lrs) > 2

    g = ser2.grids[0]
    d_split = l2(f - ser2.f(), g) / l2(ser2.f(), g)
    d_ref = l2(ser4.f() - ser2.f(), g) / l2(ser2.f(), g)  # 2 vs 4 fixed domains
    assert d_split < 10 * max(d_ref, 1e-6), (d_split, d_ref)

    # the model imbalance at t_f is smaller than without balancing
    w = model_weights(grids, [[lr.r] for lr in lrs])
    w_ser = model_weights(ser2.grids, [[lr.r] for lr in ser2.lrs])
    assert block_costs(w, bal.bounds).max() / block_costs(w, bal.bounds).mean() \
        < w_ser.max() / w_ser.mean()


def test_integrate_mpi_with_splits_deterministic():
    """
    Model weights with the plain model: the same decisions, bit-identical results in
    two runs. (calibrate=True would fit the cost model to measured times, then the
    decisions depend on timing noise.)
    """
    a = run_mpi_split(2, 256, 2, 0.15, every=5, weights="model", calibrate=False)
    b = run_mpi_split(2, 256, 2, 0.15, every=5, weights="model", calibrate=False)
    assert a[4].splits == b[4].splits and a[4].layout == b[4].layout
    assert a[4].summary()["n_splits"] >= 1
    assert np.array_equal(glued(a[0], a[1])[0], glued(b[0], b[1])[0])
    assert a[2] == b[2]


def test_integrate_mpi_with_measured_weights():
    """Measured weights (noisy in threads): only consistency and accuracy."""
    Nx, t_f = 256, 0.2
    lrs, grids, hist, time, bal = run_mpi_split(3, Nx, 6, t_f, every=10,
                                                weights="measured", merge_frac=0.2)
    ser = run_serial(Nx, 6, t_f)
    f, X = glued(lrs, grids)
    assert np.array_equal(X, np.concatenate([g.X for g in ser.grids]))
    assert all(len(h) == len(time) for h in hist)
    assert l2(f - ser.f(), grids[0]) / l2(ser.f(), grids[0]) < 1e-3
    assert bal.n_domains == len(lrs) >= 3
    assert all(isinstance(lr, LR) for lr in lrs)
