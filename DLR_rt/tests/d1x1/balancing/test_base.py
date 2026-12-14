"""
Tests for DLR_rt/src/d1x1/balancing/base.py: migrate and the Balancer (reassign),
on fake processes with controlled busy times.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing import STRATEGIES, make_balancer
from DLR_rt.src.d1x1.balancing.base import Balancer, migrate
from DLR_rt.src.d1x1.domains import Subdomain
from DLR_rt.tests.d1x1.conftest import add_busy, run, run_procs, run_ranks


def fake_subs(bounds, rank):
    """Local subdomains without data, labelled with their global index (grid.id)."""
    return [Subdomain(SimpleNamespace(r=5), SimpleNamespace(Nx=64, id=g), f"rng{g}",
                      rank_hist=[5, 5])
            for g in range(bounds[rank], bounds[rank + 1])]


def ids(subs):
    return [s.grid.id for s in subs]


def run_balancer(start, steps, busy, **kw):
    """Balancer.step on all fake processes, busy[g] seconds added before every step."""
    def fn(comm):
        bal = Balancer(comm, start, **kw)
        subs = fake_subs(start, comm.Get_rank())
        for step in steps:
            add_busy(subs, [busy[s.grid.id] for s in subs])
            subs = bal.step(step, 0.1 * step, subs)
        return bal, subs
    return run_procs(len(start) - 1, fn)


@pytest.mark.parametrize("old, new", [
    ([0, 2, 4, 6], [0, 2, 4, 6]),  # nothing changes
    ([0, 2, 4, 6], [0, 1, 4, 6]),  # process 0 gives one to process 1
    ([0, 1, 2, 8], [0, 3, 6, 8]),  # bad start, many move to the left
    ([0, 6, 7, 8], [0, 1, 2, 8]),  # process 0 gives to 1 and further to 2
])
def test_migrate(old, new):
    """Every subdomain ends up on its new owner, in order, with its data."""
    out = run_procs(len(old) - 1,
                    lambda comm: migrate(comm, old, new, fake_subs(old, comm.Get_rank())))
    for rank, subs in enumerate(out):
        expected = list(range(new[rank], new[rank + 1]))
        assert ids(subs) == expected and [s.rng for s in subs] == [f"rng{g}" for g in expected]


def test_hysteresis():
    """[0, 1, 4] has blocks 1 : 2.05, [0, 2, 4] 1.05 : 2, only 2.4 % better."""
    busy = [1.0, 0.05, 1.0, 1.0]
    for eps, bounds, moved in ((0.05, [0, 1, 4], 0), (0.01, [0, 2, 4], 1)):
        for bal, _ in run_balancer([0, 1, 4], [1], busy, every=1, eps=eps):
            assert bal.bounds == bounds and bal.n_moved == moved


def test_reassign_moves_to_the_best_split():
    out = run_balancer([0, 2, 4], [1], [1.0, 1.0, 1.0, 3.0], every=1)
    for bal, _ in out:
        assert bal.bounds == [0, 3, 4] and bal.n_moved == 1
        assert bal.history == [(0.0, [0, 2, 4]), (0.1, [0, 3, 4])]
    assert ids(out[0][1]) == [0, 1, 2] and ids(out[1][1]) == [3]


def test_measures_only_the_last_window():
    """
    Window 1: subdomain 0 is slow and gets a process alone. Window 2: all equal,
    the busy time of window 1 must not count any more: back to even.
    """
    def fn(comm):
        bal = Balancer(comm, [0, 2, 4], every=1)
        subs = fake_subs([0, 2, 4], comm.Get_rank())
        add_busy(subs, [10.0 if s.grid.id == 0 else 1.0 for s in subs])
        subs = bal.step(1, 0.1, subs)
        add_busy(subs, [1.0] * len(subs))
        bal.step(2, 0.2, subs)
        return bal

    for bal in run_procs(2, fn):
        assert [b for _, b in bal.history] == [[0, 2, 4], [0, 1, 4], [0, 2, 4]]


def test_only_every_k_steps():
    for bal, _ in run_balancer([0, 2, 4], [0, 1, 2, 3], [9.0, 1, 1, 1], every=4):
        assert bal.n_rebalances == 0 and bal.bounds == [0, 2, 4]


def test_make_balancer_and_summary():
    def fn(comm):
        return make_balancer("reassign", comm, [0, 1, 3, 6], every=3).summary()

    for s in run_procs(3, fn):
        assert (s["name"], s["every"], s["n_domains"]) == ("reassign", 3, 6)
        assert s["n_changes"] == s["n_moved"] == s["n_rebalances"] == 0
        json.dumps(s)  # goes into the benchmark JSON
    assert STRATEGIES == ("reassign", "split", "shift")
    with pytest.raises(AssertionError):
        make_balancer("nope", None, [0, 1])


def test_integrate_bit_identical_to_serial():
    """
    8 subdomains on 2 processes with a bad start (1 : 7). Whatever the measured
    times move, only the owners change: bit-identical to serial.
    """
    res = run_ranks(2, n=8, bounds=[0, 1, 8], balance=dict(strategy="reassign", every=5))
    ref = run(8)
    assert np.array_equal(res.f(), ref.f()) and res.rank_hist == ref.rank_hist
    bounds = res.balance["history"][-1][1]
    assert res.balance["n_moved"] >= 1 and bounds != [0, 1, 8]
    assert [res.owner.count(k) for k in range(2)] == np.diff(bounds).tolist()
