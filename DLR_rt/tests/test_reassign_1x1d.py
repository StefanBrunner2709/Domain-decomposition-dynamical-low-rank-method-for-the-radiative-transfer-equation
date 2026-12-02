"""
Tests for DLR_rt/src/d1x1/balancing/base.py and reassign.py.

The collective calls run on fake ranks in threads (balancing_helpers.run_ranks),
without mpirun. The real MPI run is the self-check `mpi.py 12 reassign` in
test_mpi_1x1d.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mpi4py")

from DLR_rt.src.d1x1.balancing import STRATEGIES, make_balancer  # noqa: E402
from DLR_rt.src.d1x1.balancing.base import migrate  # noqa: E402
from DLR_rt.src.d1x1.balancing.reassign import ReassignBalancer  # noqa: E402
from DLR_rt.src.d1x1.balancing.state import Subdomain, measured_load  # noqa: E402
from DLR_rt.src.d1x1.domains import (  # noqa: E402
    PhaseTimer,
    integrate_serial,
    setup_domains,  # noqa: E402
)
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.mpi import integrate_mpi  # noqa: E402
from DLR_rt.tests.balancing_helpers import add_busy, run_ranks  # noqa: E402


def fake_subs(bounds, rank, busy=None, Nx=64):
    """
    Local subdomains of rank, without a real simulation. Every one is labelled with
    its global index (grid.id), so after a migration we can check that every rank
    holds exactly the right ones, in order.
    """
    ids = range(bounds[rank], bounds[rank + 1])
    busy = np.zeros(bounds[-1]) if busy is None else busy
    subs = []
    for g in ids:
        tm = PhaseTimer()
        tm.times["PSI"] = float(busy[g])
        subs.append(Subdomain(SimpleNamespace(r=5), SimpleNamespace(Nx=Nx, id=g),
                              f"rng{g}", tm, [5, 5]))
    return subs


def ids(subs):
    return [s.grid.id for s in subs]


### state

def test_measured_load():
    subs = fake_subs([0, 2], 0, busy=[3.0, 1.0])
    subs[0].busy0 = 1.0
    assert measured_load(subs, 4).tolist() == [0.5, 0.25]
    assert measured_load(subs, 0).tolist() == [2.0, 1.0]  # guarded, no division by 0


### migrate

@pytest.mark.parametrize("old, new", [
    ([0, 2, 4, 6], [0, 2, 4, 6]),     # nothing changes
    ([0, 2, 4, 6], [0, 1, 4, 6]),     # rank 0 gives one to rank 1
    ([0, 1, 2, 8], [0, 3, 6, 8]),     # bad start, many move to the left
    ([0, 6, 7, 8], [0, 1, 2, 8]),     # rank 0 gives to rank 1 and further to rank 2
])
def test_migrate(old, new):
    """Every subdomain ends up on its new owner, in order, with all its data."""
    p = len(old) - 1
    out = run_ranks(p, lambda comm: migrate(comm, old, new,
                                            fake_subs(old, comm.Get_rank())))
    for rank, subs in enumerate(out):
        expected = list(range(new[rank], new[rank + 1]))
        assert ids(subs) == expected
        assert [s.rng for s in subs] == [f"rng{g}" for g in expected]


### ReassignBalancer.step

def run_balancer(p, start, steps, busy, **kw):
    """ReassignBalancer.step on all fake ranks, busy added before every step."""
    def fn(comm):
        bal = ReassignBalancer(comm, start, **kw)
        subs = fake_subs(start, comm.Get_rank())
        for step in steps:
            add_busy(subs, [busy[s.grid.id] for s in subs])
            subs = bal.step(step, 0.1 * step, subs)
        return bal, subs
    return run_ranks(p, fn)


def test_hysteresis():
    """A gain below eps does not migrate, a large one does."""
    # [0, 1, 4]: blocks 1 and 2.05, best split [0, 2, 4]: 1.05 and 2, only 2.4 % better
    busy = np.array([1.0, 0.05, 1.0, 1.0])
    out = run_balancer(2, [0, 1, 4], [1], busy, every=1, eps=0.05)
    assert all(bal.bounds == [0, 1, 4] and bal.n_moved == 0 for bal, _ in out)
    out = run_balancer(2, [0, 1, 4], [1], busy, every=1, eps=0.01)
    assert all(bal.bounds == [0, 2, 4] and bal.n_moved == 1 for bal, _ in out)

    out = run_balancer(2, [0, 2, 4], [1], np.array([1.0, 1.0, 1.0, 3.0]), every=1)
    assert all(bal.bounds == [0, 3, 4] and bal.n_moved == 1 for bal, _ in out)
    assert ids(out[0][1]) == [0, 1, 2] and ids(out[1][1]) == [3]
    assert out[0][0].history == [(0.0, [0, 2, 4]), (0.1, [0, 3, 4])]


def test_measures_only_the_last_window():
    """
    Window 1: subdomain 0 is slow -> it gets a rank alone. Window 2: all equal, but
    the old busy time of window 1 must not count any more -> back to even.
    """
    def fn(comm):
        bal = ReassignBalancer(comm, [0, 2, 4], every=1)
        subs = fake_subs([0, 2, 4], comm.Get_rank())
        add_busy(subs, [10.0 if s.grid.id == 0 else 1.0 for s in subs])
        subs = bal.step(1, 0.1, subs)
        first = list(bal.bounds)
        add_busy(subs, [1.0] * len(subs))
        subs = bal.step(2, 0.2, subs)
        return first, bal

    out = run_ranks(2, fn)
    first, bal = out[0]
    assert first == [0, 1, 4] and bal.bounds == [0, 2, 4]
    assert bal.loads[0] == (0.1, [11.0, 2.0]) and bal.loads[1] == (0.2, [1.0, 3.0])


def test_only_every_k_steps():
    out = run_balancer(2, [0, 2, 4], [0, 1, 2, 3], np.array([9.0, 1, 1, 1]), every=4)
    assert all(bal.events == [] and bal.bounds == [0, 2, 4] for bal, _ in out)


def test_summary_from_local_and_registry():
    def fn(comm):
        return ReassignBalancer.from_local(comm, n_local=comm.Get_rank() + 1, every=3)
    for bal in run_ranks(3, fn):
        assert bal.bounds == [0, 1, 3, 6]
        s = bal.summary()
        assert s["name"] == "reassign" and s["every"] == 3
        assert s["n_changes"] == 0 and s["n_moved"] == 0 and s["n_domains"] == 6
        json.dumps(s)
    assert STRATEGIES == ("reassign", "split", "shift")
    with pytest.raises(AssertionError):
        make_balancer("nope", None, [0, 1])


### Full run on fake ranks: bit-identical to serial

def test_integrate_mpi_bit_identical_to_serial():
    """
    Beam, 8 subdomains on 2 ranks with a bad start (1 : 7). The (thread-noisy)
    measured weights decide what moves, but whatever moves, the result has to be
    bit-identical to serial: only the owners change.
    """
    Nx, Nmu, t_f, dt, tol = 256, 32, 0.05, 1e-3, 1e-5

    def fn(comm):
        k = comm.Get_rank()
        grids, lrs, rngs = setup_domains(Nx, Nmu, 5, 8)
        start = [0, 1, 8]
        bal = make_balancer("reassign", comm, start, every=5)
        s = slice(start[k], start[k + 1])
        res = integrate_mpi(lrs[s], grids[s], rngs[s], t_f, dt, comm=comm,
                            tol_sing_val=tol, drop_tol=tol, inflow=beam,
                            progress=False, balancer=bal)
        return res, bal

    out = run_ranks(2, fn, timeout=120)
    grids, lrs, rngs = setup_domains(Nx, Nmu, 5, 8)
    ser = integrate_serial(lrs, grids, rngs,
                           t_f, dt, tol, tol, inflow=beam, progress=False)
    f = np.concatenate([res.f() for res, _ in out])
    assert np.array_equal(f, ser.f())
    assert [h for res, _ in out for h in res.rank_hist] == ser.rank_hist
    bal = out[0][1]
    assert bal.n_moved >= 1 and bal.bounds != [0, 1, 8]  # the bad start is repaired
    assert [len(res.lrs) for res, _ in out] == np.diff(bal.bounds).tolist()
