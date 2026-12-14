"""Tests for DLR_rt/src/d1x1/result.py: Proc and RunResult."""
import numpy as np

from DLR_rt.src.d1x1.domains import setup
from DLR_rt.src.d1x1.result import Proc, RunResult


def result(subs, owner, procs) -> RunResult:
    return RunResult(subs, time=[0.0], procs=procs, owner=owner, runtime=1.0,
                     snap_t=[], snap_f=[], balance={})


### Proc

def test_proc_record():
    """load and points from the initial state on, busy from the first step on."""
    subs = setup(64, 16, 5, 2)
    proc = Proc()
    proc.record(subs)
    subs[0].rank_hist.append(7)
    subs[0].lr.S = np.zeros((7, 7))  # rank 7, only S.shape counts for r
    proc.record(subs, busy=0.5)
    assert proc.busy == [0.5] and proc.load == [10, 12] and proc.points == [64, 64]


def test_proc_defaults_not_shared():
    a, b = Proc(), Proc()
    a.record(setup(64, 16, 5, 1), busy=1.0)
    a.timer.times["exchange"] = 1.0
    assert b.busy == b.load == b.points == [] and b.timer.times == {}


### RunResult

def test_run_result_views():
    subs = setup(64, 16, 5, 3)
    for s in subs:
        s.lr.S = np.diag(np.arange(1.0, 6.0))
    res = result(subs, [0, 0, 1], [Proc(), Proc()])
    assert res.n_domains == 3 and res.lrs == [s.lr for s in subs]
    assert res.grids == [s.grid for s in subs] and res.rank_hist == [[5]] * 3
    assert np.array_equal(res.f(), np.vstack([s.lr.full() for s in subs]))
    assert res.f().shape == (64, 16)


def test_timings_per_proc():
    """The phases of the subdomains of each process add up, plus its own timer."""
    subs = setup(64, 16, 5, 3)
    for s, seconds in zip(subs, (1.0, 2.0, 4.0)):
        s.timer.times["PSI"] = seconds
    procs = [Proc(), Proc()]
    procs[0].timer.times["exchange"] = 0.5
    procs[1].timer.times["exchange"] = 0.1
    per_proc = result(subs, [0, 0, 1], procs).timings_per_proc()
    assert per_proc == [{"exchange": 0.5, "PSI": 3.0}, {"exchange": 0.1, "PSI": 4.0}]
    assert procs[0].timer.times == {"exchange": 0.5}  # not changed
