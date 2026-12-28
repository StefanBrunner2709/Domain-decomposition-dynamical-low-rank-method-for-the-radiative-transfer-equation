"""
Tests for DLR_rt/src/d1x1/solver.py: step and integrate.

The reference in data/reference.npz guards against unintended changes, regenerate
it after an intended change of the numerics:

    python -m DLR_rt.tests.d1x1.test_solver
"""
import copy
from pathlib import Path

import numpy as np
import pytest

from DLR_rt.src.d1x1.inflow import beam, tanh
from DLR_rt.src.d1x1.solver import step
from DLR_rt.tests.d1x1.conftest import NMU, NX, R0, T_F, TOL, rel_l2, run, run_ranks

REFERENCE = Path(__file__).parent / "data" / "reference.npz"
# Reproducible to round-off with ranks changing, unlike tanh, n = 4, min_rank = 5:
# there round-off alone changes f by 4e-4 (the min_rank noise directions)
CASES = dict(tanh_n1=dict(n=1, inflow=tanh, min_rank=1, t_f=0.3),
             beam_n4=dict(n=4, t_f=0.3))
PHASES = {"F_b", "add_basis", "PSI", "drop_basis"}


def subs_at(t_f=0.05, n=4):
    """Subdomains with f != 0 and two copies of them."""
    subs = run(n, t_f=t_f).subs
    return copy.deepcopy(subs), copy.deepcopy(subs)


def same(a, b) -> bool:
    return all(np.array_equal(x.lr.full(), y.lr.full()) for x, y in zip(a, b))


### step

def test_step_blocks_equal_one_block():
    """
    Two blocks with the edge rows of the other give the same as one block, what
    every MPI rank relies on. The rows are the old ones, before the step.
    """
    one, two = subs_at()
    t, dt = 0.05, 0.25 / 65
    for _ in range(10):
        step(one, t, dt, TOL, beam)
        mid_left, mid_right = two[1].lr.last_row(), two[2].lr.first_row()
        step(two[:2], t, dt, TOL, beam, right=mid_right)
        step(two[2:], t, dt, TOL, beam, left=mid_left)
        t += dt
    assert same(one, two)
    assert all(set(s.timer.times) == PHASES for s in one)
    assert all(len(s.rank_hist) == len(o.rank_hist) for s, o in zip(two, one))


def test_step_border_after_wait():
    """With wait (overlap), the border subdomains use the rows only after wait()."""
    ref, subs = subs_at()
    row = ref[0].lr.last_row()
    step(ref[1:], 0.05, 1e-3, TOL, beam, left=row)
    buf = np.full(NMU, np.nan)  # still arriving

    def wait():
        buf[:] = row

    step(subs[1:], 0.05, 1e-3, TOL, beam, left=buf, wait=wait)
    assert same(ref[1:], subs[1:])


### integrate

def test_integrate_history():
    res = run(4, snap_every=10)
    n_steps = len(res.time) - 1
    assert res.time[0] == 0.0 and res.time[-1] == 0.1 and n_steps == 26
    assert all(len(h) == n_steps + 1 for h in res.rank_hist)
    assert all(set(tim) == PHASES for tim in res.timings)
    proc = res.procs[0]
    assert len(proc.busy) == n_steps and len(proc.load) == len(proc.points) == n_steps + 1
    assert res.snap_t == pytest.approx([0.0, 10 / 260, 20 / 260, 0.1])
    assert np.array_equal(res.snap_f[-1], res.f())


@pytest.mark.parametrize("n", [2, 4, 8])
def test_decomposition_close_to_one_domain(n):
    """n subdomains coupled by the edge rows, isolated as negative control."""
    f1 = run(1).f()
    assert rel_l2(run(n).f(), f1) < 1e-3
    assert rel_l2(run(n, isolated=True).f(), f1) > 0.5


def test_original_solver():
    """
    One subdomain is the original solver (legacy/examples/d1x1/dlr_inflow): the
    same ranks, f to round-off (numba kernels, other summation order).
    """
    from DLR_rt.legacy.examples.d1x1 import dlr_inflow
    from DLR_rt.src.d1x1.domains import setup
    from DLR_rt.legacy.grid import Grid_1x1d
    from DLR_rt.legacy.lr import LR as OriginalLR

    s = setup(NX, NMU, R0, 1)[0]  # the same initial condition and rng as run(1)
    lr, _, ranks, _, _ = dlr_inflow.integrate(
        OriginalLR(s.lr.U, s.lr.S, s.lr.V), Grid_1x1d(NX, NMU, R0), T_F,
        0.25 / (NX + 1), tol_sing_val=TOL, drop_tol=TOL, rng=s.rng)
    res = run(1, inflow=tanh)
    assert res.rank_hist[0] == list(ranks)
    assert rel_l2(res.f(), lr.U @ lr.S @ lr.V.T) < 1e-11


def test_isolated_one_domain_is_coupled():
    assert np.array_equal(run(1, isolated=True).f(), run(1).f())


def test_inflow():
    """The beam enters on the left: higher rank there. tanh on both sides: symmetric."""
    final = [h[-1] for h in run(4).rank_hist]
    assert final[0] > final[-1]
    final = [h[-1] for h in run(4, inflow=tanh).rank_hist]
    assert final == final[::-1]


@pytest.mark.parametrize("p", [1, 2, 3])
def test_fake_ranks_equal_serial(p):
    """The MPI path (Halo, gather) on fake ranks is bit-identical to serial."""
    ref, res = run(6), run_ranks(p, n=6)
    assert np.array_equal(res.f(), ref.f()) and res.rank_hist == ref.rank_hist
    assert len(res.procs) == p and res.owner == sorted(res.owner)


### Reference

def arrays(res) -> dict:
    return dict(f=res.f(), rank_hist=np.array(res.rank_hist))


@pytest.mark.parametrize("case", CASES)
def test_reference(case):
    ref, new = np.load(REFERENCE), arrays(run(**CASES[case]))
    assert np.array_equal(new["rank_hist"], ref[f"{case}/rank_hist"])
    assert rel_l2(new["f"], ref[f"{case}/f"]) < 1e-10


if __name__ == "__main__":
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez(REFERENCE, **{f"{case}/{k}": v for case, kw in CASES.items()
                           for k, v in arrays(run(**kw)).items()})
    print(f"Saved {REFERENCE}")
