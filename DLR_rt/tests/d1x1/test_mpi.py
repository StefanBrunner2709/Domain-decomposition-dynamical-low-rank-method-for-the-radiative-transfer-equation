"""
Tests for DLR_rt/src/d1x1/mpi.py: Halo and gather on fake ranks, and real mpirun
runs (mpi_check.py, slow: pytest -m slow).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

from DLR_rt.src.d1x1.domains import Timer, setup
from DLR_rt.src.d1x1.mpi import Halo
from DLR_rt.tests.d1x1.conftest import ThreadComm, run, run_procs, run_ranks

# mpirun of the same environment as the running python, else from PATH
MPIRUN = (shutil.which("mpirun", path=str(Path(sys.executable).parent))
          or shutil.which("mpirun"))


@pytest.mark.parametrize("rank, size, left, right", [
    (0, 1, MPI.PROC_NULL, MPI.PROC_NULL), (0, 3, MPI.PROC_NULL, 1),
    (1, 3, 0, 2), (2, 3, 1, MPI.PROC_NULL)])
def test_halo_neighbours(rank, size, left, right):
    halo = Halo(ThreadComm(rank, size), 16, Timer())
    assert (halo.left, halo.right) == (left, right)


def test_halo_exchange():
    """Every process gets the edge rows of its neighbours, None at the boundary."""
    def fn(comm):
        k = comm.Get_rank()
        subs = setup(64, 16, 5, 6, mine=slice(2 * k, 2 * k + 2))
        for s in subs:
            s.lr.S = np.diag(np.arange(1.0, 6.0)) * (k + 1)
        left, right, wait = Halo(comm, 16, Timer()).exchange(subs)
        own = subs[0].lr.first_row(), subs[-1].lr.last_row()
        return [None if x is None else x.copy() for x in (left, right)], own, wait

    out = run_procs(3, fn)
    for k, ((left, right), _, wait) in enumerate(out):
        assert wait is None
        assert left is None if k == 0 else np.array_equal(left, out[k - 1][1][1])
        assert right is None if k == 2 else np.array_equal(right, out[k + 1][1][0])


def test_gather():
    """Subdomains, owners, processes and snapshots joined left to right."""
    ref, res = run(6, snap_every=10), run_ranks(3, n=6, snap_every=10)
    assert res.owner == [0, 0, 1, 1, 2, 2] and len(res.procs) == 3
    assert res.time == ref.time and res.snap_t == ref.snap_t and res.runtime > 0
    assert all(map(np.array_equal, res.snap_f, ref.snap_f))


@pytest.mark.slow
@pytest.mark.skipif(MPIRUN is None, reason="mpirun not found")
@pytest.mark.parametrize("p, args", [
    (2, ["5", "even"]),       # uneven blocks 3 + 2, with and without overlap
    (3, ["8", "balanced"]),   # split by the measured busy times
    (3, ["12", "reassign"]),  # bad start, the subdomains migrate
    (3, ["3", "split"]),
    (3, ["3", "shift"]),
])
def test_mpirun(p, args):
    out = subprocess.run(
        [MPIRUN, "-n", str(p), sys.executable, "-m", "DLR_rt.tests.d1x1.mpi_check",
         *args], capture_output=True, text=True, timeout=600,
        cwd=Path(__file__).resolve().parents[3])
    assert out.returncode == 0 and "All checks passed" in out.stdout, \
        out.stdout + out.stderr
