"""
Tests for DLR_rt/src/d1x1/mpi.py.

The MPI runs start mpirun with tests/mpi_selfcheck.py, which compares the gathered
result with the serial run bit by bit (split / shift: close to serial, the
decomposition changes during the run).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

mpi = pytest.importorskip("DLR_rt.src.d1x1.mpi")
from mpi4py import MPI  # noqa: E402

# mpirun of the same environment as the running python, else from PATH
MPIRUN = (shutil.which("mpirun", path=str(Path(sys.executable).parent))
          or shutil.which("mpirun"))


class FakeComm:
    def __init__(self, rank, size):
        self.rank, self.size = rank, size

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size


@pytest.mark.parametrize("rank, size, left, right", [
    (0, 1, MPI.PROC_NULL, MPI.PROC_NULL), (0, 3, MPI.PROC_NULL, 1),
    (1, 3, 0, 2), (2, 3, 1, MPI.PROC_NULL)])
def test_halo_neighbours(rank, size, left, right):
    halo = mpi.Halo(FakeComm(rank, size), 8, timer=None)
    assert (halo.left, halo.right) == (left, right)


@pytest.mark.skipif(MPIRUN is None, reason="mpirun not found")
@pytest.mark.parametrize("n_procs, args", [
    (2, ["2"]),               # one subdomain per rank
    (2, ["5"]),               # uneven blocks 3 + 2
    (3, ["8", "brute"]),      # optimal split from measured weights
    (3, ["8", "balanced"]),   # the same with the bisection
    (3, ["12", "reassign"]),  # bad start, the balancer migrates subdomains
    (3, ["3", "split"]),      # SplitBalancer, close to serial instead of identical
    (3, ["3", "shift"]),      # ShiftBalancer, close to serial
])
def test_mpi_matches_serial(n_procs, args):
    out = subprocess.run(
        [MPIRUN, "-n", str(n_procs), sys.executable, "-m", "DLR_rt.tests.mpi_selfcheck",
         *args],
        capture_output=True, text=True, timeout=300,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "All checks passed" in out.stdout


@pytest.mark.skipif(MPIRUN is None, reason="mpirun not found")
def test_load_history_with_balancers():
    """Per-process load recorded in every step, right with reassign/shift/split."""
    out = subprocess.run(
        [MPIRUN, "-n", "3", sys.executable, "-m", "DLR_rt.tests.mpi_load_hist_check"],
        capture_output=True, text=True, timeout=600,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "All checks passed" in out.stdout
