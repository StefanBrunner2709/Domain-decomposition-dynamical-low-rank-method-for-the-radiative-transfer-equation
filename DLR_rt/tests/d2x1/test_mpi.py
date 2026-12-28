"""Tests for DLR_rt/src/d2x1/mpi.py, with real mpirun runs (slow: pytest -m slow)."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

from DLR_rt.src.d2x1.grid import subgrids
from DLR_rt.src.d2x1.mpi import Halo, distribute, gather
from DLR_rt.src.d2x1.problems import HOHLRAUM, LATTICE
from DLR_rt.src.d2x1.solver import integrate

# mpirun of the same environment as the running python, else from PATH
MPIRUN = (shutil.which("mpirun", path=str(Path(sys.executable).parent))
          or shutil.which("mpirun"))


def test_distribute():
    """Equal subdomains: equally many each. The process never decreases with k."""
    assert distribute(subgrids(10, 4, 8, nx=5), 2) == [0, 0, 1, 1, 1]
    grids = LATTICE.grids(42, 42, 8)
    assert np.bincount(distribute(grids, 7)).tolist() == [7] * 7
    assert distribute(grids, 49) == list(range(49))
    for p in (1, 3, 8):
        owner = distribute(HOHLRAUM.grids(40, 40, 8, min_rank=4), p)
        assert owner == sorted(owner) and 0 <= owner[0] and owner[-1] < p


def test_one_process_is_serial():
    grids = LATTICE.grids(42, 42, 8)
    assert Halo(MPI.COMM_SELF, grids, 7).exchange({(0, "right"): None}) == {}
    args = LATTICE, grids, 0.03, 0.01
    res = gather(MPI.COMM_SELF, integrate(*args, progress=False, comm=MPI.COMM_SELF))
    ref = integrate(*args, progress=False)
    assert np.array_equal(res.f(), ref.f()) and res.ranks == ref.ranks


@pytest.mark.slow
@pytest.mark.skipif(MPIRUN is None, reason="mpirun not found")
@pytest.mark.parametrize("p", [2, 3, 8])  # 8: a process without subdomain (hohlraum)
def test_mpirun(p):
    """All problems, "new" and "old": bit by bit the serial result."""
    out = subprocess.run(
        [MPIRUN, "-n", str(p), sys.executable, "-m", "DLR_rt.tests.d2x1.mpi_check"],
        capture_output=True, text=True, timeout=600,
        cwd=Path(__file__).resolve().parents[3])
    assert out.returncode == 0 and "All checks passed" in out.stdout, \
        out.stdout + out.stderr
