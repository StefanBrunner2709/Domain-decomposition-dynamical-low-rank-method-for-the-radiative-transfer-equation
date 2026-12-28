"""
MPI against serial, started by test_mpi.py:

    mpirun -n 3 python -m DLR_rt.tests.d2x1.mpi_check
"""
from DLR_rt.src.d2x1.mpi import MPI, gather  # first: sets BLAS to one thread

import numpy as np  # noqa: E402

from DLR_rt.src.d2x1.problems import PROBLEMS  # noqa: E402
from DLR_rt.src.d2x1.solver import integrate  # noqa: E402

comm = MPI.COMM_WORLD
for name, N in dict(lattice=42, hohlraum=40, linesource=40).items():
    problem = PROBLEMS[name]
    grids = problem.grids(N, N, 32, min_rank=4)
    for y_edges in ("new", "old"):
        args = problem, grids, 0.05, 0.5 / N, 1e-6, y_edges
        res = gather(comm, integrate(*args, progress=False, comm=comm))
        if res is not None:  # process 0
            ref = integrate(*args, progress=False)
            assert np.array_equal(res.f(), ref.f()), (name, y_edges)
            assert res.ranks == ref.ranks and res.time == ref.time
if comm.Get_rank() == 0:
    print(f"All checks passed on {comm.Get_size()} processes")
