"""
Real MPI runs against serial, started by test_mpi.py (pytest -m slow):

    mpirun -n 2 python -m DLR_rt.tests.d1x1.mpi_check 5 even       uneven blocks, overlap
    mpirun -n 3 python -m DLR_rt.tests.d1x1.mpi_check 8 balanced   split by measured times
    mpirun -n 3 python -m DLR_rt.tests.d1x1.mpi_check 12 reassign  bad start, migration
    mpirun -n 3 python -m DLR_rt.tests.d1x1.mpi_check 3 split
    mpirun -n 3 python -m DLR_rt.tests.d1x1.mpi_check 3 shift

even, balanced and reassign are bit-identical to serial (only the owners change).
split and shift change the decomposition: as close to serial as serial with twice
the subdomains. Always: the grid points of all processes sum to Nx in every step.
Prints "All checks passed" on rank 0.
"""
from DLR_rt.src.d1x1 import mpi  # first: sets the BLAS threads before numpy

import sys  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

from DLR_rt.src.d1x1.balancing import make_balancer  # noqa: E402
from DLR_rt.src.d1x1.balancing.partition import (  # noqa: E402
    balanced_bounds,
    even_bounds,
    slice_of,
)
from DLR_rt.src.d1x1.domains import setup  # noqa: E402
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.solver import integrate  # noqa: E402

comm = MPI.COMM_WORLD
rank, p = comm.Get_rank(), comm.Get_size()
n, mode = int(sys.argv[1]), sys.argv[2]
assert mode in ("even", "balanced", "reassign", "split", "shift"), mode
geometry = mode in ("split", "shift")
# split / shift: larger subdomains with a higher rank, else a change never pays off
SETUP = dict(Nx=1024, Nmu=32) if geometry else dict(Nx=256, Nmu=64)
RUN = dict(t_f=0.3, dt=0.25 / 1025, tol=1e-7) if geometry else \
    dict(t_f=0.2, dt=1e-3, tol=1e-5)
RUN.update(inflow=beam, snap_every=10, progress=False)


def run_mpi(bounds, balance=None, overlap=False):
    """All processes together, the result on rank 0."""
    bal = make_balancer(comm=comm, bounds=bounds, **balance) if balance else None
    subs = setup(**SETUP, r0=5, n=n, mine=slice_of(bounds, rank))
    return mpi.gather(comm, integrate(subs, comm=comm, balancer=bal, overlap=overlap,
                                      **RUN))


def identical(a, b) -> bool:
    return (np.array_equal(a.f(), b.f()) and a.rank_hist == b.rank_hist
            and all(map(np.array_equal, a.snap_f, b.snap_f)))


even = even_bounds(n, p)
results = {}
if mode == "even":
    results["even"] = run_mpi(even)
    results["even overlap"] = run_mpi(even, overlap=True)
elif mode == "balanced":
    ref = run_mpi(even)  # measured busy time of every subdomain, then the best split
    w = comm.bcast([sum(t.values()) for t in ref.timings] if rank == 0 else None)
    results["balanced"] = run_mpi(balanced_bounds(w, p))
elif mode == "reassign":
    start = [*range(p), n]  # one subdomain per process, the last one the rest
    for overlap in (False, True):
        results[f"reassign overlap={overlap}"] = run_mpi(
            start, dict(strategy="reassign", every=5), overlap)
else:
    results[mode] = run_mpi(even, dict(strategy=mode, every=10, drop_tol=RUN["tol"],
                                       min_size=8))

if rank == 0:
    ser = integrate(setup(**SETUP, r0=5, n=n), **RUN)
    checks = {}
    for name, res in results.items():
        checks[f"{name}: points sum to Nx in every step"] = bool(np.all(
            np.sum([q.points for q in res.procs], axis=0) == SETUP["Nx"]))
        if not geometry:
            checks[f"{name}: bit-identical to serial"] = identical(res, ser)
            continue
        ser2 = integrate(setup(**SETUP, r0=5, n=2 * n), **RUN)
        rel = np.linalg.norm(res.f() - ser.f()) / np.linalg.norm(ser.f())
        ref = np.linalg.norm(ser2.f() - ser.f()) / np.linalg.norm(ser.f())
        checks[f"{name}: close to serial ({rel:.1e}, n vs 2n {ref:.1e})"] = \
            rel < 10 * max(ref, 1e-6)
        checks[f"{name}: sizes as in the layout"] = \
            [g.Nx for g in res.grids] == res.balance["layout"][-1][1]
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    assert all(checks.values())
    print("All checks passed")
