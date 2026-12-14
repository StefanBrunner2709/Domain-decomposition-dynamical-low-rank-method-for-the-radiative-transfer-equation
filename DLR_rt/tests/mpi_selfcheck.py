"""
Real MPI runs against serial, started by test_mpi_1x1d under mpirun:

    mpirun -n 4 python -m DLR_rt.tests.mpi_selfcheck 8            even split, 8 subdomains
    mpirun -n 3 python -m DLR_rt.tests.mpi_selfcheck 8 brute      measure, then optimal split
    mpirun -n 3 python -m DLR_rt.tests.mpi_selfcheck 8 balanced   the same with the bisection
    mpirun -n 3 python -m DLR_rt.tests.mpi_selfcheck 12 reassign  rebalance every 5 steps
    mpirun -n 3 python -m DLR_rt.tests.mpi_selfcheck 3 split      split subdomains
    mpirun -n 3 python -m DLR_rt.tests.mpi_selfcheck 3 shift      move the rank interfaces

even, brute, balanced and reassign (also with overlap) have to be bit-identical to
serial, only the owners change. split and shift change the decomposition during
the run: they have to be as close to serial as a run with twice the number of
fixed subdomains.
"""
from DLR_rt.src.d1x1 import mpi  # first: sets the BLAS threads before numpy

import sys  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

from DLR_rt.src.d1x1.balancing import make_balancer  # noqa: E402
from DLR_rt.src.d1x1.balancing.partition import (  # noqa: E402
    balanced_bounds,
    balanced_bounds_brute,
    even_bounds,
    measured_weights,
    slice_of,
)
from DLR_rt.src.d1x1.domains import setup  # noqa: E402
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.solver import integrate  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
n_domains = int(sys.argv[1]) if len(sys.argv) > 1 else size
mode = sys.argv[2] if len(sys.argv) > 2 else "even"
assert mode in ("even", "brute", "balanced", "reassign", "split", "shift"), mode
geometry = mode in ("split", "shift")  # the decomposition changes, not identical
SETUP = dict(Nx=256, Nmu=64, r0=5, n=n_domains, seed=0)
RUN = dict(t_f=0.2, dt=1e-3, tol=1e-5, snap_every=10, progress=False)
if mode != "even":
    RUN["inflow"] = beam  # one-sided: the left subdomains need a higher rank
if geometry:
    # Larger subdomains with a higher rank, else a split never pays off
    SETUP.update(Nx=1024, Nmu=32)
    RUN.update(t_f=0.3, dt=0.25 / 1025, tol=1e-7)


def run_mpi(bounds, balancer=None, overlap=False, **override):
    """All ranks together with the split bounds, result on rank 0."""
    subs = setup(**SETUP, mine=slice_of(bounds, rank))
    comm.Barrier()
    local = integrate(subs, comm=comm, balancer=balancer, overlap=overlap,
                      **{**RUN, **override})
    return mpi.gather(comm, local)


def identical(a, b) -> bool:
    return (np.array_equal(a.f(), b.f()) and a.rank_hist == b.rank_hist
            and len(a.snap_f) == len(b.snap_f)
            and all(map(np.array_equal, a.snap_f, b.snap_f)))


run_mpi(even_bounds(n_domains, size), t_f=20 * RUN["dt"])  # warm-up
results = {"even": run_mpi(even_bounds(n_domains, size))}
if mode == "even":
    results["even overlap"] = run_mpi(even_bounds(n_domains, size), overlap=True)
bal = None
if mode == "reassign":
    start = [*range(size), n_domains]  # one subdomain per rank, the last the rest
    results["reassign overlap"] = run_mpi(
        start, make_balancer("reassign", comm, start, every=5), overlap=True)
    bal = make_balancer("reassign", comm, start, every=5)
    results[mode] = run_mpi(start, bal)
elif geometry:
    start = even_bounds(n_domains, size)
    bal = make_balancer(mode, comm, start, every=10, drop_tol=RUN["tol"], min_size=8)
    results[mode] = run_mpi(start, bal)
elif mode != "even":
    # weights from the even run, computed on rank 0 and the same on every rank
    weights = comm.bcast(measured_weights(results["even"].timings)
                         if rank == 0 else None, root=0)
    split = balanced_bounds_brute if mode == "brute" else balanced_bounds
    results[mode] = run_mpi(split(weights, size))

if rank == 0:
    ser = integrate(setup(**SETUP), **RUN)
    checks = {}
    if geometry:
        res, s = results[mode], results[mode].balance
        ser2 = integrate(setup(**{**SETUP, "n": 2 * n_domains}), **RUN)

        def rel(a, b):
            return np.linalg.norm(a - b) / np.linalg.norm(b)

        d_geom, d_ref = rel(res.f(), ser.f()), rel(ser2.f(), ser.f())
        checks.update({
            f"{mode}: same grid": np.array_equal(
                np.concatenate([g.X for g in res.grids]),
                np.concatenate([g.X for g in ser.grids])),
            f"{mode}: rank history": res.time == ser.time
            and all(len(h) == len(ser.time) for h in res.rank_hist),
            f"{mode}: bookkeeping": s["n_domains"] == res.n_domains
            and [res.owner.count(i) for i in range(size)] == np.diff(bal.bounds).tolist()
            and s["layout"][-1][1] == [g.Nx for g in res.grids],
            f"{mode}: close to serial": d_geom < 10 * max(d_ref, 1e-6),
        })
        print(f"{mode}: rel. L2 to serial {d_geom:.1e}, serial n vs 2n {d_ref:.1e}, "
              f"{n_domains} -> {s['n_domains']} subdomains")
    for name, res in results.items():
        if name not in ("split", "shift"):
            checks[f"{name}: bit-identical to serial"] = identical(res, ser)
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    assert all(checks.values())
    print("All checks passed")
