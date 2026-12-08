"""
Check of the per-process load history (RunResult.load_hist, points_hist) under MPI.

    mpirun -n 3 python -m DLR_rt.tests.mpi_load_hist_check

proc_load used to sum the subdomain histories by the final owner, wrong as soon as
a balancer moves subdomains (reassign) or changes their size (shift, split). Now
every process records what it held in every step. Checked for all strategies:

  shape:      [process][step], one entry per time (like rank_hist)
  points:     the grid points of all processes sum to Nx in every step
  static:     identical to the old owner-based proc_load (nothing moves)
  reassign:   subdomains moved, the total load equals the sum of all subdomain
              histories in every step, but the per-process load differs from the
              owner-based one (that is the bug this fixes)
  shift:      the grid points per process change over time
  split:      the number of subdomains grows, the points still sum to Nx

Prints "All checks passed" on rank 0, else exits with an error on all ranks.
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

world = MPI.COMM_WORLD
rank, size = world.Get_rank(), world.Get_size()
assert size >= 2, "Start with at least 2 ranks"

# One-sided beam: the left subdomains need a higher rank, so the balancers act.
# Larger subdomains and tol 1e-7 as in the split/shift self-check of mpi.py
NX, N_DOMAINS = 1024, 3 * size
CASE = dict(Nmu=32, r=5, t_f=0.3, cfl=0.25, tol=1e-7, seed=0, inflow="beam",
            warmup=False, local_ic=True)
UNEVEN = [*range(size), N_DOMAINS]  # one subdomain per process, the last the rest
RUNS = {
    "static": dict(bounds=UNEVEN),
    "reassign": dict(bounds=UNEVEN, balance=dict(strategy="reassign", every=10)),
    "shift": dict(balance=dict(strategy="shift", every=10, drop_tol=1e-7,
                               min_size=8)),
    "split": dict(balance=dict(strategy="split", every=10, drop_tol=1e-7,
                               min_size=8, max_domains=2 * N_DOMAINS)),
}
checks = {}


def owner_based(res) -> np.ndarray:
    """The old proc_load: subdomain histories summed by the final owner."""
    return C.proc_load(SimpleNamespace(rank_hist=res.rank_hist, owner=res.owner,
                                       n_domains=res.n_domains), size)


for name, kw in RUNS.items():
    res = C.run_mpi(size, NX, N_DOMAINS, **CASE, **kw)
    if rank != 0:
        continue
    load, points = C.proc_load(res, size), C.proc_points(res, size)
    n_steps = len(res.time)
    bal = res.balance or {}
    checks[f"{name}: shape [process][step]"] = \
        load.shape == points.shape == (size, n_steps)
    checks[f"{name}: points sum to Nx in every step"] = bool(
        np.all(points.sum(axis=0) == NX))

    if name == "static":
        checks["static: same as owner-based"] = np.array_equal(load, owner_based(res))
    elif name == "reassign":
        total = np.array(res.rank_hist).sum(axis=0)
        checks["reassign: subdomains moved"] = bal.get("n_moved", 0) > 0
        checks["reassign: total load = sum of subdomain histories"] = \
            np.array_equal(load.sum(axis=0), total)
        checks["reassign: differs from owner-based (the old bug)"] = \
            not np.array_equal(load, owner_based(res))
    elif name == "shift":
        # n_shifts, not n_changes: shift keeps the bounds, only rows move
        checks["shift: rows moved"] = bal.get("n_shifts", 0) > 0
        checks["shift: points per process change over time"] = bool(
            np.any(points != points[:, :1]))
    elif name == "split":
        checks["split: subdomains were split"] = res.n_domains > N_DOMAINS
    print(f"{name:>8}: {bal.get('n_rebalances', 0)} rebalances, "
          f"{bal.get('n_moved', 0)} moved, {N_DOMAINS} -> {res.n_domains} subdomains, "
          f"load at the end {load[:, -1].tolist()}, points {points[:, -1].tolist()}")

ok = None
if rank == 0:
    print(f"\nLoad history on {size} processes, Nx = {NX}, {N_DOMAINS} subdomains")
    for name, passed in checks.items():
        print(f"  {'ok  ' if passed else 'FAIL'} {name}")
    ok = all(checks.values())
    print("All checks passed" if ok else "Some checks FAILED")
ok = world.bcast(ok, root=0)
sys.exit(0 if ok else 1)
