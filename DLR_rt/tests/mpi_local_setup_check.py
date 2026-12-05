"""
End-to-end check of the local setup (setup_domains(local_ic=True, mine=...)) under MPI.

    mpirun -n 4 python -m DLR_rt.tests.mpi_local_setup_check

1. Ownership: every rank builds only its own subdomains. Gathered on rank 0 they
   are bit-identical to the full local_ic setup (grid X, U, S, V).
2. Pipeline: run_mpi(local_ic=True) on p = 1, 2, ..., size processes, with an
   uneven split and with the reassign balancer, is bit-identical to
   run_serial(local_ic=True) with the same subdomains.
3. local_ic=False (old setup, global np.random) gives the same result: the initial
   condition has S = 0, so the first step replaces the random initial basis.

Prints "All checks passed" on rank 0, else exits with an error on all ranks.
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import sys  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

from DLR_rt.src.d1x1.balancing.partition import even_bounds, slice_of  # noqa: E402
from DLR_rt.src.d1x1.domains import setup_domains  # noqa: E402

world = MPI.COMM_WORLD
rank, size = world.Get_rank(), world.Get_size()

NX, N_DOMAINS = 512, 8  # 8 subdomains: uneven blocks for size = 3
assert N_DOMAINS >= size, "Start with at most 8 ranks"
# beam: the left subdomains get a higher rank, so the blocks really differ
CASE = dict(Nmu=32, r=5, t_f=0.05, cfl=0.25, tol=1e-6, seed=3, inflow="beam",
            warmup=False)
checks = {}


def same_lr(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in ((a.U, b.U), (a.S, b.S), (a.V, b.V)))


### 1. Ownership: only the own subdomains, and they are the right ones

bounds = even_bounds(N_DOMAINS, size)
mine = slice_of(bounds, rank)
grids, lrs, rngs = setup_domains(NX, CASE["Nmu"], CASE["r"], N_DOMAINS, CASE["seed"],
                                 local_ic=True, mine=mine)
n_own = bounds[rank + 1] - bounds[rank]
own_ok = len(grids) == len(lrs) == len(rngs) == n_own and \
    sum(lr.U.shape[0] for lr in lrs) == sum(g.Nx for g in grids)
parts = world.gather((own_ok, grids, lrs), root=0)
if rank == 0:
    g_all, lr_all, _ = setup_domains(NX, CASE["Nmu"], CASE["r"], N_DOMAINS,
                                     CASE["seed"], local_ic=True)
    g_mpi = [g for _, gs, _ in parts for g in gs]
    lr_mpi = [lr for _, _, ls in parts for lr in ls]
    checks["only own subdomains per rank"] = all(ok for ok, _, _ in parts)
    checks["gathered grids = full setup"] = len(g_mpi) == N_DOMAINS and all(
        np.array_equal(a.X, b.X) and a.dx == b.dx for a, b in zip(g_all, g_mpi))
    checks["gathered U, S, V = full setup"] = all(
        same_lr(a, b) for a, b in zip(lr_all, lr_mpi))

### 2. Pipeline: bit-identical to serial for every p

ser = None
if rank == 0:
    ser = C.run_serial(NX, N_DOMAINS, **CASE, local_ic=True)

ps = sorted({p for p in (1, 2, 4, 8) if p <= size} | {size})
for p in ps:
    res = C.run_mpi(p, NX, N_DOMAINS, **CASE, local_ic=True)
    if rank == 0:
        checks[f"p = {p}: identical to serial"] = C.identical(res, ser)

# Uneven split: one subdomain on each rank but the last, which gets the rest
uneven = [*range(size), N_DOMAINS]
res = C.run_mpi(size, NX, N_DOMAINS, **CASE, local_ic=True, bounds=uneven)
if rank == 0:
    checks[f"uneven bounds {uneven}: identical to serial"] = C.identical(res, ser)

# Reassign moves whole subdomains (with their rng) between ranks: still identical
if size > 1:
    res = C.run_mpi(size, NX, N_DOMAINS, **CASE, local_ic=True, bounds=uneven,
                    balance=dict(strategy="reassign", every=5))
    if rank == 0:
        checks["reassign balancer: identical to serial"] = C.identical(res, ser)

### 3. Same result as the old setup: S = 0 in the initial condition, so K = U S and
### L = V S^T are exactly 0 in the first step and the random initial basis is
### replaced completely (the add_basis rngs (seed, i) are the same in both)

res_global = C.run_mpi(size, NX, N_DOMAINS, **CASE, local_ic=False)
if rank == 0:
    checks["local_ic=False (old setup): identical"] = C.identical(res_global, ser)
    checks["finite"] = bool(np.all(np.isfinite(ser.f())))

### Result

ok = None
if rank == 0:
    print(f"\nLocal setup on {size} ranks, Nx = {NX}, {N_DOMAINS} subdomains, "
          f"blocks {np.diff(bounds).tolist()}, final ranks "
          f"{[h[-1] for h in ser.rank_hist]}")
    for name, passed in checks.items():
        print(f"  {'ok  ' if passed else 'FAIL'} {name}")
    ok = all(checks.values())
    print("All checks passed" if ok else "Some checks FAILED")
ok = world.bcast(ok, root=0)
sys.exit(0 if ok else 1)
