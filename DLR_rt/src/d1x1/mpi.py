"""
MPI version of the 1x1d domain decomposition.

Every rank gets a contiguous block of subdomains (n_domains >= number of ranks).
Inside a block the step is the same as serial (domains.block_step), between ranks
only one row of length Nmu per side is exchanged.

    grids, lrs, rngs = setup_domains(Nx, Nmu, r, n_domains)   # on every rank
    mine = slice_of(even_bounds(n_domains, comm.Get_size()), comm.Get_rank())
    local = integrate_mpi(lrs[mine], grids[mine], rngs[mine], t_f, dt, comm=comm)
    res = gather_result(comm, local)                          # rank 0, else None

Self-check against serial (used by the tests):
    mpirun -n 4 python -m DLR_rt.src.d1x1.mpi 8            even split, 8 subdomains
    mpirun -n 3 python -m DLR_rt.src.d1x1.mpi 8 brute      measure, then optimal split
    mpirun -n 3 python -m DLR_rt.src.d1x1.mpi 8 balanced   the same with the bisection
    mpirun -n 3 python -m DLR_rt.src.d1x1.mpi 12 reassign  rebalance every 5 steps
    mpirun -n 3 python -m DLR_rt.src.d1x1.mpi 3 split      split subdomains
    mpirun -n 3 python -m DLR_rt.src.d1x1.mpi 3 shift      move the rank interfaces

split and shift are not bit-identical (the decomposition changes during the run):
the result has to be as close to serial as a run with twice the number of fixed
subdomains.
"""
import os

# BLAS and LAPACK to 1 thread per MPI rank, has to be set before numpy is imported
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402
from tqdm import tqdm  # noqa: E402

from DLR_rt.src.d1x1.balancing.state import Subdomain  # noqa: E402
from DLR_rt.src.d1x1.domains import PhaseTimer, RunResult, block_step  # noqa: E402
from DLR_rt.src.d1x1.inflow import tanh  # noqa: E402
from DLR_rt.src.d1x1.lowrank import LR  # noqa: E402
from DLR_rt.src.grid import Grid_1x1d  # noqa: E402


def neighbours(comm):
    """Left and right neighbour rank, PROC_NULL at the physical boundary."""
    rank, size = comm.Get_rank(), comm.Get_size()
    left_nb = rank - 1 if rank > 0 else MPI.PROC_NULL
    right_nb = rank + 1 if rank < size - 1 else MPI.PROC_NULL
    return left_nb, right_nb


def exchange_edges(comm, lrs: list[LR], left_nb, right_nb,
                   from_left: np.ndarray, from_right: np.ndarray):
    """Send the outer rows of the block to the neighbours, receive theirs."""
    comm.Sendrecv(lrs[-1].last_row(), dest=right_nb, recvbuf=from_left, source=left_nb)
    comm.Sendrecv(lrs[0].first_row(), dest=left_nb, recvbuf=from_right,
                  source=right_nb)


def post_edges(comm, lrs: list[LR], left_nb, right_nb,
               from_left: np.ndarray, from_right: np.ndarray):
    """
    Like exchange_edges, but only starts the exchange and returns at once.

    Returns (requests, send buffers). from_left / from_right are filled only after
    MPI.Request.Waitall(requests); the send buffers must stay alive until then.
    Tag 0: row travelling to the right, tag 1: row travelling to the left.
    """
    send_right, send_left = lrs[-1].last_row(), lrs[0].first_row()
    reqs = [comm.Irecv(from_left, source=left_nb, tag=0),
            comm.Irecv(from_right, source=right_nb, tag=1),
            comm.Isend(send_right, dest=right_nb, tag=0),
            comm.Isend(send_left, dest=left_nb, tag=1)]
    return reqs, (send_left, send_right)


def integrate_mpi(lrs: list[LR], grids: list[Grid_1x1d], rngs: list,
                  t_f: float, dt: float, comm=MPI.COMM_WORLD,
                  tol_sing_val: float = 1e-6, drop_tol: float = 1e-6, inflow=tanh,
                  use_neighbours: bool = True, snap_every: int | None = None,
                  progress: bool = True, balancer=None,
                  busy_every: int | None = None,
                  overlap: bool = False) -> RunResult:
    """
    Integrate this rank's block of subdomains, all ranks call this together.

    Same parameters as domains.integrate_serial. Returns only this rank's
    subdomains, gather_result collects all of them on rank 0.

    balancer: a balancer of DLR_rt.src.d1x1.balancing for dynamic load balancing.
    Every balancer.every steps (before the exchange) it may move, split or reshape
    the subdomains; each Subdomain carries its rng, timer and rank history along
    (ReassignBalancer stays bit-identical to serial).

    busy_every: length of a measurement window in steps. At the end of every
    window the cumulative busy time of this rank (time in block_step) is stored in
    RunResult.busy_hist, the simulation time in RunResult.busy_t. Default: the
    update window of the balancer (balancer.every), then the window boundaries are
    exactly the rebalance points: the sample is taken after step k * every, the
    balancer acts at the top of the next loop iteration. Without a balancer (static
    split) nothing is sampled unless busy_every is given; pass the same value as the
    balanced runs to compare both on the same windows.

    Why per window: proc_busy only gives the total over the whole run. A rank that
    is overloaded in one window and underloaded in the next looks balanced in the
    total, but it still made the others wait in every step of the overloaded window
    (the edge exchange synchronises the ranks every step). See
    benchmarks.d1x1.common.window_imbalance.

    overlap: send the edge rows in the background (Isend / Irecv) and compute the
    subdomains in the middle of the block meanwhile; only the subdomains at a rank
    border wait for the rows. Same result as overlap=False, bit for bit. Only helps
    with 3 or more subdomains per rank, otherwise there is nothing to compute while
    waiting. The waiting time counts as "exchange", not as busy time.
    """
    if busy_every is None and balancer is not None:
        busy_every = balancer.every
    rank = comm.Get_rank()
    subs = [Subdomain(lr, g, rng, rank_hist=[lr.r])
            for lr, g, rng in zip(lrs, grids, rngs)]
    left_nb, right_nb = neighbours(comm)
    has_left = use_neighbours and left_nb != MPI.PROC_NULL
    has_right = use_neighbours and right_nb != MPI.PROC_NULL
    from_left = np.empty(grids[0].Nmu)
    from_right = np.empty(grids[-1].Nmu)

    proc_timer = PhaseTimer()  # exchange and rebalance of this rank
    proc_busy = 0.0  # time in block_step of this rank, whatever subdomains it has
    t = 0.0
    step = 0
    time = [t]
    snap_t, snap_f = [], []
    busy_t, busy_hist = [], []  # end time and cumulative proc_busy of every window

    # Load of this rank in every step: summed r and grid points of the subdomains it
    # held, recorded here because the balancer may move or reshape them later
    def record_load():
        load_hist.append(sum(s.lr.r for s in subs))
        points_hist.append(sum(s.grid.Nx for s in subs))

    load_hist, points_hist = [], []
    record_load()  # initial state, like rank_hist and time

    def snapshot():
        snap_t.append(t)
        snap_f.append(np.concatenate([s.lr.full() for s in subs], axis=0))

    if snap_every:
        snapshot()

    t_start = perf_counter()
    with tqdm(total=t_f / dt, desc="Running Simulation",
              disable=not progress or rank != 0) as pbar:
        while t < t_f:
            pbar.update(1)
            if t + dt > t_f:
                dt = t_f - t

            if balancer is not None:
                # Every rank keeps a non-empty contiguous block, so the neighbour
                # ranks and the exchange buffers (length Nmu) stay the same
                with proc_timer("rebalance"):
                    subs = balancer.step(step, t, subs)

            lrs = [s.lr for s in subs]
            wait = None
            waited = 0.0  # time spent in wait() inside block_step, not busy time
            if use_neighbours and overlap:
                # _send_bufs: keep the sent rows alive until Waitall
                with proc_timer("exchange"):
                    reqs, _send_bufs = post_edges(comm, lrs, left_nb, right_nb,
                                                  from_left, from_right)

                def wait(reqs=reqs):
                    nonlocal waited
                    t1 = perf_counter()
                    with proc_timer("exchange"):
                        MPI.Request.Waitall(reqs)
                    waited += perf_counter() - t1
            elif use_neighbours:
                with proc_timer("exchange"):
                    exchange_edges(comm, lrs, left_nb, right_nb, from_left, from_right)

            t0 = perf_counter()
            block_step(lrs, [s.grid for s in subs], [s.rng for s in subs],
                       [s.timer for s in subs], t, dt, tol_sing_val, drop_tol,
                       inflow, use_neighbours,
                       outer_left=from_left if has_left else None,
                       outer_right=from_right if has_right else None,
                       wait=wait)
            proc_busy += perf_counter() - t0 - waited
            t += dt
            step += 1
            time.append(t)

            if busy_every and step % busy_every == 0:  # end of a window
                busy_t.append(t)
                busy_hist.append(proc_busy)

            for s, lr in zip(subs, lrs):  # block_step updated lrs in place
                s.lr = lr
                s.rank_hist.append(lr.r)
            record_load()  # the subdomains this rank computed in this step
            if snap_every and (step % snap_every == 0 or t >= t_f):
                snapshot()

    return RunResult(
        lrs=[s.lr for s in subs],
        grids=[s.grid for s in subs],
        time=time,
        rank_hist=[s.rank_hist for s in subs],
        timings=[s.timer.times for s in subs],
        mem_peak=[s.timer.mem_peak for s in subs],
        busy_t=busy_t,
        busy_hist=[busy_hist],
        snap_t=snap_t,
        snap_f=snap_f,
        runtime=perf_counter() - t_start,
        owner=[rank] * len(subs),
        proc_timings=[proc_timer.times],
        proc_busy=[proc_busy],
        balance=balancer.summary() if balancer is not None else {},
        load_hist=[load_hist],
        points_hist=[points_hist],
    )


def gather_result(comm, local: RunResult, root: int = 0) -> RunResult | None:
    """Collect all subdomains on root (left to right), None on the other ranks."""
    parts = comm.gather(local, root=root)
    if comm.Get_rank() != root:
        return None

    def join(attr):
        return [x for p in parts for x in getattr(p, attr)]

    return RunResult(
        lrs=join("lrs"),
        grids=join("grids"),
        time=local.time,
        rank_hist=join("rank_hist"),
        timings=join("timings"),
        mem_peak=join("mem_peak"),
        snap_t=local.snap_t,
        snap_f=[np.concatenate([p.snap_f[k] for p in parts], axis=0)
                for k in range(len(local.snap_f))],
        runtime=max(p.runtime for p in parts),  # slowest rank
        owner=join("owner"),
        proc_timings=join("proc_timings"),
        proc_busy=join("proc_busy"),
        balance=local.balance,  # the same on every rank
        busy_t=local.busy_t,  # the same windows on every rank
        busy_hist=join("busy_hist"),  # [rank][window]
        load_hist=join("load_hist"),  # [rank][step]
        points_hist=join("points_hist"),  # [rank][step]
    )


if __name__ == "__main__":
    # brute / balanced: first an even run, its busy time per subdomain gives the
    # weights, then the same run with the balanced split. reassign: a deliberately
    # bad start that the balancer has to repair. All of these have to be
    # bit-identical to serial, only the owners change. split / shift change the
    # geometry: close to serial instead.
    import sys

    from DLR_rt.src.d1x1.balancing import make_balancer
    from DLR_rt.src.d1x1.balancing.partition import (
        balanced_bounds,
        balanced_bounds_brute,
        even_bounds,
        measured_weights,
        slice_of,
    )
    from DLR_rt.src.d1x1.domains import integrate_serial, setup_domains
    from DLR_rt.src.d1x1.inflow import beam

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    n_domains = int(sys.argv[1]) if len(sys.argv) > 1 else size
    mode = sys.argv[2] if len(sys.argv) > 2 else "even"
    assert mode in ("even", "brute", "balanced", "reassign", "split", "shift"), \
        f"Unknown mode {mode}"
    geometry = mode in ("split", "shift")  # the decomposition changes, not identical
    setup = dict(Nx=256, Nmu=64, r=5, n_domains=n_domains, seed=0)
    run = dict(t_f=0.2, dt=1e-3, tol_sing_val=1e-5, drop_tol=1e-5, snap_every=10)
    if mode != "even":
        # One-sided beam: the left subdomains need a higher rank, the cost differs
        run["inflow"] = beam
    if geometry:
        # Larger subdomains with a higher rank (tol 1e-7), else a split never pays
        # off: the halves pay the fixed cost and the Nmu r^2 + r^3 part twice
        setup.update(Nx=1024, Nmu=32)
        run.update(t_f=0.3, dt=0.25 / 1025, tol_sing_val=1e-7, drop_tol=1e-7)

    def run_mpi(bounds, balancer=None, overlap=False, **override):
        """All ranks together with the split bounds, result on rank 0."""
        grids, lrs, rngs = setup_domains(**setup)
        mine = slice_of(bounds, rank)
        comm.Barrier()
        local = integrate_mpi(lrs[mine], grids[mine], rngs[mine], comm=comm,
                              progress=False, balancer=balancer, overlap=overlap,
                              **{**run, **override})
        return gather_result(comm, local)

    # Warm-up (BLAS setup, MPI connections, page faults), else the first run is
    # slower and the speedups of the runs after it look too good
    run_mpi(even_bounds(n_domains, size), t_f=20 * run["dt"])
    results = {"even": run_mpi(even_bounds(n_domains, size))}
    if mode == "even":
        # Non-blocking exchange: has to be bit-identical as well
        results["even overlap"] = run_mpi(even_bounds(n_domains, size), overlap=True)
    bal = None
    if mode == "reassign":
        start = [*range(size), n_domains]  # one subdomain per rank, the last the rest
        # Overlap while subdomains move between the ranks, with its own balancer
        results["reassign overlap"] = run_mpi(
            start, make_balancer("reassign", comm, start, every=5), overlap=True)
        bal = make_balancer("reassign", comm, start, every=5)
        results[mode] = run_mpi(start, bal)
    elif geometry:
        start = even_bounds(n_domains, size)
        bal = make_balancer(mode, comm, start, every=10, drop_tol=run["drop_tol"],
                            min_size=8)
        results[mode] = run_mpi(start, bal)
    elif mode != "even":
        # Weights from the even run, computed on rank 0 and the same on every rank
        weights = comm.bcast(measured_weights(results["even"].timings)
                             if rank == 0 else None, root=0)
        split = balanced_bounds_brute if mode == "brute" else balanced_bounds
        results[mode] = run_mpi(split(weights, size))
    if bal is not None and rank == 0:
        s = bal.summary()
        print(f"{mode}: {s['n_rebalances']} rebalances, {s['n_changes']} changes, "
              f"{s['n_moved']} moved, {n_domains} -> {s['n_domains']} subdomains, "
              f"final bounds {bal.bounds}")
        for t, sizes, b in s["layout"][:3] + s["layout"][-2:]:
            print(f"  t = {t:.3f}: sizes {sizes}, bounds {b}")

    if rank == 0:
        grids, lrs, rngs = setup_domains(**setup)
        ser = integrate_serial(lrs, grids, rngs, progress=False, **run)

        all_ok = True
        if geometry:
            res = results[mode]
            grids2, lrs2, rngs2 = setup_domains(**{**setup, "n_domains": 2 * n_domains})
            ser2 = integrate_serial(lrs2, grids2, rngs2, progress=False, **run)

            def rel(a, b):
                return np.linalg.norm(a - b) / np.linalg.norm(b)

            d_geom = rel(res.f(), ser.f())
            d_ref = rel(ser2.f(), ser.f())  # n vs 2n fixed subdomains
            s = res.balance
            checks = {
                "same grid": np.array_equal(np.concatenate([g.X for g in res.grids]),
                                            np.concatenate([g.X for g in ser.grids])),
                "rank history": all(len(h) == len(ser.time) for h in res.rank_hist)
                and res.time == ser.time,
                "snapshots": len(res.snap_f) == len(ser.snap_f)
                and all(a.shape == b.shape for a, b in zip(res.snap_f, ser.snap_f)),
                "bookkeeping": s["n_domains"] == res.n_domains
                and [res.owner.count(i) for i in range(size)]
                == np.diff(bal.bounds).tolist()
                and s["layout"][-1][1] == [g.Nx for g in res.grids],
                "close to serial": d_geom < 10 * max(d_ref, 1e-6),
            }
            print(f"\n{mode} vs serial ({n_domains} domains): rel. L2 {d_geom:.1e}, "
                  f"serial {n_domains} vs {2 * n_domains} domains: {d_ref:.1e}")
            print(f"  busy per rank {[round(b, 3) for b in res.proc_busy]} s, "
                  f"speedup vs serial {ser.runtime / res.runtime:.2f}")
            for name, ok in checks.items():
                print(f"  {name}: {ok}")
            all_ok = all(checks.values())
        for name, res in results.items():
            if name in ("split", "shift"):  # not identical by design, checked above
                continue
            identical = (np.array_equal(res.f(), ser.f())
                         and len(res.snap_f) == len(ser.snap_f)
                         and all(map(np.array_equal, res.snap_f, ser.snap_f))
                         and res.rank_hist == ser.rank_hist)
            all_ok = all_ok and identical
            busy = res.proc_busy  # per rank, correct also if subdomains migrated
            print(f"\n{name}: {size} ranks, {n_domains} domains "
                  f"{[res.owner.count(i) for i in range(size)]}, "
                  f"bit-identical to serial: {identical}, "
                  f"speedup vs serial {ser.runtime / res.runtime:.2f}")
            print(f"  busy per rank {[round(b, 3) for b in busy]} s, "
                  f"max / mean {max(busy) / np.mean(busy):.2f}")
        if mode != "even":
            print(f"\n{mode} vs even split: "
                  f"{results['even'].runtime / results[mode].runtime:.2f}x faster")

        assert all_ok
        print("All checks passed")
