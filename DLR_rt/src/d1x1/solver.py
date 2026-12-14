""" 
One time step and the time loop, the same for serial and MPI runs.

    subs = setup(Nx=256, Nmu=64, r0=5, n=4)
    res = integrate(subs, t_f=0.5, dt=1e-3, tol=1e-5, inflow=beam)        # serial
    res = integrate(mine, t_f, dt, comm=comm, balancer=bal, overlap=True)  # MPI
"""
from time import perf_counter

import numpy as np
from tqdm import tqdm

from DLR_rt.src.d1x1.domains import Subdomain
from DLR_rt.src.d1x1.inflow import tanh
from DLR_rt.src.d1x1.lowrank import add_basis, boundary_values, drop_basis, psi_step
from DLR_rt.src.d1x1.result import Proc, RunResult

def step(subs: list[Subdomain], t: float, dt: float, tol: float, inflow,
         left=None, right=None, wait=None):
    """
    One time step of a block of neighbouring subdomains (serial: all, MPI: one rank's).

    Boundary values come from the neighbour in the block, at the block ends from the
    rows left / right of the neighbouring ranks, else from the physical inflow.
    wait(): the rows are still arriving (overlap), the border subdomains go last.
    """ 
    n = len(subs)
    firsts = [s.lr.first_row() for s in subs]  # old values: the order may change
    lasts = [s.lr.last_row() for s in subs]

    def update(i):
        s = subs[i]
        with s.timer("F_b"):
            bl, br = inflow(t, s.grid.MU)
            bl = lasts[i - 1] if i > 0 else (bl if left is None else left)
            br = firsts[i + 1] if i < n - 1 else (br if right is None else right)
            F_b = boundary_values(s.lr, s.grid, bl, br)
        with s.timer("add_basis"):
            lr = add_basis(s.lr, s.grid, F_b, tol, s.rng)
        with s.timer("PSI"):
            lr = psi_step(lr, s.grid, F_b, dt)
        with s.timer("drop_basis"):
            s.lr = drop_basis(lr, s.grid, tol)
        s.rank_hist.append(s.lr.r)

    border = {i for i, row in ((0, left), (n - 1, right)) if wait and row is not None}
    for i in range(n):
        if i not in border:
            update(i)
    if wait:
        wait()
    for i in sorted(border):
        update(i)

def integrate(subs: list[Subdomain], t_f: float, dt: float, tol: float = 1e-6,
              inflow=tanh, *, comm=None, balancer=None, overlap: bool = False,
              isolated: bool = False, snap_every: int | None = None,
              progress: bool = True) -> RunResult:
    """
    Advance the subdomains (left to right) to t_f.

    comm: None = serial. MPI: every rank passes its own block, mpi.gather joins them.
    balancer: every balancer.every steps it may move, split or reshape subdomains.
    overlap: exchange the edge rows in the background while the inner subdomains run.
    isolated: negative control, every subdomain sees only the physical inflow.
    snap_every: store the full f every snap_every steps and at t_f.
    """
    subs, proc, rank, halo = list(subs), Proc(), 0, None
    if comm is not None:
        from DLR_rt.src.d1x1.mpi import Halo  # mpi4py only for MPI runs
        rank = comm.Get_rank()
        if not isolated:
            halo = Halo(comm, subs[0].grid.Nmu, proc.timer)
    t, n_steps, time, snap_t, snap_f = 0.0, 0, [0.0], [], []

    def snapshot():
        snap_t.append(t)
        snap_f.append(np.concatenate([s.lr.full() for s in subs]))

    proc.record(subs)
    if snap_every:
        snapshot()
    t_start = perf_counter()
    with tqdm(total=t_f / dt, desc="Running Simulation",
              disable=not progress or rank != 0) as bar:
        while t < t_f:
            bar.update(1)
            if t + dt > t_f:  # not min(): keeps the last dt bit-identical
                dt = t_f - t
            if balancer is not None:
                with proc.timer("rebalance"):
                    subs = balancer.step(n_steps, t, subs)
            left = right = wait = None
            if halo is not None:
                left, right, wait = halo.exchange(subs, overlap)
            t0 = perf_counter()
            for block in ([[s] for s in subs] if isolated else [subs]):
                step(block, t, dt, tol, inflow, left, right, wait)
            busy = perf_counter() - t0 - (halo.waited if halo else 0.0)
            t += dt
            n_steps += 1
def integrate(subs: list[Subdomain], t_f: float, dt: float, tol: float = 1e-6,
              inflow=tanh, *, comm=None, balancer=None, overlap: bool = False,
              isolated: bool = False, snap_every: int | None = None,
              progress: bool = True) -> RunResult:
    """
    Advance the subdomains (left to right) to t_f.

    comm: None = serial. MPI: every rank passes its own block, mpi.gather joins them.
    balancer: every balancer.every steps it may move, split or reshape subdomains.
    overlap: exchange the edge rows in the background while the inner subdomains run.
    isolated: negative control, every subdomain sees only the physical inflow.
    snap_every: store the full f every snap_every steps and at t_f.
    """
    subs, proc, rank, halo = list(subs), Proc(), 0, None
    if comm is not None:
        from DLR_rt.src.d1x1.mpi import Halo  # mpi4py only for MPI runs
        rank = comm.Get_rank()
        if not isolated:
            halo = Halo(comm, subs[0].grid.Nmu, proc.timer)
    t, n_steps, time, snap_t, snap_f = 0.0, 0, [0.0], [], []

    def snapshot():
        snap_t.append(t)
        snap_f.append(np.concatenate([s.lr.full() for s in subs]))

    proc.record(subs)
    if snap_every:
        snapshot()
    t_start = perf_counter()
    with tqdm(total=t_f / dt, desc="Running Simulation",
              disable=not progress or rank != 0) as bar:
        while t < t_f:
            bar.update(1)
            if t + dt > t_f:  # not min(): keeps the last dt bit-identical
                dt = t_f - t
            if balancer is not None:
                with proc.timer("rebalance"):
                    subs = balancer.step(n_steps, t, subs)
            left = right = wait = None
            if halo is not None:
                left, right, wait = halo.exchange(subs, overlap)
            t0 = perf_counter()
            for block in ([[s] for s in subs] if isolated else [subs]):
                step(block, t, dt, tol, inflow, left, right, wait)
            busy = perf_counter() - t0 - (halo.waited if halo else 0.0)
            t += dt
            n_steps += 1
            time.append(t)
            proc.record(subs, busy)
            if snap_every and (n_steps % snap_every == 0 or t >= t_f):
                snapshot()
    return RunResult(subs, time, [proc], [rank] * len(subs), perf_counter() - t_start,
                     snap_t, snap_f, balancer.summary() if balancer else {})          




