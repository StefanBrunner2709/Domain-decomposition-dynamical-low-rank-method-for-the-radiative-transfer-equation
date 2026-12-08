"""
Subdomains of the 1x1d problem and the serial domain decomposition.

Everything the serial and the MPI version share: setup of the subdomains, one time
step on a block of neighbouring subdomains, the timers and the result of a run.
The MPI version (mpi.py) only adds where the edge rows of the block come from.

    grids, lrs, rngs = setup_domains(Nx=256, Nmu=64, r=5, n_domains=4)
    res = integrate_serial(lrs, grids, rngs, t_f=0.2, dt=1e-3, inflow=beam)

The rank of a subdomain is lr.r. grid.r is only the initial rank, the grids are
not changed during the run. grid.min_rank is the floor of drop_basis, by default
the initial rank r.
"""
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm import tqdm

from DLR_rt.src.d1x1.inflow import tanh
from DLR_rt.src.d1x1.lowrank import LR, add_basis, boundary_values, drop_basis, psi_step
from DLR_rt.src.grid import Grid_1x1d
from DLR_rt.src.initial_condition import setInitialCondition_1x1d_lr






class PhaseTimer:
    """
    Time (and peak memory) per phase of the time step, summed over all steps.

        with timer("PSI"): ...

    Memory is only measured if tracemalloc is running: the largest extra memory a
    phase needed on top of what was allocated when it started.
    """

    def __init__(self):
        self.times = {}
        self.mem_peak = {}

    @contextmanager
    def __call__(self, phase: str):
        self.mem_peak.setdefault(phase, 0)
        tracing = tracemalloc.is_tracing()
        if tracing:
            tracemalloc.reset_peak()
            mem0 = tracemalloc.get_traced_memory()[0]
        t0 = perf_counter()
        try:
            yield
        finally:
            if tracing:
                peak = tracemalloc.get_traced_memory()[1]
                self.mem_peak[phase] = max(self.mem_peak[phase], peak - mem0)
            self.times[phase] = self.times.get(phase, 0.0) + perf_counter() - t0


@dataclass
class RunResult:
    """
    Result of a run on one or more subdomains, ordered left to right.

    Serial: all subdomains. MPI: only the subdomains of this rank,
    mpi.gather_result collects all of them on rank 0.
    """
    lrs: list[LR]
    grids: list[Grid_1x1d]
    time: list[float]  # time after each step, starts with 0
    rank_hist: list[list[int]]  # [domain][step] low rank r, starts with r0
    timings: list[dict]  # [domain] -> {phase: seconds}
    mem_peak: list[dict]  # [domain] -> {phase: peak memory in bytes}
    snap_t: list[float] = field(default_factory=list)  # time of each snapshot
    snap_f: list[np.ndarray] = field(default_factory=list)  # full f at each snapshot
    runtime: float = 0.0  # wall time of the time loop in seconds
    owner: list[int] = field(default_factory=list)  # MPI: [domain] -> rank
    proc_timings: list[dict] = field(default_factory=list)  # MPI: [rank] -> exchange
    # MPI: [rank] -> time in block_step. With dynamic balancing the subdomains (and
    # their timers) move between ranks, then only this is the busy time of a rank
    proc_busy: list[float] = field(default_factory=list)
    balance: dict = field(default_factory=dict)  # MPI: balancer.summary(), if used
    # MPI: busy time per window. A window = busy_every time steps; by default the
    # update window of the balancer (busy_every = balancer.every), so window k is the
    # time between rebalance k and k + 1. busy_hist[rank][k] is the cumulative time in
    # block_step of that rank up to the end of window k (same as proc_busy, but
    # sampled), busy_t[k] the simulation time at the end of window k. The busy time
    # of window k alone is busy_hist[rank][k] - busy_hist[rank][k - 1].
    busy_t: list[float] = field(default_factory=list)
    busy_hist: list[list[float]] = field(default_factory=list)
    # MPI: [rank][step] summed low rank r and grid points of the subdomains this rank
    # held in that step, starts with the initial state (same length as time). Recorded
    # where it happens, so it stays right when a balancer moves subdomains (reassign)
    # or changes their size (shift, split); owner is only the final owner.
    load_hist: list[list[int]] = field(default_factory=list)
    points_hist: list[list[int]] = field(default_factory=list)

    @property
    def n_domains(self) -> int:
        return len(self.grids)

    def f(self) -> np.ndarray:
        """Full f on all subdomains of this result glued together in x."""
        return np.concatenate([lr.full() for lr in self.lrs], axis=0)

    def timings_per_proc(self) -> list[dict]:
        """
        Timings summed over the subdomains of each MPI rank, plus its exchange.

        Serial: one entry, the sum over all subdomains.
        """
        owner = self.owner or [0] * self.n_domains
        per_proc = [dict(tim) for tim in self.proc_timings] or [{}]
        for o, tim in zip(owner, self.timings):
            for phase, seconds in tim.items():
                per_proc[o][phase] = per_proc[o].get(phase, 0.0) + seconds
        return per_proc

    def save(self, path: Path):
        """Save f, rank history and snapshots, load again with np.load."""
        np.savez(
            path,
            f=self.f(),
            X=np.concatenate([g.X for g in self.grids]),
            MU=self.grids[0].MU,
            time=np.array(self.time),
            rank_hist=np.array(self.rank_hist),
            snap_t=np.array(self.snap_t),
            snap_f=np.array(self.snap_f),
            runtime=self.runtime,
        )



def local_grids(Nx: int, Nmu: int, r: int, n_domains: int,
                mine: slice = slice(None), coeffs: list[float] | None = None,
                sizes: list[int] | None = None,
                min_rank: int | None = None) -> list[Grid_1x1d]:
    """
    The subgrids [mine] of Grid_1x1d(Nx,Nmu, r).split_n(n_domains, ...),
    without building the full X (Nx floats on every MPI rank)

    The full X is k / (Nx + 1) k = 1..Nx (linspace without 0 ,1) so the 
    part of subdomain i is arange(lo + 1, hi + 1) * step
    """
    if sizes is None:
        assert Nx >= 2 * n_domains, "Nx must be at least 2 * n_domains"
        q, rem = divmod(Nx, n_domains)
        sizes = [q + 1] * rem + [q] * (n_domains - rem)
    else:
        assert len(sizes) == n_domains, "sizes must have length n_domains"
        assert sum(sizes) == Nx, "sizes must sum to Nx"
        assert min(sizes) >= 2, "Each subdomain must have at least 2 grid points"
    coeffs = [1.0] * n_domains if coeffs is None else coeffs
    assert len(coeffs) == n_domains, "coeffs must have length n_domains"

    lo = np.concatenate(([0], np.cumsum(sizes)))
    step = 1.0 / (Nx + 1)
    return [Grid_1x1d(int(sizes[i]), Nmu, r,
                      _X = np.arange(lo[i] + 1, lo[i + 1] + 1) * step,
                      _coeff = coeffs[i], _min_rank=min_rank)
            for i in range(n_domains)[mine]]  # only build the own subgrids





def setup_domains(Nx: int, Nmu: int, r: int, n_domains: int, seed: int = 0,
                  coeffs: list[float] | None = None, sizes: list[int] | None = None,
                  local_ic: bool = False, mine: slice | None = None,
                  min_rank: int | None = None):
    """
    Split the grid, initial condition and one random generator per subdomain.

    The initial condition does not depend on the number of ranks.

    coeffs: 1/epsilon per subdomain, None is the value of the full grid.
    sizes: grid points per subdomain left to right, sum Nx, None is an even split.
    local_ic: random U, V of subdomain i from its own generator (seed, i, 1)
              instead of the global np.random. Subdomain i then does not depend on
              the others, so an MPI rank can build only its own (mine).
              False: as before, the global np.random stream.
              The initial bases differ, but the initial condition has S = 0, so the
              first step replaces the basis: the results are bit-identical
              (tests/test_local_setup_1x1d.py checks this).
    mine: build only these subdomains, e.g. slice_of(bounds, rank). Needs local_ic.
    min_rank: floor of drop_basis on every subdomain, None is r.

    Returns grids, lrs, rngs, lists ordered left to right (only mine, if given).
    """
    if mine is not None:
        assert local_ic, ("mine needs local_ic=True: with the global np.random the "
                          "initial condition of a subdomain depends on all to its left")
    part = slice(None) if mine is None else mine
    ids = range(n_domains)[part]

    if local_ic:
        grids = local_grids(Nx, Nmu, r, n_domains, part, coeffs, sizes, min_rank)
        # (seed, i, 1), not (seed, i, 0): SeedSequence pads with zeros, so
        # (seed, i, 0) would give the same numbers as the add_basis rng (seed, i)
        ic_rngs = [np.random.default_rng([seed, i, 1]) for i in ids]
    else:
        np.random.seed(seed)  # the initial condition uses the global np.random
        grids = Grid_1x1d(Nx, Nmu, r, _min_rank=min_rank).split_n(
            n_domains, _coeffs=coeffs, _sizes=sizes)
        ic_rngs = [None] * n_domains

    lrs = []
    for g, rng in zip(grids, ic_rngs):
        lr = setInitialCondition_1x1d_lr(g, rng=rng)
        lrs.append(LR(lr.U, lr.S, lr.V))
    # Own generator per subdomain for add_basis, so the random numbers do not depend
    # on the order in which the subdomains are updated (serial vs. MPI)
    rngs = [np.random.default_rng([seed, i]) for i in ids]
    return grids, lrs, rngs


def block_step(lrs: list[LR], grids: list[Grid_1x1d], rngs: list,
               timers: list[PhaseTimer], t: float, dt: float,
               tol_sing_val: float, drop_tol: float, inflow=tanh,
               use_neighbours: bool = True,
               outer_left: np.ndarray | None = None,
               outer_right: np.ndarray | None = None,
               wait=None) -> None:
    """
    Advance a block of neighbouring subdomains by one time step (lrs is changed in
    place).

    What is the block?
        Serial run: all subdomains. MPI run: the subdomains of this rank.

    Where does each subdomain get its boundary values from?
        - From the subdomain next to it in the block.
        - At the ends of the block: from outer_left / outer_right, the rows sent by
          the neighbouring ranks.
        - At the physical boundary (outer_* is None): from inflow(t, mu).

    use_neighbours=False: test case, every subdomain only sees the physical inflow,
    as if it were alone.

    wait: for overlapping communication and computation in MPI runs. Then
    outer_left / outer_right are still being received when block_step starts, and
    wait() blocks until they have arrived. Order of work:
        1. update all subdomains that do not need the received rows
        2. wait()
        3. update the one or two subdomains at the rank border
    The result is exactly the same as without wait.
    """
    n = len(lrs)
    # Copy the edge rows of all subdomains before anything is updated. With wait the
    # update order is not left to right, so a neighbour may already have its new
    # values when a subdomain needs the old ones.
    firsts = [lr.first_row() for lr in lrs]
    lasts = [lr.last_row() for lr in lrs]

    def update(i):
        with timers[i]("F_b"):
            left, right = inflow(t, grids[i].MU)
            if use_neighbours:
                if i > 0:
                    left = lasts[i - 1]
                elif outer_left is not None:
                    left = outer_left
                if i < n - 1:
                    right = firsts[i + 1]
                elif outer_right is not None:
                    right = outer_right
            F_b = boundary_values(lrs[i], grids[i], left, right)
        with timers[i]("add_basis"):
            lr = add_basis(lrs[i], grids[i], F_b, tol_sing_val, rngs[i])
        with timers[i]("PSI"):
            lr = psi_step(lr, grids[i], F_b, dt)
        with timers[i]("drop_basis"):
            lrs[i] = drop_basis(lr, grids[i], drop_tol)

    # Subdomains that need a row from another rank: only these have to wait
    halo = set()
    if wait is not None and use_neighbours:
        if outer_left is not None:
            halo.add(0)
        if outer_right is not None:
            halo.add(n - 1)

    for i in range(n):
        if i not in halo:
            update(i)
    if wait is not None:
        wait()
    for i in sorted(halo):
        update(i)


def integrate_serial(lrs: list[LR], grids: list[Grid_1x1d], rngs: list,
                     t_f: float, dt: float, tol_sing_val: float = 1e-6,
                     drop_tol: float = 1e-6, inflow=tanh, use_neighbours: bool = True,
                     snap_every: int | None = None, progress: bool = True) -> RunResult:
    """
    Serial domain decomposition, subdomains ordered left to right.

    With one subdomain this is the simulation without decomposition.

    inflow: inflow(t, mu) -> (left, right) on the physical boundary, see inflow.py.
    use_neighbours: False is the negative control, see block_step.
    snap_every: store the full f every snap_every steps and at t_f.
    """
    n = len(lrs)
    lrs = list(lrs)
    timers = [PhaseTimer() for _ in range(n)]

    t = 0.0
    step = 0
    time = [t]
    rank_hist = [[lr.r] for lr in lrs]
    snap_t, snap_f = [], []

    def snapshot():
        snap_t.append(t)
        snap_f.append(np.concatenate([lr.full() for lr in lrs], axis=0))

    if snap_every:
        snapshot()

    t_start = perf_counter()
    with tqdm(total=t_f / dt, desc="Running Simulation", disable=not progress) as pbar:
        while t < t_f:
            pbar.update(1)
            if t + dt > t_f:
                dt = t_f - t

            block_step(lrs, grids, rngs, timers, t, dt, tol_sing_val, drop_tol,
                       inflow, use_neighbours)

            t += dt
            step += 1
            time.append(t)
            for i in range(n):
                rank_hist[i].append(lrs[i].r)
            if snap_every and (step % snap_every == 0 or t >= t_f):
                snapshot()

    return RunResult(
        lrs=lrs,
        grids=list(grids),
        time=time,
        rank_hist=rank_hist,
        timings=[tm.times for tm in timers],
        mem_peak=[tm.mem_peak for tm in timers],
        snap_t=snap_t,
        snap_f=snap_f,
        runtime=perf_counter() - t_start,
    )

if __name__ == "__main__":
    # Set up one global domain to test the splitting approach
    Nx, Nmu, r, n_domains = 256, 64, 5, 1
    lrs, grids, rngs = setup_domains(Nx=Nx, Nmu=Nmu, r=r, n_domains=n_domains)
    # plot the domain and the initial condition
    import matplotlib.pyplot as plt
    plt.figure()
    for i, g in enumerate(grids):
        plt.plot(g.X, lrs[i].full()[:, 0], label=f"Domain {i}")
    plt.title("Initial Condition")
    plt.xlabel("x")
    plt.ylabel("f(x, mu=0)")
    plt.legend()
    plt.show()
