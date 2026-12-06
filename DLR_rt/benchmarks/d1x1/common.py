"""
Shared parts of the 1x1d benchmarks: runs, timing, records, system info, saving.

Import this module first in every benchmark, before numpy: it sets BLAS/LAPACK
to one thread (per MPI rank), which only works before numpy is loaded.

    from DLR_rt.benchmarks.d1x1 import common as C   # first import
    res = C.run_mpi(4, Nx=512, n_domains=8, Nmu=64, r=5, t_f=1.0, cfl=0.25,
                    tol=1e-7, inflow="beam", repeat=3)   # collective, rank 0 gets it
    rec = C.summary(res, 4, 512, 8)
    C.save_json("strong_beam_Nx512", info, records=[rec])

Clean timings: run alone on the machine, with
    mpirun -n 16 --bind-to core --map-by core python -m ... --repeat 3
"""
import os
import sys

# Always overwrite, the shell may set e.g. OMP_NUM_THREADS=22 globally
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
if "numpy" in sys.modules:
    print("WARNING: numpy was imported before benchmarks.d1x1.common, "
          "BLAS may use more than one thread")

import json  # noqa: E402
import platform  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.domains import RunResult, integrate_serial, setup_domains  # noqa: E402
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402
from DLR_rt.src.d1x1.balancing.partition import even_bounds, slice_of  # noqa: E402

from DLR_rt.paths import REPO, data_dir
ROOT = REPO
DATA_DIR = data_dir("benchmarks")


### Paths and saving

def tag(inflow: str, Nx: int, suffix: str = "", weights: str | None = None,
        n_domains: int | None = None) -> str:
    """
    Name part of all result files, e.g. 'beam_Nx512'.

    Balancing benchmarks add weights and the number of subdomains, e.g.
    'beam_Nx1024_measured_n32'. suffix keeps runs with other settings apart.
    """
    name = f"{inflow}_Nx{Nx}"
    if weights is not None:
        name += f"_{weights}" + (f"_n{n_domains}" if n_domains else "")
    return name + suffix


def save_json(name: str, system: dict, **content) -> Path:
    """data/benchmarks/<name>.json with the system info and content."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    path.write_text(json.dumps(dict(system=system, **content), indent=1))
    return path


def load_json(name: str) -> dict:
    """Content of data/benchmarks/<name>.json."""
    return json.loads((DATA_DIR / f"{name}.json").read_text())


### System info, for the methods section of the thesis

def _run(cmd: list[str]) -> str:
    """Output of a shell command, empty string if it fails."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _read(path: str) -> str:
    """Content of a file, empty string if it fails."""
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def system_info() -> dict:
    """Hardware, software, thread settings and code version of this run."""
    import scipy

    cpu = {}
    for line in _run(["lscpu"]).splitlines():
        key, _, val = line.partition(":")
        cpu[key.strip()] = val.strip()
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    meminfo = _read("/proc/meminfo").split()  # "MemTotal: <kB> kB ..."
    mem_kb = int(meminfo[1]) if len(meminfo) > 1 else 0
    info = dict(
        date=datetime.now().isoformat(timespec="seconds"),
        host=socket.gethostname(),
        command=" ".join(sys.argv),
        git_commit=_run(["git", "rev-parse", "--short", "HEAD"]),
        git_dirty=bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
        cpu=cpu.get("Model name"),
        sockets=cpu.get("Socket(s)"),
        cores_per_socket=cpu.get("Core(s) per socket"),
        threads_per_core=cpu.get("Thread(s) per core"),
        numa_nodes=cpu.get("NUMA node(s)"),
        cpu_mhz_min_max=f"{cpu.get('CPU min MHz')} - {cpu.get('CPU max MHz')}",
        l3_cache=cpu.get("L3 cache"),
        governor=_read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        usable_cpus=len(os.sched_getaffinity(0)),
        load_avg_1min=os.getloadavg()[0],  # other users on the machine?
        ram_gb=round(mem_kb / 1024**2, 1),
        os=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        blas=f"{blas['name']} {blas['version']}",
        blas_config=blas.get("openblas configuration", ""),
        threads={k: os.environ.get(k) for k in
                 ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    )
    # Only if the benchmark already uses MPI, importing it here would start MPI
    if "mpi4py.MPI" in sys.modules:
        import mpi4py
        from mpi4py import MPI
        info.update(mpi4py=mpi4py.__version__,
                    mpi_library=MPI.Get_library_version().splitlines()[0],
                    mpi_size=MPI.COMM_WORLD.Get_size())
    return info


def print_system_info(info: dict):
    """Print info as a table, with warnings for conditions that spoil benchmarks."""
    width = max(map(len, info))
    print("=" * 60)
    for key, val in info.items():
        print(f"{key:<{width}} : {val}")
    print("=" * 60)
    if info["git_dirty"]:
        print("WARNING: uncommitted changes, commit before final benchmark runs")
    if info["load_avg_1min"] > 1.0:
        print(f"WARNING: machine is busy (load {info['load_avg_1min']:.1f})")


def start_mpi(comm) -> dict | None:
    """
    System info at the start of an MPI benchmark, printed on rank 0, plus the CPUs
    every rank may run on: shows if the ranks were bound to cores. None on the others.
    """
    rank_cpus = comm.gather(sorted(os.sched_getaffinity(0)), root=0)
    if comm.Get_rank() != 0:
        return None
    info = system_info()
    info["rank_cpus"] = rank_cpus
    print_system_info(info)
    return info


### Runs

def dt_of(Nx: int, cfl: float) -> float:
    """dt = cfl dx with dx = 1 / (Nx + 1), the same for every decomposition."""
    return cfl / (Nx + 1)


def dt_eps(Nx: int, cfl: float, eps: float, kappa: float = 1.0) -> float:
    """
    Stable dt for coeff = 1/eps (speed 1/eps, scattering rate 1/eps^2).

    Transport CFL: dt <= cfl dx eps. Scattering in the explicit RK4: dt / eps^2 <= kappa,
    with kappa below the RK4 limit 2.78 on the negative real axis.
    For eps = 1 this is dt_of(Nx, cfl).
    """
    dx = 1.0 / (Nx + 1)
    return min(cfl * dx * eps, kappa * eps**2)


def drop_threshold(Nx: int, Nmu: int, dx: float, dmu: float, tol: float) -> float:
    """The absolute threshold of lowrank.drop_basis on the dropped tail of sigma."""
    return tol * np.sqrt(Nx * Nmu * dx * dmu)


def eff_rank(sigma: np.ndarray, threshold: float) -> int:
    """
    Smallest r with sqrt(sum_{i >= r} sigma_i^2) < threshold, the criterion of
    drop_basis without its min_rank floor.
    """
    sigma = np.asarray(sigma, float)
    tail = np.sqrt(np.cumsum(sigma[::-1]**2)[::-1])  # tail[r] = ||sigma[r:]||
    tail = np.append(tail, 0.0)
    return int(np.argmax(tail < threshold))


def window_imbalance(res: RunResult) -> tuple[list[float], float]:
    """
    Load imbalance per measurement window, and the effective imbalance of the run.

    A window is busy_every time steps of integrate_mpi, by default the update window
    of the balancer (the steps between two rebalances), see RunResult.busy_hist.

    per window k:  max over the processes of the busy time in window k
                   / mean over the processes of the busy time in window k
    effective:     sum_k max_p busy[p, k] / sum_k mean_p busy[p, k]

    The usual imbalance (max / mean of the total busy time, summary["imbalance"])
    can hide load that moves around: rank 0 overloaded in the first half, rank 1 in
    the second half gives equal totals, imbalance 1. But the ranks synchronise every
    step (edge exchange), so in each window everybody waits for that window's
    slowest rank. The effective imbalance counts this: it is the runtime lost to
    waiting, as a factor (1 = never waiting, up to the resolution of the windows).

    Returns ([imbalance of every window], effective imbalance); ([], nan) if the run
    has no busy_hist (busy_every not set and no balancer).
    """
    if not res.busy_hist or not res.busy_hist[0]:
        return [], float("nan")
    # cumulative busy time [rank][window] -> busy time in each window
    B = np.diff(np.array(res.busy_hist), axis=1, prepend=0.0)
    mx, mean = B.max(axis=0), B.mean(axis=0)
    return (mx / mean).tolist(), float(mx.sum() / mean.sum())


def conservative_mu(grids, lrs):
    """
    Use mu weights 2 / Nmu (sum 2) instead of grid.dmu = 2 / (Nmu - 1) (sum
    2 Nmu / (Nmu - 1)), in place. With the default weights the discrete scattering
    1/eps^2 (1/2 int f dmu - f) has the eigenvalue 1/(eps^2 (Nmu - 1)) > 0 for the
    isotropic mode: f grows like exp(t / (eps^2 (Nmu - 1))), which dominates for
    small eps. U S V^T and V^T V dmu = I stay the same.
    """
    for g, lr in zip(grids, lrs):
        new = 2.0 / g.Nmu
        lr.V *= np.sqrt(g.dmu / new)
        lr.S *= np.sqrt(new / g.dmu)
        g.dmu = new


def singular_values(f: np.ndarray, dx: float, dmu: float) -> np.ndarray:
    """Singular values of f in the weighted L2 norm (= those of S for f = U S V^T)."""
    return np.linalg.svd(f * np.sqrt(dx * dmu), compute_uv=False)


def cpu_mhz() -> float:
    """Current clock of the first core this process may run on."""
    if not hasattr(os, "sched_getaffinity"):  # macOS: no affinity, no sysfs
        return float("nan")
    cpu = min(os.sched_getaffinity(0))
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    try:
        return int(path.read_text()) / 1e3
    except OSError:
        return float("nan")  # not available on all systems, e.g. virtual machines


def wait_idle(comm):
    """Barrier that sleeps, so idle ranks do not use CPU time while others run."""
    req = comm.Ibarrier()
    while not req.Test():
        time.sleep(0.01)


def run_serial(Nx: int, n_domains: int, *, Nmu: int, r: int, t_f: float, cfl: float,
               tol: float, seed: int = 0, inflow: str = "tanh",
               sizes: list[int] | None = None,
               coeffs: list[float] | None = None,
               dt: float | None = None, conservative: bool = False,
               local_ic: bool = False, repeat: int = 1, warmup: bool = True,
               **kw) -> RunResult:
    """
    Serial domain decomposition (integrate_serial): warm-up, then repeat timed runs.

    Returns the fastest run, all runtimes in .extra["runtimes"].
    coeffs: 1/eps per subdomain, None is the default 1. dt: None is dt_of(Nx, cfl).
    conservative: mu weights with sum 2, see conservative_mu (needed for small eps).
    local_ic: initial condition from one generator per subdomain, see setup_domains
    (same result as False for the current initial condition with S = 0).
    kw go to integrate_serial, e.g. use_neighbours or snap_every.
    """
    step = dt_of(Nx, cfl) if dt is None else dt

    def once():
        grids, lrs, rngs = setup_domains(Nx, Nmu, r, n_domains, seed, sizes=sizes,
                                         coeffs=coeffs, local_ic=local_ic)
        if conservative:
            conservative_mu(grids, lrs)
        return integrate_serial(lrs, grids, rngs, t_f, step, tol, tol,
                                inflow=INFLOWS[inflow], progress=False, **kw)

    if warmup:
        once()
    runs = [once() for _ in range(repeat)]
    best = min(runs, key=lambda res: res.runtime)
    best.extra = dict(runtimes=[res.runtime for res in runs], mhz=[cpu_mhz()])
    return best


def run_mpi(p: int, Nx: int, n_domains: int, *, Nmu: int, r: int, t_f: float,
            cfl: float, tol: float, seed: int = 0, inflow: str = "tanh",
            sizes: list[int] | None = None, bounds: list[int] | None = None,
            balance: dict | None = None, eps: float = 1.0, conservative: bool = False,
            repeat: int = 1, warmup: bool = True, comm=None, local_ic: bool = False,
            **kw) -> RunResult | None:
    """
    Run on the first p ranks of comm (default COMM_WORLD): a short warm-up, then
    repeat timed runs. Collective, every rank of comm has to call it.

    bounds: rank k gets the subdomains bounds[k]:bounds[k+1], default even split.
    balance: dict(strategy="reassign" | "split" | "shift", every=..., ...), the other
    keys are the parameters of that balancer (eps, drop_tol, min_size, ...), see
    DLR_rt.src.d1x1.balancing. Starts from bounds, a new balancer for every run.
    eps: mean free path, coeff = 1/eps on all subdomains, dt = dt_eps (dt_of for 1).
    conservative: mu weights with sum 2, see conservative_mu.
    local_ic: every rank builds only its own subdomains, with the initial condition
    from one generator per subdomain (see setup_domains). Needed for large Nx. The
    initial basis differs from local_ic=False, but with S = 0 in the initial
    condition the first step replaces it: the results are bit-identical.
    kw go to integrate_mpi, e.g. use_neighbours or snap_every.

    Returns the fastest gathered RunResult on rank 0 of comm, with all runtimes and
    the clock of every rank in .extra, None on all other ranks.
    """
    from mpi4py import MPI

    from DLR_rt.src.d1x1.balancing import make_balancer
    from DLR_rt.src.d1x1.mpi import gather_result, integrate_mpi

    comm = MPI.COMM_WORLD if comm is None else comm
    start = bounds if bounds is not None else even_bounds(n_domains, p)
    assert len(start) == p + 1 and start[-1] == n_domains, "Invalid bounds"
    dt = dt_of(Nx, cfl) if eps == 1.0 else dt_eps(Nx, cfl, eps)
    coeffs = None if eps == 1.0 else [1.0 / eps] * n_domains
    balance = dict(balance or {})
    rank = comm.Get_rank()
    sub = comm.Split(0 if rank < p else MPI.UNDEFINED, rank)
    best = None
    if sub != MPI.COMM_NULL:
        mine = slice_of(start, sub.Get_rank())

        def once(t_end):
            if local_ic:  # only the own subdomains, O(Nx / p) per rank
                grids, lrs, rngs = setup_domains(Nx, Nmu, r, n_domains, seed,
                                                 sizes=sizes, coeffs=coeffs,
                                                 local_ic=True, mine=mine)
            else:  # all subdomains on every rank, then keep the own block
                grids, lrs, rngs = setup_domains(Nx, Nmu, r, n_domains, seed,
                                                 sizes=sizes, coeffs=coeffs)
                grids, lrs, rngs = grids[mine], lrs[mine], rngs[mine]
            if conservative:
                conservative_mu(grids, lrs)  # per subdomain, works on the own block
            bal = make_balancer(comm=sub, bounds=start, **balance) if balance else None
            sub.Barrier()
            return integrate_mpi(lrs, grids, rngs, t_end, dt, sub,
                                 tol, tol, inflow=INFLOWS[inflow], progress=False,
                                 balancer=bal, **kw)

        if warmup:  # a few steps: BLAS setup, MPI connections
            once(min(t_f, 20 * dt))
        runtimes = []
        for _ in range(repeat):
            local = once(t_f)
            mhz = sub.gather(cpu_mhz(), root=0)  # clock right after the run, per rank
            res = gather_result(sub, local)
            if res is not None:
                runtimes.append(res.runtime)
                if best is None or res.runtime < best.runtime:
                    best, best_mhz = res, mhz
        if best is not None:
            best.extra = dict(runtimes=runtimes, mhz=best_mhz)
        sub.Free()
    wait_idle(comm)
    return best


def identical(a: RunResult, b: RunResult) -> bool:
    """Same f and same rank history, bit by bit."""
    return bool(np.array_equal(a.f(), b.f()) and a.rank_hist == b.rank_hist)


def rel_diff(a: RunResult, b: RunResult) -> float:
    """||f_a - f_b|| / ||f_b|| at t_f, same grid (for runs that are not identical)."""
    fa, fb = a.f(), b.f()
    return float(np.linalg.norm(fa - fb) / np.linalg.norm(fb))


### Records

def rank_load(res: RunResult, p: int) -> np.ndarray:
    """
    Summed low rank r of each process, shape [process][time step].

    MPI runs record it in every step (res.load_hist), right also when a balancer
    moves subdomains or changes their size. Fallback for serial runs and older
    results: the subdomain histories summed by the final owner, which is only right
    if no subdomain changed owner or size during the run.
    """
    load_hist = getattr(res, "load_hist", None)
    if load_hist:
        assert len(load_hist) == p, f"load_hist has {len(load_hist)} processes, not {p}"
        return np.array(load_hist)
    hist, owner = np.array(res.rank_hist), np.array(res.owner or [0] * res.n_domains)
    return np.array([hist[owner == i].sum(axis=0) for i in range(p)])


def rank_points(res: RunResult, p: int) -> np.ndarray:
    """
    Grid points of each process, shape [process][time step].

    Changes over time with shift and split. Fallback without res.points_hist: the
    final sizes summed by the final owner, constant in time.
    """
    points_hist = getattr(res, "points_hist", None)
    if points_hist:
        assert len(points_hist) == p, f"points_hist has {len(points_hist)} processes"
        return np.array(points_hist)
    owner = np.array(res.owner or [0] * res.n_domains)
    sizes = np.array([g.Nx for g in res.grids])
    per_rank = [sizes[owner == i].sum() for i in range(p)]
    return np.repeat(np.array(per_rank)[:, None], len(res.time), axis=1)


def rank_imbalance(res: RunResult, p: int) -> np.ndarray:
    """
    Max / mean over the processes of the summed low rank r, for every time step.

    The cost grows faster than r, so this is not the measured imbalance.
    """
    load = rank_load(res, p)
    return load.max(axis=0) / load.mean(axis=0)


def rank_balance(res: RunResult, p: int) -> np.ndarray:
    """Min / max over the processes of the summed low rank r, 1 = balanced."""
    load = rank_load(res, p)
    return load.min(axis=0) / load.max(axis=0)


def lowrank_mib_per_rank(res: RunResult, p: int) -> list[float]:
    """
    Storage of U, S, V at the largest rank of each subdomain, summed per process.

    Computed instead of measured: the process peak (ru_maxrss) covers the whole
    lifetime and every rank also builds all initial conditions in setup_domains.
    """
    mem = np.zeros(p)
    for o, g, hist in zip(res.owner or [0] * res.n_domains, res.grids, res.rank_hist):
        r = max(hist)
        mem[o] += (g.Nx * r + r * r + g.Nmu * r) * 8 / 2**20
    return mem.tolist()


def summary(res: RunResult, p: int, Nx: int, n_domains: int) -> dict:
    """The numbers of one run for the JSON record and the plots."""
    per_rank = res.timings_per_rank()
    # Time in block_step per process. The subdomain timers would be wrong with
    # dynamic balancing (they move with the subdomain), fallback for serial results
    busy = res.rank_busy or [sum(s for k, s in tim.items()
                                 if k not in ("exchange", "rebalance"))
                             for tim in per_rank]
    steps = len(res.time) - 1
    every = max(1, steps // 200)  # enough points for a plot over time
    extra = getattr(res, "extra", {})
    rt = np.array(extra.get("runtimes") or [res.runtime])
    owner = res.owner or [0] * res.n_domains

    return dict(
        p=p, Nx=Nx, n_domains=n_domains, n_domains_final=res.n_domains, steps=steps,
        runtime=res.runtime, time_per_step=res.runtime / steps,
        busy=busy, exchange=[tim.get("exchange", 0.0) for tim in per_rank],
        rebalance=[tim.get("rebalance", 0.0) for tim in res.rank_timings],
        balancer=res.balance or None,
        imbalance=max(busy) / np.mean(busy),  # 1 = all processes equally busy
        # per window of busy_every steps (= update windows of the balancer), and the
        # effective imbalance over all windows, see window_imbalance
        imbalance_eff=window_imbalance(res)[1],
        imbalance_windows=window_imbalance(res)[0],
        busy_t=res.busy_t,
        balance=min(busy) / max(busy),  # E from the paper, 1 = perfectly balanced
        final_ranks=[h[-1] for h in res.rank_hist],
        final_sizes=[g.Nx for g in res.grids],
        domains_per_rank=[owner.count(i) for i in range(p)],
        t_hist=res.time[::every],
        rank_imbalance=rank_imbalance(res, p)[::every].tolist(),
        rank_balance=rank_balance(res, p)[::every].tolist(),
        # [process][sampled step], at the times t_hist
        rank_load=rank_load(res, p)[:, ::every].tolist(),
        rank_points=rank_points(res, p)[:, ::every].tolist(),
        runtimes=rt.tolist(),
        time_per_step_median=float(np.median(rt)) / steps,
        spread=float(rt.max() / rt.min() - 1.0),  # noise check, should be < ~5 %
        mhz=extra.get("mhz"),
        lowrank_mib=lowrank_mib_per_rank(res, p),
    )


def print_table(records: list[dict]):
    """One line per record: time per step, speedup vs. the first, imbalance."""
    print(f"\n{'p':>3} {'Nx':>6} {'domains':>8} {'ms/step':>9} {'spread':>7} "
          f"{'speedup':>8} {'imbalance':>10} {'E':>6} {'identical':>10}  "
          f"domains per rank, final ranks")
    t1 = records[0]["time_per_step"]
    for rec in records:
        print(f"{rec['p']:>3} {rec['Nx']:>6} {rec['n_domains']:>8} "
              f"{rec['time_per_step'] * 1e3:>9.2f} {rec['spread'] * 100:>6.1f}% "
              f"{t1 / rec['time_per_step']:>8.2f} "
              f"{rec['imbalance']:>10.2f} {rec['balance']:>6.2f} "
              f"{str(rec.get('identical', '-')):>10}  "
              f"{rec['domains_per_rank']}, {rec['final_ranks']}  "
              f"{rec.get('layout') or rec.get('split', '')}")


def plot_details(res: RunResult, name: str):
    """Solution at t_f, rank history, rank snapshots and timings per process."""
    print(f"Saved {P.save_fig(details_figure(res, name), name)}")


def details_figure(res: RunResult, name: str):
    """The figure of plot_details, not saved."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    P.plot_solution(axes[0, 0], res)
    P.plot_rank_history(axes[0, 1], res)
    P.plot_rank_snapshots(axes[1, 0], res, times=np.linspace(0, res.time[-1], 11))
    P.plot_timings_per_rank(axes[1, 1], res)
    fig.suptitle(f"{name}: {res.n_domains} domains on {len(res.rank_timings)} "
                 f"processes, Nx = {sum(g.Nx for g in res.grids)}")
    return fig
