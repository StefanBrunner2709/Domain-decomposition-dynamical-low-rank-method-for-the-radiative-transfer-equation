"""
HPC benchmarks of the 1x1d domain decomposition: one p per launch, one JSON per run.

p (the number of MPI processes) is the size of the launch (srun -n / mpirun -n), so
every p is its own job step: no idle cores while the small p run, and a run that
hits the walltime does not lose the p that already finished. merge collects the
JSONs of one experiment into one record list and makes the plots of scaling.py.

    srun -n 1  python -m DLR_rt.benchmarks.d1x1.hpc single  --Nx 16384
    srun -n 32 python -m DLR_rt.benchmarks.d1x1.hpc strong  --Nx 16384 --n_domains 96
    srun -n 32 python -m DLR_rt.benchmarks.d1x1.hpc weak    --Nx 1024 --n_domains 2
    srun -n 32 python -m DLR_rt.benchmarks.d1x1.hpc domains --Nx 16384 --n_domains 128
    srun -n 32 python -m DLR_rt.benchmarks.d1x1.hpc balance --Nx 16384 --n_domains 96 \
                                                    --strategy reassign --every 50
    python -m DLR_rt.benchmarks.d1x1.hpc merge strong --Nx 16384 --n_domains 96
                                     (the same --inflow/--Nx/--n_domains/--suffix)

single:  1 subdomain on 1 process, the best serial algorithm (honest speedup).
strong:  fixed Nx and n_domains, p from the launch. Same decomposition for every p,
         so the result is bit-identical: merge checks this with a fingerprint.
weak:    Nx and n_domains per process (both multiplied by p).
domains: fixed p, one launch per n_domains (granularity).
balance: fixed Nx and n_domains, --strategy static | reassign | split | shift.
         The static runs sample the busy time on the same windows (--every).

Files: data/benchmarks/hpc_<experiment>_<inflow>_Nx<Nx>_n<n_domains>[_overlap]
[_<strategy>]<suffix>_p<p>.json, merged without _p<p> (balance: one file for all
strategies and p). merge takes only the runs with the same --overlap and --suffix.
All runs use local_ic: every rank builds only its own subdomains.
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.benchmarks.d1x1 import scaling as S  # noqa: E402
from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402

EXPERIMENTS = ("single", "strong", "weak", "domains", "balance")
STRATEGIES = ("static", "reassign", "split", "shift")


### Names

def run_name(experiment: str, args, p: int) -> str:
    """File name of one run, e.g. 'hpc_strong_beam_Nx16384_n96_p032'."""
    return f"{merged_name(experiment, args)}_p{p:03d}"


def merged_name(experiment: str, args, strategy: str | None = None) -> str:
    """
    File name of the merged experiment, e.g. 'hpc_strong_beam_Nx16384_n96'.

    Fixed order: hpc_<experiment>_<inflow>_Nx<Nx>_n<n>[_overlap][_<strategy>]<suffix>,
    so the run files of one balance case differ only in the strategy and p.
    strategy overrides args.strategy, "*" gives the glob over all strategies.
    """
    n_domains = 1 if experiment == "single" else args.n_domains
    name = f"hpc_{experiment}_{args.inflow}_Nx{args.Nx}_n{n_domains}"
    if getattr(args, "overlap", False):
        name += "_overlap"
    strategy = strategy or getattr(args, "strategy", None)
    if experiment == "balance" and strategy is not None:
        name += f"_{strategy}"
    return name + args.suffix


### Helpers

def fingerprint(res) -> str:
    """Hash of all U, S, V and the rank history: equal = bit-identical result."""
    h = hashlib.sha256()
    for lr in res.lrs:
        for a in (lr.U, lr.S, lr.V):
            h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr(res.rank_hist).encode())
    return h.hexdigest()


def start_info(world) -> dict | None:
    """System info on rank 0 (start_mpi), with a fallback outside Linux."""
    if hasattr(os, "sched_getaffinity"):
        return C.start_mpi(world)
    # macOS has no sched_getaffinity, enough for a local test run
    return dict(host=socket.gethostname(), note="no system info outside Linux") \
        if world.Get_rank() == 0 else None


def balance_kw(args) -> dict | None:
    """The balance dict of C.run_mpi for --strategy, None for static."""
    if args.strategy == "static":
        return None
    kw = dict(strategy=args.strategy, every=args.every)
    if args.strategy in ("split", "shift"):
        kw["drop_tol"] = args.tol  # the same truncation as the time step
    if args.strategy == "split":
        kw["max_domains"] = 2 * args.n_domains
    return kw


### One run, collective on all ranks of the launch

def run_one(experiment: str, args, world):
    p = world.Get_size()
    kw = dict(Nmu=args.Nmu, r=args.r, t_f=args.t_f, cfl=args.cfl, tol=args.tol,
              seed=args.seed, inflow=args.inflow, repeat=args.repeat, local_ic=True,
              overlap=args.overlap)
    Nx, n_domains, extra = args.Nx, args.n_domains, {}

    if experiment == "single":
        assert p == 1, "single: start with 1 process (srun -n 1)"
        n_domains = 1
    elif experiment == "weak":
        Nx, n_domains = args.Nx * p, args.n_domains * p
    elif experiment == "balance":
        assert args.strategy is not None, "balance needs --strategy"
        # the same windows for all strategies, also for static
        extra = dict(balance=balance_kw(args), busy_every=args.every)
    assert n_domains >= p, f"n_domains = {n_domains} < p = {p}"
    if experiment in ("strong", "domains") and n_domains % p and world.Get_rank() == 0:
        print(f"WARNING: {n_domains} subdomains on {p} processes: uneven blocks")
    assert Nx // n_domains >= max(2, args.r), "too few grid points per subdomain"

    info = start_info(world)
    res = C.run_mpi(p, Nx, n_domains, **kw, **extra)
    if world.Get_rank() != 0:
        return
    rec = C.summary(res, p, Nx, n_domains)
    rec.update(fingerprint=fingerprint(res), strategy=args.strategy,
               overlap=args.overlap,
               ranks_end=[h[-1] for h in res.rank_hist])
    C.print_table([rec])
    path = C.save_json(run_name(experiment, args, p), info, args=vars(args),
                       experiment=experiment, records=[rec])
    print(f"Saved {path}")


### Merge, no MPI needed

def load_runs(pattern: str, args) -> list[dict]:
    """
    All single-run files matching data/benchmarks/<pattern>.json that were run with
    the same --overlap and --suffix as args.

    The glob alone is not enough: '*' also matches '_overlap' or a suffix, e.g.
    '..._n96_*_p*' matches '..._n96_overlap_reassign_p016' as well. Files from before
    --overlap existed count as overlap = False.
    """
    paths = sorted(C.DATA_DIR.glob(f"{pattern}.json"))
    runs = [run for run in (C.load_json(path.stem) for path in paths)
            if run["args"].get("overlap", False) == args.overlap
            and run["args"].get("suffix", "") == args.suffix]
    assert runs, (f"No files {C.DATA_DIR / pattern}.json with overlap = "
                  f"{args.overlap}, suffix = '{args.suffix}'")
    return runs


def merge(experiment: str, args):
    if experiment == "balance":
        merge_balance(args)
        return
    if experiment == "domains":
        # one launch per n_domains at the same p: the n_domains part varies
        base = merged_name("domains", args).replace(f"_n{args.n_domains}", "_n*")
        runs = load_runs(f"{base}_p*", args)
        records = sorted((r["records"][0] for r in runs), key=lambda rec: rec["n_domains"])
    else:
        runs = load_runs(f"{merged_name(experiment, args)}_p*", args)
        records = sorted((r["records"][0] for r in runs), key=lambda rec: rec["p"])

    if experiment == "strong":
        # bit-identical to the smallest p (should be p = 1)
        ref = records[0]["fingerprint"]
        for rec in records:
            rec["identical"] = rec["fingerprint"] == ref
        single = C.DATA_DIR / f"{run_name('single', args, 1)}.json"
        if single.exists():
            t_single = C.load_json(single.stem)["records"][0]["time_per_step"]
            for rec in records:
                rec.update(t_single=t_single,
                           speedup_vs_single=t_single / rec["time_per_step"])
        else:
            print(f"No serial reference {single.name}, speedup only vs. the first p")
        if records[0]["p"] != 1:
            print(f"WARNING: smallest p is {records[0]['p']}, not 1")

    C.print_table(records)
    name = merged_name(experiment, args)
    if experiment == "domains":
        name = name.replace(f"_n{args.n_domains}", "") + f"_p{records[0]['p']:03d}"
    path = C.save_json(name, runs[0]["system"], experiment=experiment,
                       hosts=sorted({r["system"].get("host") for r in runs}),
                       args=[r["args"] for r in runs], records=records)
    print(f"Saved {path}")
    fig = S.summary_figure(experiment, records)
    print(f"Saved {P.save_fig(fig, name)}")


def merge_balance(args):
    """All strategies and p of one balance case: time per step and imbalance vs. p."""
    base = merged_name("balance", args)  # without strategy, args.strategy is None
    runs = load_runs(f"{merged_name('balance', args, strategy='*')}_p*", args)
    records = sorted((r["records"][0] for r in runs),
                     key=lambda rec: (STRATEGIES.index(rec["strategy"]), rec["p"]))
    print(f"\n{'strategy':>9} {'p':>3} {'ms/step':>9} {'runtime s':>10} "
          f"{'imbalance':>10} {'eff. imb.':>10} {'domains end':>12}")
    for rec in records:
        print(f"{rec['strategy']:>9} {rec['p']:>3} {rec['time_per_step'] * 1e3:>9.2f} "
              f"{rec['runtime']:>10.1f} {rec['imbalance']:>10.2f} "
              f"{rec['imbalance_eff']:>10.2f} {rec['n_domains_final']:>12}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for i, strategy in enumerate(STRATEGIES):
        recs = [rec for rec in records if rec["strategy"] == strategy]
        if not recs:
            continue
        p = [rec["p"] for rec in recs]
        axes[0].plot(p, [rec["runtime"] for rec in recs], f"C{i}o-", label=strategy)
        axes[1].plot(p, [rec["imbalance_eff"] for rec in recs], f"C{i}o-",
                     label=strategy)
        # Measured busy time per window at the largest p (rank_balance, from the
        # recorded load_hist, only counts r and not the real cost)
        last = recs[-1]
        axes[2].step(last["busy_t"], last["imbalance_windows"], f"C{i}", lw=2,
                     where="post", label=f"{strategy} (p = {last['p']})")
    ps = sorted({rec["p"] for rec in records})
    axes[0].set(xlabel="MPI processes $p$", ylabel="time to solution (s)",
                xscale="log", yscale="log", title="Runtime")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    axes[1].set(xlabel="MPI processes $p$", ylabel="effective imbalance (windows)",
                xscale="log", title="Load imbalance (measured busy time)")
    for ax in axes[:2]:
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.minorticks_off()
    axes[2].axhline(1.0, color="k", ls="--", lw=1)
    axes[2].set(xlabel="$t$", ylabel="max / mean busy time per window",
                title="Imbalance over time, largest $p$")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(f"{args.inflow}, Nx = {args.Nx}, {args.n_domains} domains")
    path = C.save_json(base, runs[0]["system"], experiment="balance",
                       hosts=sorted({r["system"].get("host") for r in runs}),
                       args=[r["args"] for r in runs], records=records)
    print(f"Saved {path}")
    print(f"Saved {P.save_fig(fig, base)}")


### Command line

def parser() -> argparse.ArgumentParser:
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("experiment", choices=[*EXPERIMENTS, "merge"])
    ps.add_argument("merge_experiment", nargs="?", choices=EXPERIMENTS,
                    help="for 'merge': which one")
    ps.add_argument("--Nx", type=int, default=16384, help="(per process for weak)")
    ps.add_argument("--n_domains", type=int, default=96,
                    help="total (weak: per process)")
    ps.add_argument("--Nmu", type=int, default=64)
    ps.add_argument("--r", type=int, default=5, help="initial rank")
    ps.add_argument("--t_f", type=float, default=1.0)
    ps.add_argument("--cfl", type=float, default=0.25)
    ps.add_argument("--tol", type=float, default=1e-7)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--inflow", choices=list(INFLOWS), default="beam")
    ps.add_argument("--repeat", type=int, default=1, help="take the fastest run")
    ps.add_argument("--strategy", choices=STRATEGIES, help="balance only")
    ps.add_argument("--every", type=int, default=50,
                    help="balance: rebalance / busy-time window in steps")
    ps.add_argument("--suffix", default="", help="appended to all file names")
    ps.add_argument("--overlap", action="store_true",
                    help="non-blocking edge exchange, overlapped with computation")
    return ps


if __name__ == "__main__":
    args = parser().parse_args()
    if args.experiment == "merge":
        assert args.merge_experiment, "merge needs the experiment, e.g. merge strong"
        args.strategy = None  # merge_balance collects all strategies
        merge(args.merge_experiment, args)
    else:
        from mpi4py import MPI

        run_one(args.experiment, args, MPI.COMM_WORLD)