"""
MPI benchmarks of the 1x1d domain decomposition: one p per launch, one JSON per run.

p (the number of MPI processes) is the size of the launch (mpirun -n / srun -n), so
every p is its own run: no idle cores while the small p run, and a run that hits the
walltime does not lose the p that already finished. merge collects the runs of one
experiment into one JSON and makes its plot.

    H="python -m DLR_rt.benchmarks.d1x1.hpc"
    mpirun -n 1 $H single     --Nx 2048
    mpirun -n 8 $H strong     --Nx 2048 --n_domains 16
    mpirun -n 8 $H weak       --Nx 512 --n_domains 2
    mpirun -n 8 $H domains    --Nx 2048 --n_domains 32
    mpirun -n 8 $H asymmetric --Nx 2048 --n_domains 8 --layout boundary
    mpirun -n 8 $H balance    --Nx 2048 --n_domains 32 --strategy reassign
    $H merge strong --Nx 2048 --n_domains 16
                                     (the same --inflow/--Nx/--n_domains/--suffix)

single:     1 subdomain on 1 process, the best serial algorithm (honest speedup).
strong:     fixed Nx and n_domains, p from the launch. Same decomposition for every p,
            so the result is bit-identical: merge checks this with a fingerprint.
weak:       Nx and n_domains per process (both multiplied by p).
domains:    fixed p, one launch per n_domains (granularity).
asymmetric: fixed Nx and p, --layout even | boundary | middle: smaller subdomains
            (more processes) at the physical boundaries or in the middle.
balance:    fixed Nx and n_domains, --strategy static | reassign | split | shift.
            The static runs sample the busy time on the same windows (--every).
            shift starts from one subdomain per process, the others from
            n_domains. merge: gain over static, imbalance over time and the shift
            boundaries; reassign runs also save their reassignment figure.
merge overlap: strong runs with and without --overlap (blocking vs. non-blocking
            edge exchange), merge inflows: the merged strong runs of all inflows.

--mfp is the mean free path (coeff = 1/mfp, larger: higher ranks), --eps and
--min_size go to the balancer.
Files: data/benchmarks/hpc_<experiment>_<inflow>_Nx<Nx>_n<n_domains>[_mfp<mfp>]
[_overlap][_<strategy | layout>]<suffix>_p<p>.json, merged without _p<p>,
plots/<merged>[_<figure>].png.
merge takes only the runs with the same --overlap and --suffix.
Clean timings: run alone, mpirun --bind-to core --map-by core ... --repeat 3
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402

EXPERIMENTS = ("single", "strong", "weak", "domains", "asymmetric", "balance")
MERGES = ("strong", "weak", "domains", "asymmetric", "balance", "overlap", "inflows")
STRATEGIES = ("static", "reassign", "split", "shift")
LAYOUTS = ("even", "boundary", "middle")


### Names

VARIANT = {"balance": "strategy", "asymmetric": "layout"}  # differs besides p


def variant(experiment: str, args) -> str | None:
    return getattr(args, VARIANT[experiment]) if experiment in VARIANT else None


def with_(args, **kw) -> argparse.Namespace:
    """A copy of args with kw changed."""
    return argparse.Namespace(**{**vars(args), **kw})


def merged_name(experiment: str, args, var: str | None = None) -> str:
    """
    File name of the merged experiment, e.g. 'hpc_strong_beam_Nx16384_n96'.

    Fixed order: hpc_<experiment>_<inflow>_Nx<Nx>_n<n>[_mfp<mfp>][_overlap]
    [_<variant>]<suffix>, so the run files of one balance case differ only in the
    strategy and p. var overrides the variant of args, "*" gives the glob over all
    variants.
    """
    n_domains = 1 if experiment == "single" else args.n_domains
    name = f"hpc_{experiment}_{args.inflow}_Nx{args.Nx}_n{n_domains}"
    if args.mfp != 1.0:
        name += f"_mfp{args.mfp:g}"
    if args.overlap:
        name += "_overlap"
    var = var or variant(experiment, args)
    return name + (f"_{var}" if var else "") + args.suffix


def run_name(experiment: str, args, p: int) -> str:
    """File name of one run, e.g. 'hpc_strong_beam_Nx16384_n96_p032'."""
    return f"{merged_name(experiment, args)}_p{p:03d}"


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
    if args.eps is not None:  # else the balancer's own
        kw["eps"] = args.eps
    if args.strategy in ("split", "shift"):  # drop_tol: the truncation of the step
        kw.update(drop_tol=args.tol, min_size=args.min_size)
    if args.strategy == "split":
        kw["max_domains"] = 2 * args.n_domains
    return kw


def layout_sizes(Nx: int, n_domains: int, layout: str) -> list[int] | None:
    """
    Mirror-symmetric subdomain sizes, None for the even split.

    boundary: small at both physical boundaries, e.g. 1 : 2 : 3 : 4 : 4 : 3 : 2 : 1
    middle:   the other way around,              e.g. 4 : 3 : 2 : 1 : 1 : 2 : 3 : 4
    """
    if layout == "even":
        return None
    weights = np.minimum(np.arange(1, n_domains + 1), np.arange(n_domains, 0, -1))
    if layout == "middle":
        weights = weights.max() + 1 - weights
    sizes = Nx * weights // weights.sum()
    sizes[np.argsort(-weights, kind="stable")[:Nx - sizes.sum()]] += 1  # remainder
    return sizes.tolist()


### One run, collective on all ranks of the launch

def run_one(experiment: str, args, world):
    p = world.Get_size()
    kw = dict(Nmu=args.Nmu, r=args.r, t_f=args.t_f, cfl=args.cfl, tol=args.tol,
              seed=args.seed, inflow=args.inflow, repeat=args.repeat,
              overlap=args.overlap, eps=args.mfp)
    Nx, n_domains = args.Nx, args.n_domains

    if experiment == "single":
        assert p == 1, "single: start with 1 process (mpirun -n 1)"
        n_domains = 1
    elif experiment == "weak":
        Nx, n_domains = args.Nx * p, args.n_domains * p
    elif experiment == "asymmetric":
        assert args.layout is not None, "asymmetric needs --layout"
        kw["sizes"] = layout_sizes(Nx, n_domains, args.layout)
    elif experiment == "balance":
        assert args.strategy is not None, "balance needs --strategy"
        # the same windows for all strategies, also for static
        kw.update(balance=balance_kw(args), window=args.every)
        if args.strategy == "shift":  # moves rows, not subdomains
            n_domains = p
    assert n_domains >= p, f"n_domains = {n_domains} < p = {p}"
    if experiment in ("strong", "domains") and n_domains % p and world.Get_rank() == 0:
        print(f"WARNING: {n_domains} subdomains on {p} processes: uneven blocks")
    # Fewer grid points than r crashes in add_basis, the other ranks would hang
    assert min(kw.get("sizes") or [Nx // n_domains]) >= max(2, args.r), \
        "too few grid points per subdomain"

    info = start_info(world)
    res = C.run_mpi(p, Nx, n_domains, **kw)
    if world.Get_rank() != 0:
        return
    rec = C.summary(res, p, Nx, n_domains)
    rec.update(fingerprint=fingerprint(res), strategy=args.strategy,
               layout=args.layout, overlap=args.overlap)
    C.print_table([rec])
    name = run_name(experiment, args, p)
    path = C.save_json(name, info, args=vars(args), experiment=experiment,
                       records=[rec])
    print(f"Saved {path}")
    if args.strategy == "reassign":
        print(f"Saved {P.save_fig(P.plot_reassignment(res), name + '_reassignment')}")


### Merge, no MPI needed

def load_runs(pattern: str, args) -> list[dict]:
    """
    All single-run files matching data/benchmarks/<pattern>.json that were run with
    the same --overlap and --suffix as args.

    The glob alone is not enough: '*' also matches '_overlap' or a suffix, e.g.
    '..._n96_*_p*' matches '..._n96_overlap_reassign_p016' as well.
    """
    paths = sorted(C.DATA_DIR.glob(f"{pattern}.json"))
    runs = [run for run in (C.load_json(path.stem) for path in paths)
            if run["args"].get("overlap", False) == args.overlap
            and run["args"].get("suffix", "") == args.suffix]
    assert runs, (f"No files {C.DATA_DIR / pattern}.json with overlap = "
                  f"{args.overlap}, suffix = '{args.suffix}'")
    return runs


def collect(experiment: str, args) -> tuple[str, list[dict], list[dict]]:
    """Name of the merged file, the runs and their records, sorted."""
    name = merged_name(experiment, args)
    if experiment == "domains":
        # one launch per n_domains at the same p: the n_domains part varies
        runs = load_runs(name.replace(f"_n{args.n_domains}", "_n*") + "_p*", args)
        key = lambda rec: rec["n_domains"]  # noqa: E731
    elif experiment in VARIANT:
        runs = load_runs(f"{merged_name(experiment, args, var='*')}_p*", args)
        order = STRATEGIES if experiment == "balance" else LAYOUTS
        field = VARIANT[experiment]
        key = lambda rec: (order.index(rec[field]), rec["p"])  # noqa: E731
    else:
        runs = load_runs(f"{name}_p*", args)
        key = lambda rec: rec["p"]  # noqa: E731
    records = sorted((r["records"][0] for r in runs), key=key)
    if experiment == "domains":
        name = name.replace(f"_n{args.n_domains}", "") + f"_p{records[0]['p']:03d}"
    return name, runs, records


def merge(experiment: str, args):
    if experiment == "overlap":
        merge_overlap(args)
        return
    if experiment == "inflows":
        plot_inflows(args)
        return
    name, runs, records = collect(experiment, args)
    if experiment == "strong":
        add_strong_reference(records, args)
    if experiment == "balance":  # bit-identical to static at the same p
        static = {r["p"]: r for r in records if r["strategy"] == "static"}
        for rec in records:
            ref = static.get(rec["p"], {})
            rec["identical"] = rec["fingerprint"] == ref.get("fingerprint")
            rec["gain"] = ref["time_per_step"] / rec["time_per_step"] if ref else None
    C.print_table(records)
    path = C.save_json(name, runs[0]["system"], experiment=experiment,
                       hosts=sorted({r["system"].get("host") for r in runs}),
                       args=[r["args"] for r in runs], records=records)
    print(f"Saved {path}")
    if experiment == "balance":
        figures = balance_figures(records)
    else:
        figure = asymmetric_figure if experiment == "asymmetric" else summary_figure
        figures = {"": figure(experiment, records)}
    for key, fig in figures.items():
        print(f"Saved {P.save_fig(fig, name + key)}")


def add_strong_reference(records: list[dict], args):
    """Bit-identity to the smallest p and the speedup vs. 'single', if it was run."""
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


def merge_overlap(args):
    """Strong runs blocking vs. overlap: time per step and share of the exchange."""
    _, runs, blocking = collect("strong", with_(args, overlap=False))
    _, _, overlap = collect("strong", with_(args, overlap=True))
    for b, o in zip(blocking, overlap):  # the same result, only the exchange differs
        o["identical"] = o["fingerprint"] == b["fingerprint"]
    records = blocking + overlap
    for rec in records:
        rec["exchange_share"] = float(np.mean(rec["exchange"]) / rec["runtime"])
    name = merged_name("overlap", with_(args, overlap=False))
    path = C.save_json(name, runs[0]["system"], experiment="overlap", records=records)
    print(f"Saved {path}")
    print(f"Saved {P.save_fig(overlap_figure(records), name)}")


### Figures of the merged records

def summary_figure(experiment: str, records: list[dict]):
    """Strong: speedup and efficiency; weak, domains: time per step and imbalance."""
    p = np.array([rec["p"] for rec in records])
    t = np.array([rec["time_per_step"] for rec in records]) * 1e3
    imbalance = [rec["imbalance"] for rec in records]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    if experiment == "strong":
        speedup = t[0] / t
        axes[0].plot(p, speedup, "o-", label="vs. same decomposition on 1 process")
        if records[0].get("speedup_vs_single") is not None:
            axes[0].plot(p, [rec["speedup_vs_single"] for rec in records], "s--",
                         label="vs. 1 domain on 1 process")
        axes[0].plot(p, p / p[0], "k--", lw=1, label="ideal")
        axes[0].set(xlabel="MPI processes $p$", ylabel="speedup", xticks=p,
                    title=f"Strong scaling, Nx = {records[0]['Nx']}, "
                          f"{records[0]['n_domains']} domains")
        # only vs. the same decomposition: vs. 1 domain it would be > 100 %
        axes[1].plot(p, speedup / (p / p[0]) * 100, "o-")
        axes[1].set(xlabel="MPI processes $p$", ylabel="parallel efficiency (%)",
                    xticks=p, ylim=(0, 110), title="Efficiency")
    else:
        x = p if experiment == "weak" else np.array([r["n_domains"] for r in records])
        xlabel = "MPI processes $p$" if experiment == "weak" else "number of domains"
        title = (f"Weak scaling, Nx = {records[0]['Nx'] // p[0]} per process"
                 if experiment == "weak"
                 else f"{p[0]} processes, Nx = {records[0]['Nx']}")
        axes[0].plot(x, t, "o-", label="measured")
        if experiment == "weak":
            axes[0].axhline(t[0], color="k", ls="--", lw=1, label="ideal")
        axes[0].set(xlabel=xlabel, ylabel="time per step (ms)", xticks=x,
                    ylim=(0, None), title=title)
        axes[1].plot(x, imbalance, "o-")
        axes[1].axhline(1.0, color="k", ls="--", lw=1)
        # Fixed range from 1 (balanced), so small differences stay small
        axes[1].set(xlabel=xlabel, ylabel="max busy / mean busy", xticks=x,
                    ylim=(0.95, max(1.25, 1.05 * max(imbalance))),
                    title="Load imbalance")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    return fig


def asymmetric_figure(experiment: str, records: list[dict]):
    """Balance E(t) and busy time per process of every layout (at the largest p)."""
    p = max(rec["p"] for rec in records)
    records = [rec for rec in records if rec["p"] == p]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, rec in enumerate(records):
        style = dict(color=f"C{i}", ls=["-", "--", ":"][i], lw=2)
        axes[0].plot(rec["t_hist"], rec["proc_balance"], **style,
                     label=rf"{rec['layout']} (busy $\mathcal{{E}}$ = "
                           rf"{rec['balance']:.2f})")
        axes[1].plot(range(p), rec["busy"], **style, marker="os^"[i], ms=8,
                     label=f"{rec['layout']} "
                           f"({rec['time_per_step'] * 1e3:.2f} ms/step)")
    axes[0].axhline(1.0, color="k", ls="--", lw=1)
    axes[0].set(xlabel="$t$",
                ylabel=r"$\mathcal{E}(t)$ = min / max of the summed $r$ per process",
                ylim=(0, 1.05), title="Load balance over time (from the low rank $r$)")
    axes[1].set(xlabel="process", ylabel="busy time (s)", ylim=(0, None),
                xticks=range(p), xticklabels=[f"P{i}" for i in range(p)],
                title="Busy time per process")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{records[0]['n_domains']} domains on {p} processes, "
                 f"Nx = {records[0]['Nx']}")
    return fig


STYLE = {"static": ("static split", "0.55"),  # strategy -> (label, colour)
         "reassign": ("reassign (moves subdomains)", "C0"),
         "split": ("split (splits subdomains)", "C2"),
         "shift": ("shift (moves boundaries)", "C1")}


def balance_figures(records: list[dict]) -> dict:
    """Gain over static per p; imbalance and shift boundaries at the largest p."""
    print(f"\n{'strategy':>9} {'p':>3} {'ms/step':>9} {'gain':>6} {'eff. imb.':>10} "
          f"{'domains':>9} {'identical':>10}")
    for rec in records:
        gain = f"{rec['gain']:.2f}x" if rec["gain"] else "-"
        print(f"{rec['strategy']:>9} {rec['p']:>3} {rec['time_per_step'] * 1e3:>9.2f} "
              f"{gain:>6} {rec['imbalance_eff']:>10.2f} "
              f"{rec['n_domains']:>4}->{rec['n_domains_final']:<4} "
              f"{str(rec['identical']):>10}")
    p_max = max(rec["p"] for rec in records)
    figures = {"_gain": gain_figure(records),
               "_imbalance": imbalance_figure([r for r in records if r["p"] == p_max])}
    shift = [r for r in records if r["strategy"] == "shift" and r["p"] == p_max]
    if shift:
        figures["_boundaries"] = boundaries_figure(shift[0])
    return figures


def gain_figure(records: list[dict]):
    """Speedup of every strategy over the static split, grouped by p."""
    ps = sorted({r["p"] for r in records if r["gain"] and r["p"] > 1})
    methods = [m for m in STRATEGIES[1:] if any(r["strategy"] == m for r in records)]
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for j, m in enumerate(methods):
        label, colour = STYLE[m]
        for i, p in enumerate(ps):
            x = i + (j - (len(methods) - 1) / 2) * width
            rec = next((r for r in records if r["p"] == p and r["strategy"] == m), None)
            if rec is None:
                continue
            ax.bar(x, rec["gain"] - 1, width * 0.92, bottom=1, color=colour,
                   label=label if i == 0 else None)
            ax.text(x, max(rec["gain"], 1) + 0.01, f"{rec['gain']:.2f}x",
                    ha="center", va="bottom", fontsize=9)
    ax.axhline(1, color=STYLE["static"][1], lw=1.5)
    ax.set_xticks(range(len(ps)), [f"p = {p}" for p in ps])
    ax.set_xlim(-0.5, len(ps) - 0.5)
    ax.set_ylabel("speedup over the static split")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False)
    fig.tight_layout()
    return fig


def imbalance_figure(records: list[dict]):
    """Imbalance of every busy-time window over time, one line per strategy."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for rec in records:
        label, colour = STYLE[rec["strategy"]]
        ax.step(rec["busy_t"], rec["imbalance_windows"], color=colour, lw=1.5,
                where="post", label=f"{label}, mean {rec['imbalance_eff']:.2f}")
    ax.axhline(1, color="k", ls=":", lw=1)
    ax.set(xlabel="time $t$", ylabel="max / mean busy time per window",
           ylim=(0.95, None))
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    return fig


def boundaries_figure(rec: dict):
    """Process boundaries of a shift run over time, the static ones dashed."""
    p, Nx, layout = rec["p"], rec["Nx"], rec["balancer"]["layout"]
    t_end = rec["t_hist"][-1]
    times = [t for t, _, _ in layout] + [t_end]
    # x of every process boundary after every change, [change][boundary]
    xb = np.array([np.cumsum(sizes)[np.array(b[1:-1], dtype=int) - 1] / Nx
                   for _, sizes, b in layout])
    shift, static = STYLE["shift"][1], STYLE["static"][1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for k in range(1, p):
        ax.axhline(k / p, color=static, ls="--", lw=0.8)
    for j in range(xb.shape[1]):
        ax.stairs(xb[:, j], times, baseline=None, color=shift, lw=1.8)
    edges = np.concatenate([[0], xb[-1], [1]])
    for k in range(p):  # process labels at the right end
        ax.text(t_end * 1.01, (edges[k] + edges[k + 1]) / 2, f"P{k}", va="center",
                fontsize=9, color="0.35")
    ax.plot([], [], color=shift, lw=1.8, label="shift boundaries")
    ax.plot([], [], color=static, ls="--", lw=0.8, label="static boundaries")
    ax.set(xlabel="time $t$", ylabel="position $x$", xlim=(0, t_end), ylim=(0, 1))
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    return fig


def overlap_figure(records: list[dict]):
    """Time per step and share of the runtime in the exchange vs. p."""
    labels = {False: "blocking (Sendrecv)", True: "overlap (Isend / Irecv)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, ov in enumerate((False, True)):
        recs = [rec for rec in records if rec["overlap"] == ov]
        p = [rec["p"] for rec in recs]
        style = dict(color=f"C{i}", marker="os"[i], ls="-" if i == 0 else "--",
                     label=labels[ov])
        axes[0].plot(p, [rec["time_per_step"] * 1e3 for rec in recs], **style)
        axes[1].plot(p, [rec["exchange_share"] * 100 for rec in recs], **style)
    ps = sorted({rec["p"] for rec in records})
    axes[0].set(xlabel="MPI processes $p$", ylabel="time per step (ms)",
                xscale="log", yscale="log")
    axes[1].set(xlabel="MPI processes $p$", ylabel="share of runtime in exchange (%)",
                xscale="log", ylim=(0, None))
    for ax in axes:
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.minorticks_off()
        ax.legend(fontsize=8)
    return fig


def plot_inflows(args):
    """Balance E(t) at the largest p of the merged strong runs of every inflow."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, inflow in enumerate(INFLOWS):
        name = merged_name("strong", with_(args, inflow=inflow))
        if not (C.DATA_DIR / f"{name}.json").exists():
            continue
        rec = C.load_json(name)["records"][-1]
        ax.plot(rec["t_hist"], rec["proc_balance"], f"C{i}", lw=2,
                label=rf"{inflow} (p = {rec['p']}, busy $\mathcal{{E}}$ = "
                      rf"{rec['balance']:.2f})")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set(xlabel="$t$",
           ylabel=r"$\mathcal{E}(t)$ = min / max of the summed $r$ per process",
           ylim=(0, 1.05), title="Load balance over time (from the low rank $r$)")
    ax.legend(fontsize=8, loc="lower right")
    name = merged_name("inflows", args).replace(f"_{args.inflow}", "")
    print(f"Saved {P.save_fig(fig, name)}")


### Command line

def parser() -> argparse.ArgumentParser:
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("experiment", choices=[*EXPERIMENTS, "merge"])
    ps.add_argument("merge_experiment", nargs="?", choices=MERGES,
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
    ps.add_argument("--eps", type=float,
                    help="balance: tolerated imbalance, default the balancer's own")
    ps.add_argument("--min_size", type=int, default=16,
                    help="balance split/shift: minimum grid points of a subdomain")
    ps.add_argument("--layout", choices=LAYOUTS, help="asymmetric only")
    ps.add_argument("--mfp", type=float, default=1.0,
                    help="mean free path, coeff = 1/mfp (larger: higher ranks)")
    ps.add_argument("--suffix", default="", help="appended to all file names")
    ps.add_argument("--overlap", action="store_true",
                    help="non-blocking edge exchange, overlapped with computation")
    return ps


if __name__ == "__main__":
    args = parser().parse_args()
    if args.experiment == "merge":
        assert args.merge_experiment, "merge needs the experiment, e.g. merge strong"
        args.strategy = args.layout = None  # merge collects all variants
        merge(args.merge_experiment, args)
    else:
        from mpi4py import MPI

        run_one(args.experiment, args, MPI.COMM_WORLD)
