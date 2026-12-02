"""
Load balancing of the 1x1d domain decomposition on p MPI processes.

    mpirun -n 8 python -m DLR_rt.benchmarks.d1x1.balancing balanced --n_domains 32
    mpirun -n 8 python -m DLR_rt.benchmarks.d1x1.balancing compare --n_domains 32 \
        --inflow beam --every 25 100
    python -m DLR_rt.benchmarks.d1x1.balancing plot compare --inflow beam \
        --n_domains 32                (only plot, the same --inflow/--Nx/--mfp/
                                       --n_domains/--suffix as the run)

balanced: static. Even split vs. balanced split (partition.balanced_bounds) for
          every p, with the measured busy time per subdomain of the 1-process run.
compare:  the static even split vs. the dynamic strategies of
          DLR_rt.src.d1x1.balancing (--strategies), one run per --every:
            reassign  moves whole subdomains, starts from the even split
            split     splits expensive subdomains, starts from the even split
            shift     moves rows across the process boundaries, starts from one
                      subdomain per process
          Column 'eff.' is the imbalance per update window
          (common.window_imbalance). reassign is bit-identical to the 1-process
          run (column 'identical'), split / shift only close to it ('rel. diff').

    mpirun -n 8 python -m DLR_rt.benchmarks.d1x1.balancing compare --Nx 2048 \
        --Nmu 128 --n_domains 8 --mfp 5 --conservative --every 50

--eps is the tolerated imbalance of the balancers (default: each strategy's own),
--mfp the mean free path (coeff = 1/mfp, larger: higher ranks), t_f default
max(1, mfp), dt from C.dt_eps.
Results: data/benchmarks/compare_beam_Nx512_measured_n32.json, plots/bench_compare_...
Clean timings: run alone, mpirun --bind-to core --map-by core ... --repeat 3
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402
import math  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.balancing import STRATEGIES  # noqa: E402
from DLR_rt.src.d1x1.balancing.partition import (  # noqa: E402
    balanced_bounds,
    balanced_bounds_brute,
    even_bounds,
    imbalance,
    measured_weights,
)
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402


def case(args) -> dict:
    """Keyword arguments of C.run_mpi that are the same for all runs."""
    return dict(Nmu=args.Nmu, r=args.r, t_f=args.t_f, cfl=args.cfl, tol=args.tol,
                seed=args.seed, inflow=args.inflow, repeat=args.repeat,
                eps=args.mfp, conservative=args.conservative)


def tag(args) -> str:
    """File name part; 'measured' and '_eps' as in the older result files."""
    mfp = f"_eps{args.mfp:g}" if args.mfp != 1.0 else ""
    return C.tag(args.inflow, args.Nx, mfp + args.suffix, weights="measured",
                 n_domains=args.n_domains)


def balancer_kw(args, strategy: str, every: int) -> dict:
    """Parameters of one balancer run (C.run_mpi balance=...)."""
    kw = dict(strategy=strategy, every=every)
    if args.eps is not None:
        kw["eps"] = args.eps
    if strategy in ("split", "shift"):
        kw.update(drop_tol=args.tol, min_size=args.min_size)
    if strategy == "split":
        kw["max_domains"] = args.max_domains
    if strategy == "shift":
        kw["damping"] = args.damping
    return kw


### Experiments, collective on all ranks, the records only on rank 0

def balanced(args, world) -> list[dict]:
    """
    Even vs. balanced split of the same decomposition, for every p.

    1. p = 1: reference for the speedup and the bit-identity check. Its busy time
       per subdomain gives the weights, the cost of a subdomain does not depend on
       which process computes it.
    2. For every p > 1: even split and balanced split (smallest maximum block of
       the weights). The result is bit-identical, only the distribution differs.
    """
    n_domains = args.n_domains or 2 * max(args.ranks)
    ref = C.run_mpi(1, args.Nx, n_domains, **case(args))
    weights = measured_weights(ref.timings) if ref is not None else None
    weights = world.bcast(weights, root=0)  # same weights, so same bounds everywhere

    records = []
    if ref is not None:
        rec = C.summary(ref, 1, args.Nx, n_domains)
        rec.update(split="even", bounds=[0, n_domains], predicted_imbalance=1.0,
                   identical=True, weights=list(map(float, weights)))
        records.append(rec)

    for p in [p for p in args.ranks if p > 1]:
        splits = {"even": even_bounds(n_domains, p),
                  "balanced": balanced_bounds(weights, p)}
        for split, bounds in splits.items():
            if split == "balanced" and bounds == splits["even"]:
                # Nothing to balance, the run would be the same (same on all ranks)
                if world.Get_rank() == 0:
                    records.append({**records[-1], "split": "balanced"})
                continue
            res = C.run_mpi(p, args.Nx, n_domains, **case(args), bounds=bounds)
            if res is None:
                continue
            rec = C.summary(res, p, args.Nx, n_domains)
            rec.update(split=split, bounds=bounds,
                       predicted_imbalance=imbalance(weights, bounds),
                       identical=C.identical(res, ref))
            if split == "balanced" and math.comb(n_domains - 1, p - 1) <= 200_000:
                # The bisection has to reach the optimum of the brute force
                brute = imbalance(weights, balanced_bounds_brute(weights, p))
                rec["optimal"] = bool(np.isclose(rec["predicted_imbalance"], brute))
            records.append(rec)
            if p == max(args.ranks):
                C.plot_details(res, f"bench_balanced_{split}_{tag(args)}_p{p}")

    if world.Get_rank() == 0:
        print(f"\n{'p':>3} {'even ms':>8} {'bal. ms':>8} {'gain':>6} "
              f"{'imb. even':>10} {'imb. bal.':>10} {'predicted':>10}  bounds")
        for ev, ba in zip(records[1::2], records[2::2]):
            print(f"{ev['p']:>3} {ev['time_per_step'] * 1e3:>8.2f} "
                  f"{ba['time_per_step'] * 1e3:>8.2f} "
                  f"{ev['time_per_step'] / ba['time_per_step']:>5.2f}x "
                  f"{ev['imbalance']:>10.2f} {ba['imbalance']:>10.2f} "
                  f"{ev['predicted_imbalance']:>4.2f}/{ba['predicted_imbalance']:<5.2f}"
                  f"  {ba['bounds']}")
    return records


def compare(args, world) -> list[dict]:
    """
    Static even split vs. every strategy in --strategies, for every p and --every.

    All runs record the busy time per window of min(--every) steps, so the static
    runs are measured on the same windows as the balanced ones.
    p = 1 is the reference: reassign is bit-identical to it, split and shift only
    close to it (rel. diff, about the difference between two fixed decompositions).
    """
    n_domains = args.n_domains or 2 * max(args.ranks)
    window = min(args.every)
    ref = C.run_mpi(1, args.Nx, n_domains, **case(args), busy_every=window)
    records = []
    if ref is not None:
        rec = C.summary(ref, 1, args.Nx, n_domains)
        rec.update(split="even", identical=True, rel_diff=0.0)
        records.append(rec)

    for p in [p for p in args.ranks if p > 1]:
        variants = {"even": (n_domains, None)}
        for e in args.every:
            for strategy in args.strategies:
                n0 = p if strategy == "shift" else n_domains  # shift: 1 per process
                if strategy == "reassign" and n0 == p:
                    continue  # one subdomain per process, nothing to move
                variants[f"{strategy} {e}"] = (n0, balancer_kw(args, strategy, e))
        for name, (n0, balance) in variants.items():
            res = C.run_mpi(p, args.Nx, n0, **case(args), balance=balance,
                            busy_every=window)
            if res is None:
                continue
            rec = C.summary(res, p, args.Nx, n0)
            rec.update(split=name, identical=C.identical(res, ref),
                       rel_diff=C.rel_diff(res, ref))
            records.append(rec)
            if balance and p == max(args.ranks):
                slug = name.replace(" ", "_")
                if balance["strategy"] == "reassign":
                    fig = P.plot_reassignment(res)
                else:
                    fig = C.details_figure(res, f"{name} p = {p}")
                fname = f"bench_compare_{tag(args)}_p{p}_{slug}"
                print(f"Saved {P.save_fig(fig, fname)}")

    if world.Get_rank() == 0:
        print(f"\n{'p':>3} {'variant':>14} {'ms/step':>8} {'gain':>6} {'imbal.':>7} "
              f"{'eff.':>6} {'domains':>9} {'geometry':>12} {'moved':>6} "
              f"{'rel. diff':>9} {'rebal.':>7}")
        even = {}
        for rec in records[1:]:
            even.setdefault(rec["p"], rec["time_per_step"])
            bal = rec["balancer"] or {}
            share = max(rec["rebalance"]) / rec["runtime"] * 100 if bal else 0.0
            geom = {"split": f"{bal.get('n_splits')}s",
                    "shift": f"{bal.get('n_shifts')}x {bal.get('rows_moved')}r"
                    }.get(bal.get("name"), "-")
            print(f"{rec['p']:>3} {rec['split']:>14} "
                  f"{rec['time_per_step'] * 1e3:>8.2f} "
                  f"{even[rec['p']] / rec['time_per_step']:>5.2f}x "
                  f"{rec['imbalance']:>7.2f} {rec['imbalance_eff']:>6.2f} "
                  f"{rec['n_domains']:>4}->{rec['n_domains_final']:<4} {geom:>12} "
                  f"{bal.get('n_moved', '-'):>6} {rec['rel_diff']:>9.1e} "
                  f"{share:>6.1f}%")
        print("geometry: s = splits, x = interface shifts, r = rows moved")
    return records


EXPERIMENTS = {"balanced": balanced, "compare": compare}


### Plots from the records

def plot_balanced(records: list[dict], name: str):
    """Speedup and imbalance of the even vs. the balanced split, vs. p."""
    t1 = records[0]["time_per_step"]  # p = 1, the same for both splits
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (split, marker) in enumerate([("even", "o"), ("balanced", "s")]):
        recs = [records[0]] + [r for r in records[1:] if r["split"] == split]
        p = np.array([r["p"] for r in recs])
        t = np.array([r["time_per_step"] for r in recs])
        axes[0].plot(p, t1 / t, f"C{i}", marker=marker, label=f"{split} split")
        axes[1].plot(p, [r["imbalance"] for r in recs], f"C{i}", marker=marker,
                     label=f"{split}, measured")
        axes[1].plot(p, [r["predicted_imbalance"] for r in recs], f"C{i}", ls=":",
                     marker=marker, mfc="none",
                     label=f"{split}, predicted from weights")
    axes[0].plot(p, p, "k--", lw=1, label="ideal")
    axes[0].set(xlabel="MPI processes $p$", ylabel="speedup vs. 1 process", xticks=p,
                title=f"Nx = {records[0]['Nx']}, {records[0]['n_domains']} domains")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    axes[1].set(xlabel="MPI processes $p$", ylabel="max busy / mean busy", xticks=p,
                ylim=(0.95, None), title="Load imbalance")
    for ax in axes:
        ax.legend(fontsize=8)
    print(f"Saved {P.save_fig(fig, f'bench_balanced_{name}')}")


# Simple figures of the compare experiment, one question each. Fixed colour per
# method in every figure, the static split is the grey baseline.
METHODS = {  # variant prefix -> (label, colour)
    "even": ("static split", "0.55"),
    "reassign": ("reassign (moves subdomains)", "C0"),
    "split": ("split (splits subdomains)", "C2"),
    "shift": ("shift (moves boundaries)", "C1"),
}
SIMPLE = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
          "axes.titlesize": 12, "legend.frameon": False}


def _method(variant: str) -> str:
    """'split 50' -> 'split'."""
    return variant.split()[0]


def plot_compare_gain(records: list[dict], name: str):
    """Gain of every strategy over the static split, grouped by p."""
    ps = sorted({r["p"] for r in records if r["p"] > 1})
    static = {r["p"]: r["time_per_step"] for r in records if r["split"] == "even"}
    methods = [m for m in STRATEGIES if any(_method(r["split"]) == m for r in records)]
    width = 0.8 / max(1, len(methods))
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for j, m in enumerate(methods):
            label, col = METHODS[m]
            for i, p in enumerate(ps):
                rec = next((r for r in records if r["p"] == p
                            and _method(r["split"]) == m), None)
                x = i + (j - (len(methods) - 1) / 2) * width
                if rec is None:  # e.g. reassign with one subdomain per process
                    ax.text(x, 1.01, "n/a", ha="center", va="bottom", fontsize=8,
                            color="0.5")
                    continue
                gain = static[p] / rec["time_per_step"]
                ax.bar(x, gain - 1, width * 0.92, bottom=1, color=col,
                       label=label if i == 0 else None)
                ax.text(x, max(gain, 1) + 0.01, f"{gain:.2f}x", ha="center",
                        va="bottom", fontsize=9)
        ax.axhline(1, color=METHODS["even"][1], lw=1.5)
        ax.text(len(ps) - 0.5, 1, " static split", va="center", fontsize=9,
                color="0.35")
        ax.set_xticks(range(len(ps)), [f"p = {p}" for p in ps])
        ax.set_xlim(-0.5, len(ps) - 0.5)
        ax.set_ylabel("speedup over the static split")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))  # room for the value labels
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        fig.tight_layout()
        print(f"Saved {P.save_fig(fig, f'bench_compare_{name}_gain')}")


def plot_compare_imbalance(records: list[dict], name: str):
    """Imbalance of every update window over time at the largest p."""
    p = max(r["p"] for r in records)
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for m in ("even", *STRATEGIES):
            rec = next((r for r in records if r["p"] == p and _method(r["split"]) == m
                        and r.get("imbalance_windows")), None)
            if rec is None:
                continue
            label, col = METHODS[m]
            ax.plot(rec["busy_t"], rec["imbalance_windows"], color=col, lw=1.5,
                    label=f"{label}, mean {rec['imbalance_eff']:.2f}")
        ax.axhline(1, color="k", ls=":", lw=1)
        ax.annotate("perfect balance", (1, 1), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right",
                    va="bottom", fontsize=9, color="0.35")
        ax.set(xlabel="time $t$", ylabel="max / mean busy time per window",
               ylim=(0.95, None))
        ax.legend(fontsize=9, loc="upper right")
        fig.tight_layout()
        print(f"Saved {P.save_fig(fig, f'bench_compare_{name}_imbalance')}")


def plot_compare_boundaries(records: list[dict], name: str):
    """Process boundaries of the shift strategy over time, static ones dashed."""
    p = max(r["p"] for r in records)
    rec = next((r for r in records if r["p"] == p and _method(r["split"]) == "shift"
                and r.get("balancer")), None)
    if rec is None:
        return
    Nx, layout, t_end = rec["Nx"], rec["balancer"]["layout"], rec["t_hist"][-1]
    times = [t for t, _, _ in layout] + [t_end]
    # x position of every process boundary after every change, [change][boundary]
    xb = np.array([np.cumsum(sizes)[np.array(b[1:-1], dtype=int) - 1] / Nx
                   for _, sizes, b in layout])
    shift_col, static_col = METHODS["shift"][1], METHODS["even"][1]
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for k in range(1, p):  # static boundaries
            ax.axhline(k / p, color=static_col, ls="--", lw=0.8)
        for j in range(xb.shape[1]):
            ax.stairs(xb[:, j], times, baseline=None, color=shift_col, lw=1.8)
        edges = np.concatenate([[0], xb[-1], [1]])
        for k in range(p):  # process labels at the right end
            ax.text(t_end * 1.01, (edges[k] + edges[k + 1]) / 2, f"P{k}", va="center",
                    fontsize=9, color="0.35")
        ax.plot([], [], color=shift_col, lw=1.8, label="shift boundaries")
        ax.plot([], [], color=static_col, ls="--", lw=0.8, label="static boundaries")
        ax.set(xlabel="time $t$", ylabel="position $x$", xlim=(0, t_end), ylim=(0, 1))
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
        fig.tight_layout()
        print(f"Saved {P.save_fig(fig, f'bench_compare_{name}_boundaries')}")


def plot_compare(records: list[dict], name: str):
    """Three simple figures: gain, imbalance over time, process boundaries."""
    plot_compare_gain(records, name)
    plot_compare_imbalance(records, name)
    plot_compare_boundaries(records, name)


PLOTS = {"balanced": plot_balanced, "compare": plot_compare}


def parser() -> argparse.ArgumentParser:
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("experiment", choices=[*EXPERIMENTS, "plot"])
    ps.add_argument("plot_experiment", nargs="?", choices=list(EXPERIMENTS),
                    help="for 'plot': which one")
    ps.add_argument("--Nx", type=int, default=512)
    ps.add_argument("--Nmu", type=int, default=64)
    ps.add_argument("--r", type=int, default=5, help="initial rank")
    ps.add_argument("--t_f", type=float, default=None, help="default max(1, mfp)")
    ps.add_argument("--cfl", type=float, default=0.25)
    ps.add_argument("--tol", type=float, default=1e-7)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--inflow", choices=list(INFLOWS), default="tanh")
    ps.add_argument("--repeat", type=int, default=1, help="take the fastest run")
    ps.add_argument("--ranks", type=int, nargs="+",
                    help="processes p, default 1, 2, 4, ... <= mpirun -n")
    ps.add_argument("--n_domains", type=int, help="total, default 2 * max p")
    ps.add_argument("--mfp", type=float, default=1.0,
                    help="mean free path, coeff = 1/mfp (larger: higher ranks)")
    ps.add_argument("--conservative", action="store_true",
                    help="mu weights with sum 2 (C.conservative_mu)")
    ps.add_argument("--strategies", nargs="+", choices=STRATEGIES,
                    default=list(STRATEGIES), help="compare: which balancers")
    ps.add_argument("--every", type=int, nargs="+", default=[50],
                    help="compare: rebalance every ... steps, one run per value")
    ps.add_argument("--eps", type=float, default=None,
                    help="compare: tolerated imbalance of the balancers "
                         "(default: reassign/shift 0.05, split 0.1)")
    ps.add_argument("--min_size", type=int, default=16,
                    help="split/shift: minimum grid points of a subdomain")
    ps.add_argument("--max_domains", type=int, default=128,
                    help="split: upper bound for the number of subdomains")
    ps.add_argument("--damping", type=float, default=0.3,
                    help="shift: fraction of the computed row transfer per round")
    ps.add_argument("--suffix", default="",
                    help="appended to all result file names (also for 'plot')")
    return ps


if __name__ == "__main__":
    args = parser().parse_args()
    args.t_f = args.t_f if args.t_f is not None else max(1.0, args.mfp)

    if args.experiment == "plot":
        name = f"{args.plot_experiment}_{tag(args)}"
        PLOTS[args.plot_experiment](C.load_json(name)["records"], tag(args))
    else:
        from mpi4py import MPI

        world = MPI.COMM_WORLD
        size = world.Get_size()
        args.ranks = args.ranks or [p for p in (1, 2, 4, 8, 16, 32, 64) if p <= size]
        assert max(args.ranks) <= size, "Start mpirun with at least max(--ranks) ranks"

        info = C.start_mpi(world)
        records = EXPERIMENTS[args.experiment](args, world)
        if world.Get_rank() == 0:
            C.print_table(records)
            path = C.save_json(f"{args.experiment}_{tag(args)}", info, args=vars(args),
                               records=records)
            print(f"Saved {path}")
            PLOTS[args.experiment](records, tag(args))
