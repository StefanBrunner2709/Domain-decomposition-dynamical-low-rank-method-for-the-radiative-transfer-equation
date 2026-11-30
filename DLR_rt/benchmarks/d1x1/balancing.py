"""
Load balancing of the 1x1d domain decomposition: n_domains > p subdomains are
distributed onto p MPI processes in contiguous blocks.

    mpirun -n 8 python -m DLR_rt.benchmarks.d1x1.balancing balanced --n_domains 32
    mpirun -n 8 python -m DLR_rt.benchmarks.d1x1.balancing dynamic --n_domains 32 \
        --inflow beam --every 10 50 200
    python -m DLR_rt.benchmarks.d1x1.balancing plot dynamic --inflow beam \
        --n_domains 32                (only plot, the same --inflow/--Nx/--weights/
                                       --n_domains/--suffix as the run)

balanced: static. Even split vs. balanced split (partition.balanced_bounds) for
          every p, with weights from the 1-process run: its measured busy time per
          subdomain, or the cost model with its ranks (--weights model).
dynamic:  the split is recomputed during the run every --every steps and the
          subdomains migrate (balancer.Balancer), vs. the static even split.
split:    also the geometry adapts (balancer.SplitBalancer): expensive subdomains
          are split, cheap neighbours merged, vs. Balancer and the static split,
          and the interface shifting of shift.InterfaceBalancer (one subdomain per
          process, the process boundaries move by rows). Column 'eff.' is the
          imbalance per update window (common.window_imbalance).
          Not bit-identical, column 'rel. diff' to the 1-process run instead.
          --eps sets the mean free path (coeff = 1/eps, larger eps: higher ranks),
          t_f default max(1, eps), dt from C.dt_eps.

    mpirun -n 8 python -m DLR_rt.benchmarks.d1x1.balancing split --Nx 2048 \
        --Nmu 128 --n_domains 8 --eps 5 --conservative --every 50

Only the owner of a subdomain changes in balanced/dynamic, so every run has to be
bit-identical to the 1-process run (column 'identical').
Results: data/benchmarks/dynamic_beam_Nx512_measured_n32.json, plots/bench_dynamic_...
Clean timings: run alone, mpirun --bind-to core --map-by core ... --repeat 3
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402
import math  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402
from DLR_rt.src.d1x1.partition import (  # noqa: E402
    balanced_bounds,
    balanced_bounds_brute,
    block_imbalance,
    even_bounds,
    measured_weights,
    model_weights,
)


def case(args) -> dict:
    """Keyword arguments of C.run_mpi that are the same for all runs."""
    return dict(Nmu=args.Nmu, r=args.r, t_f=args.t_f, cfl=args.cfl, tol=args.tol,
                seed=args.seed, inflow=args.inflow, repeat=args.repeat,
                eps=args.eps, conservative=args.conservative)


def tag(args) -> str:
    eps = f"_eps{args.eps:g}" if args.eps != 1.0 else ""
    return C.tag(args.inflow, args.Nx, eps + args.suffix, weights=args.weights,
                 n_domains=args.n_domains)


### Experiments, collective on all ranks, the records only on rank 0

def balanced(args, world) -> list[dict]:
    """
    Even vs. balanced split of the same decomposition, for every p.

    1. p = 1: reference for the speedup and the bit-identity check. Its busy time
       per subdomain gives the weights, the cost of a subdomain does not depend on
       which process computes it (--weights model: cost model with its ranks).
    2. For every p > 1: even split and balanced split (smallest maximum block of
       the weights). The result is bit-identical, only the distribution differs.
    """
    n_domains = args.n_domains or 2 * max(args.ranks)
    ref = C.run_mpi(1, args.Nx, n_domains, **case(args))
    weights = None
    if ref is not None:
        weights = (measured_weights(ref.timings) if args.weights == "measured"
                   else model_weights(ref.grids, ref.rank_hist))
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
                       predicted_imbalance=block_imbalance(weights, bounds),
                       identical=C.identical(res, ref))
            if split == "balanced" and math.comb(n_domains - 1, p - 1) <= 200_000:
                # The bisection has to reach the optimum of the brute force
                brute = block_imbalance(weights, balanced_bounds_brute(weights, p))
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


def dynamic(args, world) -> list[dict]:
    """
    Even static split vs. dynamic load balancing (balancer.Balancer), for every p.

    The dynamic runs start from the even split and repartition every `every` steps
    (one run per value of --every). p = 1 is the reference for the speedup and the
    bit-identity check, the subdomains only change their owner, never the result.
    """
    n_domains = args.n_domains or 2 * max(args.ranks)
    ref = C.run_mpi(1, args.Nx, n_domains, **case(args))
    records = []
    if ref is not None:
        rec = C.summary(ref, 1, args.Nx, n_domains)
        rec.update(split="even", identical=True)
        records.append(rec)

    for p in [p for p in args.ranks if p > 1]:
        variants = {"even": None}
        variants.update({f"dynamic {e}": dict(every=e, weights=args.weights,
                                              min_gain=args.min_gain)
                         for e in args.every})
        for split, balance in variants.items():
            res = C.run_mpi(p, args.Nx, n_domains, **case(args), balance=balance)
            if res is None:
                continue
            rec = C.summary(res, p, args.Nx, n_domains)
            rec.update(split=split, identical=C.identical(res, ref))
            records.append(rec)
            if balance and p == max(args.ranks):
                name = f"bench_dynamic_reassign_{tag(args)}_p{p}_every{balance['every']}"
                print(f"Saved {P.save_fig(P.plot_reassignment(res), name)}")

    if world.Get_rank() == 0:
        print(f"\n{'p':>3} {'variant':>12} {'ms/step':>8} {'gain':>6} {'imbalance':>10} "
              f"{'changes':>8} {'moved':>6} {'rebal.+wait':>11}  final bounds")
        even = {}
        for rec in records[1:]:
            even.setdefault(rec["p"], rec["time_per_step"])
            bal = rec["balancer"] or {}
            share = max(rec["rebalance"]) / rec["runtime"] * 100 if bal else 0.0
            final = bal["history"][-1][1] if bal else "-"
            print(f"{rec['p']:>3} {rec['split']:>12} {rec['time_per_step'] * 1e3:>8.2f} "
                  f"{even[rec['p']] / rec['time_per_step']:>5.2f}x "
                  f"{rec['imbalance']:>10.2f} {bal.get('n_changes', '-'):>8} "
                  f"{bal.get('n_moved', '-'):>6} {share:>10.1f}%  {final}")
    return records


def split(args, world) -> list[dict]:
    """
    Static even split vs. Balancer vs. SplitBalancer vs. InterfaceBalancer, per p.

    All variants start from the even split of n_domains, "split 1/proc" and "shift"
    start from one subdomain per process (the balancer has to adapt the geometry).
    All runs record the busy time per window of min(--every) steps, so the static
    runs are measured on the same windows as the balanced ones.
    p = 1 is the reference: Balancer runs are bit-identical to it, split runs only
    close to it (rel. diff, the same size as the difference between two fixed
    decompositions is expected).
    """
    n_domains = args.n_domains or 2 * max(args.ranks)
    window = min(args.every)
    ref = C.run_mpi(1, args.Nx, n_domains, **case(args), busy_every=window)
    records = []
    if ref is not None:
        rec = C.summary(ref, 1, args.Nx, n_domains)
        rec.update(split="even", identical=True, rel_diff=0.0)
        records.append(rec)

    split_kw = dict(mode="split", weights=args.weights, min_gain=args.min_gain,
                    eps=args.split_tol, drop_tol=args.tol, min_size=args.min_size,
                    merge_frac=args.merge_frac, max_domains=args.max_domains)
    for p in [p for p in args.ranks if p > 1]:
        variants = {"even": (n_domains, None)}
        for e in args.every:
            variants[f"dynamic {e}"] = (n_domains, dict(every=e, weights=args.weights,
                                                        min_gain=args.min_gain))
            variants[f"split {e}"] = (n_domains, dict(every=e, **split_kw))
            if p < n_domains:
                variants[f"split 1/proc {e}"] = (p, dict(every=e, **split_kw))
            variants[f"shift {e}"] = (p, dict(mode="shift", every=e, drop_tol=args.tol,
                                              min_size=args.min_size,
                                              damping=args.damping,
                                              eps=args.shift_tol))
        for name, (n0, balance) in variants.items():
            if name.startswith("dynamic") and n0 == p:
                continue  # one subdomain per process, nothing to move
            res = C.run_mpi(p, args.Nx, n0, **case(args), balance=balance,
                            busy_every=window)
            if res is None:
                continue
            rec = C.summary(res, p, args.Nx, n0)
            rec.update(split=name, identical=C.identical(res, ref),
                       rel_diff=C.rel_diff(res, ref))
            records.append(rec)
            if balance and balance.get("mode") in ("split", "shift") \
                    and p == max(args.ranks):
                fig = C.details_figure(res, f"{name} p = {p}")
                slug = name.replace(" ", "_").replace("/", "per")
                print(f"Saved {P.save_fig(fig, f'bench_split_{tag(args)}_p{p}_{slug}')}")

    if world.Get_rank() == 0:
        print(f"\n{'p':>3} {'variant':>18} {'ms/step':>8} {'gain':>6} {'imbal.':>7} "
              f"{'eff.':>6} {'domains':>9} {'geometry':>12} {'moved':>6} "
              f"{'rel. diff':>9} {'rebal.':>7}")
        even = {}
        for rec in records[1:]:
            even.setdefault(rec["p"], rec["time_per_step"])
            bal = rec["balancer"] or {}
            share = max(rec["rebalance"]) / rec["runtime"] * 100 if bal else 0.0
            geom = {"split": f"{bal.get('n_splits')}s {bal.get('n_merges')}m",
                    "shift": f"{bal.get('n_shifts')}x {bal.get('rows_moved')}r"
                    }.get(bal.get("mode"), "-")
            print(f"{rec['p']:>3} {rec['split']:>18} {rec['time_per_step'] * 1e3:>8.2f} "
                  f"{even[rec['p']] / rec['time_per_step']:>5.2f}x "
                  f"{rec['imbalance']:>7.2f} {rec['imbalance_eff']:>6.2f} "
                  f"{rec['n_domains']:>4}->{rec['n_domains_final']:<4} {geom:>12} "
                  f"{bal.get('n_moved', '-'):>6} {rec['rel_diff']:>9.1e} {share:>6.1f}%")
        print("geometry: s = splits, m = merges, x = interface shifts, r = rows moved")
    return records


EXPERIMENTS = {"balanced": balanced, "dynamic": dynamic, "split": split}


### Plots from the records, also for older result files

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
                     marker=marker, mfc="none", label=f"{split}, predicted from weights")
    axes[0].plot(p, p, "k--", lw=1, label="ideal")
    axes[0].set(xlabel="MPI processes $p$", ylabel="speedup vs. 1 process", xticks=p,
                title=f"Nx = {records[0]['Nx']}, {records[0]['n_domains']} domains")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    axes[1].set(xlabel="MPI processes $p$", ylabel="max busy / mean busy", xticks=p,
                ylim=(0.95, None), title="Load imbalance")
    for ax in axes:
        ax.legend(fontsize=8)
    print(f"Saved {P.save_fig(fig, f'bench_balanced_{name}')}")


def plot_dynamic(records: list[dict], name: str):
    """
    Speedup and imbalance of the even split vs. dynamic balancing, and the process
    boundaries over time (largest p, most frequent rebalancing).
    """
    t1 = records[0]["time_per_step"]  # p = 1, the same for all variants
    splits = list(dict.fromkeys(r["split"] for r in records[1:]))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    markers = ["o", "s", "^", "D", "v"]
    for i, split in enumerate(splits):
        recs = [records[0]] + [r for r in records[1:] if r["split"] == split]
        p = np.array([r["p"] for r in recs])
        t = np.array([r["time_per_step"] for r in recs])
        label = "even split (static)" if split == "even" else \
            f"dynamic, every {split.split()[1]} steps"
        axes[0].plot(p, t1 / t, f"C{i}", marker=markers[i % 5], label=label)
        axes[1].plot(p, [r["imbalance"] for r in recs], f"C{i}", marker=markers[i % 5],
                     label=label)
    axes[0].plot(p, p, "k--", lw=1, label="ideal")
    axes[0].set(xlabel="MPI processes $p$", ylabel="speedup vs. 1 process", xticks=p,
                title=f"Nx = {records[0]['Nx']}, {records[0]['n_domains']} domains")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    axes[1].set(xlabel="MPI processes $p$", ylabel="max busy / mean busy", xticks=p,
                ylim=(0.95, None), title="Load imbalance")

    dyn = [r for r in records if r.get("balancer")]
    if dyn:
        p_max = max(r["p"] for r in dyn)
        rec = min((r for r in dyn if r["p"] == p_max), key=lambda r: r["balancer"]["every"])
        t, bounds = P.bounds_steps(rec["balancer"]["history"], rec["t_hist"][-1])
        for k in range(1, p_max):  # inner bounds, the outer ones are 0 and n
            axes[2].step(t, bounds[:, k], where="post", color="C0", lw=1.5)
        axes[2].set(xlabel="$t$", ylabel="subdomain index", ylim=(0, rec["n_domains"]),
                    title=f"Process boundaries over time, p = {p_max}, every "
                          f"{rec['balancer']['every']} steps "
                          f"({rec['balancer']['n_moved']} moves)")
    else:
        axes[2].set_visible(False)
    for ax in axes[:2]:
        ax.legend(fontsize=8)
    print(f"Saved {P.save_fig(fig, f'bench_dynamic_{name}')}")


# Simple figures of the split experiment, one question each. Fixed colour per method
# in every figure, the static split is the grey baseline.
METHODS = {  # variant prefix -> (label, colour)
    "even": ("static split", "0.55"),
    "dynamic": ("Balancer (moves subdomains)", "C0"),
    "split": ("SplitBalancer (splits / merges)", "C2"),
    "shift": ("InterfaceBalancer (moves boundaries)", "C1"),
}
SIMPLE = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
          "axes.titlesize": 12, "legend.frameon": False}


def _method(variant: str) -> str | None:
    """'dynamic 50' -> 'dynamic'; diagnostic variants ('split 1/proc') -> None."""
    if "1/proc" in variant:
        return None
    return variant.split()[0]


def plot_split_gain(records: list[dict], name: str):
    """Gain of every balancer over the static split, grouped by p."""
    ps = sorted({r["p"] for r in records if r["p"] > 1})
    static = {r["p"]: r["time_per_step"] for r in records if r["split"] == "even"}
    methods = [m for m in ("dynamic", "split", "shift")
               if any(_method(r["split"]) == m for r in records)]
    width = 0.8 / len(methods)
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for j, m in enumerate(methods):
            label, col = METHODS[m]
            for i, p in enumerate(ps):
                rec = next((r for r in records if r["p"] == p
                            and _method(r["split"]) == m), None)
                x = i + (j - (len(methods) - 1) / 2) * width
                if rec is None:  # e.g. Balancer with one subdomain per process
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
        print(f"Saved {P.save_fig(fig, f'bench_split_{name}_gain')}")


def plot_split_imbalance(records: list[dict], name: str):
    """Imbalance of every update window over time at the largest p."""
    p = max(r["p"] for r in records)
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for m in ("even", "shift"):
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
        print(f"Saved {P.save_fig(fig, f'bench_split_{name}_imbalance')}")


def plot_split_boundaries(records: list[dict], name: str):
    """Process boundaries of the InterfaceBalancer over time, static ones dashed."""
    p = max(r["p"] for r in records)
    rec = next((r for r in records if r["p"] == p and _method(r["split"]) == "shift"),
               None)
    if rec is None:
        return
    Nx, layout, t_end = rec["Nx"], rec["balancer"]["layout"], rec["t_hist"][-1]
    times = [t for t, _, _ in layout] + [t_end]
    # x position of every process boundary after every change, [change][boundary]
    xb = np.array([np.cumsum(sizes)[np.array(b[1:-1], dtype=int) - 1] / Nx
                   for _, sizes, b in layout])
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for k in range(1, p):  # static boundaries
            ax.axhline(k / p, color=METHODS["even"][1], ls="--", lw=0.8)
        for j in range(xb.shape[1]):
            ax.stairs(xb[:, j], times, baseline=None, color=METHODS["shift"][1], lw=1.8)
        edges = np.concatenate([[0], xb[-1], [1]])
        for k in range(p):  # process labels at the right end
            ax.text(t_end * 1.01, (edges[k] + edges[k + 1]) / 2, f"P{k}", va="center",
                    fontsize=9, color="0.35")
        ax.plot([], [], color=METHODS["shift"][1], lw=1.8,
                label="InterfaceBalancer boundaries")
        ax.plot([], [], color=METHODS["even"][1], ls="--", lw=0.8,
                label="static boundaries")
        ax.set(xlabel="time $t$", ylabel="position $x$", xlim=(0, t_end), ylim=(0, 1))
        ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
        fig.tight_layout()
        print(f"Saved {P.save_fig(fig, f'bench_split_{name}_boundaries')}")


def plot_split(records: list[dict], name: str):
    """Three simple figures: gain, imbalance over time, process boundaries."""
    plot_split_gain(records, name)
    plot_split_imbalance(records, name)
    plot_split_boundaries(records, name)


PLOTS = {"balanced": plot_balanced, "dynamic": plot_dynamic, "split": plot_split}


def parser() -> argparse.ArgumentParser:
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("experiment", choices=[*EXPERIMENTS, "plot"])
    ps.add_argument("plot_experiment", nargs="?", choices=list(EXPERIMENTS),
                    help="for 'plot': which one")
    ps.add_argument("--Nx", type=int, default=512)
    ps.add_argument("--Nmu", type=int, default=64)
    ps.add_argument("--r", type=int, default=5, help="initial rank")
    ps.add_argument("--t_f", type=float, default=None, help="default max(1, eps)")
    ps.add_argument("--cfl", type=float, default=0.25)
    ps.add_argument("--tol", type=float, default=1e-7)
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--inflow", choices=list(INFLOWS), default="tanh")
    ps.add_argument("--repeat", type=int, default=1, help="take the fastest run")
    ps.add_argument("--ranks", type=int, nargs="+",
                    help="processes p, default 1, 2, 4, ... <= mpirun -n")
    ps.add_argument("--n_domains", type=int, help="total, default 2 * max p")
    ps.add_argument("--weights", choices=["measured", "model", "calibrated"],
                    default="measured",
                    help="balanced: busy time per subdomain of the 1-process run, "
                         "dynamic: since the last rebalance, "
                         "or the cost model (Nx + Nmu) r^2 + r^3, or the "
                         "calibrated cost model (costmodel.py)")
    ps.add_argument("--every", type=int, nargs="+", default=[50],
                    help="dynamic: rebalance every ... steps, one run per value")
    ps.add_argument("--min_gain", type=float, default=0.05,
                    help="dynamic: migrate only if the slowest process gets this "
                         "fraction faster (hysteresis against flip-flopping)")
    ps.add_argument("--eps", type=float, default=1.0,
                    help="mean free path, coeff = 1/eps (larger eps: higher ranks)")
    ps.add_argument("--conservative", action="store_true",
                    help="mu weights with sum 2 (C.conservative_mu)")
    ps.add_argument("--split_tol", type=float, default=0.1,
                    help="split: tolerated imbalance (SplitBalancer eps)")
    ps.add_argument("--min_size", type=int, default=16,
                    help="split: minimum grid points of a subdomain after a split")
    ps.add_argument("--merge_frac", type=float, default=0.25,
                    help="split: merge cheap pairs below this fraction of the mean")
    ps.add_argument("--max_domains", type=int, default=128)
    ps.add_argument("--damping", type=float, default=0.3,
                    help="shift: fraction of the computed row transfer per round")
    ps.add_argument("--shift_tol", type=float, default=0.05,
                    help="shift: tolerated imbalance, nothing moves below")
    ps.add_argument("--suffix", default="",
                    help="appended to all result file names (also for 'plot')")
    return ps


if __name__ == "__main__":
    args = parser().parse_args()
    args.t_f = args.t_f if args.t_f is not None else max(1.0, args.eps)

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
