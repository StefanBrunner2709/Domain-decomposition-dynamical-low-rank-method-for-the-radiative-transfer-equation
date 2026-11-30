"""
Calibrated cost model (src/d1x1/costmodel.py) vs. the plain model: how well do they
predict the measured time per step of a subdomain?

    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.costmodel        run and plot
    python -m DLR_rt.benchmarks.d1x1.costmodel plot                 only plot

Serial runs (one core, no MPI noise) with deliberately uneven subdomains, Nx from 32
to 512, in two mirrored layouts (so size and position are not the same thing), beam
and tanh inflow, eps = 1 and 5 (higher ranks). Every `window` steps the busy time and
the rank history of every subdomain give one sample (features, seconds per step), the
same samples a balancer collects at every rebalance. The first window is dropped
(warm-up).

Leave-one-run-out: fit on all other runs, predict the left-out run. Compared:
  plain       t = s ((Nx + Nmu) r^2 + r^3), one scale s (least squares). The
              balancers use only ratios of the plain model, the scale does not matter.
  calibrated  t = a + l Nx + b (Nx + Nmu) r^2 + c r^3 (CostModel, nnls)

Results: data/benchmarks/costmodel.json,
         plots/bench_costmodel_error.png, plots/bench_costmodel_parts.png
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.costmodel import CostModel, cost_features  # noqa: E402
from DLR_rt.src.d1x1.domains import PhaseTimer, block_step, setup_domains  # noqa: E402
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402
from DLR_rt.src.d1x1.rebalance_split import model_cost  # noqa: E402

LAYOUTS = {"up": [32, 64, 128, 256, 512, 32], "down": [32, 512, 256, 128, 64, 32]}
RUNS = [dict(inflow=i, eps=e, layout=lay) for i in ("beam", "tanh")
        for e in (1.0, 5.0) for lay in LAYOUTS]
COLORS = {"plain": "C0", "calibrated": "C1"}  # fixed per model in every panel
NAME = "costmodel"


def measure(inflow: str, eps: float, layout: str, Nmu: int = 128, tol: float = 1e-7,
            cfl: float = 0.25, window: int = 50, seed: int = 0) -> dict:
    """One serial run, a sample per subdomain and window (first window dropped)."""
    sizes = LAYOUTS[layout]
    Nx, n = sum(sizes), len(sizes)
    grids, lrs, rngs = setup_domains(Nx, Nmu, 5, n, seed, coeffs=[1.0 / eps] * n,
                                     sizes=sizes)
    C.conservative_mu(grids, lrs)
    dt = C.dt_of(Nx, cfl) if eps == 1.0 else C.dt_eps(Nx, cfl, eps)
    t_f = max(1.0, eps)
    timers = [PhaseTimer() for _ in lrs]
    hist = [[lr.r] for lr in lrs]
    busy0 = np.zeros(n)
    samples = []
    t, step = 0.0, 0
    while t < t_f - 1e-12:
        h = min(dt, t_f - t)
        block_step(lrs, grids, rngs, timers, t, h, tol, tol, INFLOWS[inflow])
        t += h
        step += 1
        for i, lr in enumerate(lrs):
            hist[i].append(lr.r)
        if step % window == 0:
            busy = np.array([sum(tm.times.values()) for tm in timers])
            if step > window:  # first window: warm-up
                for i, g in enumerate(grids):
                    r = np.array(hist[i][-window:], dtype=float)
                    samples.append(dict(
                        i=i, Nx=g.Nx, t=t, r=float(r.mean()),
                        features=cost_features(g.Nx, Nmu, r).tolist(),
                        plain=float(np.mean(model_cost(g.Nx, Nmu, r))),
                        t_step=float((busy[i] - busy0[i]) / window)))
            busy0 = busy
    return dict(inflow=inflow, eps=eps, layout=layout, sizes=sizes, Nmu=Nmu, tol=tol,
                steps=step, window=window, final_ranks=[lr.r for lr in lrs],
                samples=samples)


def fit_plain(samples) -> float:
    """
    Scale s of t = s * plain with the smallest relative errors, min sum (s p/y - 1)^2.

    The balancers only use ratios of the plain model, so it gets its best scale. An
    absolute least-squares scale would follow the few large subdomains and make the
    plain model look worse than it is.
    """
    q = np.array([s["plain"] / s["t_step"] for s in samples])
    return float(q.sum() / (q @ q))


def fit_calibrated(samples, Nmu: int) -> CostModel:
    cm = CostModel(Nmu, max_samples=10**7)
    cm.add([s["features"] for s in samples], [s["t_step"] for s in samples])
    cm.fit()
    assert cm.coef is not None, "calibrated fit failed"
    return cm


def evaluate(records: list[dict]) -> dict:
    """Leave-one-run-out predictions of both models, plus the fit on all runs."""
    Nmu = records[0]["Nmu"]
    pred = {"plain": [], "calibrated": []}
    for k, rec in enumerate(records):
        train = [s for j, r in enumerate(records) if j != k for s in r["samples"]]
        scale, cm = fit_plain(train), fit_calibrated(train, Nmu)
        X = np.array([s["features"] for s in rec["samples"]])
        pred["plain"].append((scale * np.array([s["plain"] for s in rec["samples"]]))
                             .tolist())
        pred["calibrated"].append((X @ cm.coef).tolist())
    everything = [s for r in records for s in r["samples"]]
    return dict(pred=pred, coef=fit_calibrated(everything, Nmu).coef.tolist(),
                scale=fit_plain(everything))


def errors(records, ev, model) -> np.ndarray:
    """Relative errors (prediction - measured) / measured of all samples."""
    y = np.concatenate([[s["t_step"] for s in r["samples"]] for r in records])
    p = np.concatenate(ev["pred"][model])
    return (p - y) / y


def report(records, ev):
    a, lin, b, c = ev["coef"]
    print(f"\ncalibrated fit on all runs: a = {a * 1e3:.3f} ms, l = {lin * 1e6:.3f} us/row,"
          f" b = {b * 1e9:.3f} ns, c = {c * 1e9:.3f} ns")
    print("leave-one-run-out, relative error |pred - meas| / meas:")
    print(f"{'model':>11} {'median':>8} {'p90':>8} {'max':>8} {'bias':>8}")
    for m in COLORS:
        e = errors(records, ev, m)
        print(f"{m:>11} {np.median(abs(e)) * 100:>7.1f}% "
              f"{np.percentile(abs(e), 90) * 100:>7.1f}% {abs(e).max() * 100:>7.1f}% "
              f"{np.median(e) * 100:>+7.1f}%")


SIMPLE = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
          "legend.frameon": False}


def plot(data: dict):
    """Two figures: prediction error and the parts of the cost, per subdomain size."""
    records, ev = data["records"], data["eval"]
    Nmu = records[0]["Nmu"]
    a, lin, b, c = ev["coef"]
    y = np.concatenate([[s["t_step"] for s in r["samples"]] for r in records]) * 1e3
    Nx_all = np.concatenate([[s["Nx"] for s in r["samples"]] for r in records])
    sizes = sorted(set(Nx_all))
    xs = np.arange(len(sizes))
    ticks = [str(n) for n in sizes]

    # 1) median relative error per subdomain size, both models (leave-one-run-out)
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for j, m in enumerate(COLORS):
            e = abs(errors(records, ev, m)) * 100
            med = [np.median(e[Nx_all == n]) for n in sizes]
            x = xs + (j - 0.5) * 0.38
            ax.bar(x, med, 0.36, color=COLORS[m], label=f"{m} model")
            for xi, v in zip(x, med):
                ax.text(xi, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(xs, ticks)
        ax.set(xlabel="grid points $N_x$ of the subdomain",
               ylabel="median relative error (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        print(f"Saved {P.save_fig(fig, f'bench_{NAME}_error')}")

    # 2) calibrated cost per subdomain size at its median rank, split into parts
    r_med = [np.median([s["r"] for rr in records for s in rr["samples"] if s["Nx"] == n])
             for n in sizes]
    parts = {"fixed cost $a$": [a] * len(sizes),
             "per row $l\\,N_x$": [lin * n for n in sizes],
             "rank part $b\\,(N_x+N_\\mu)\\,r^2 + c\\,r^3$":
                 [b * (n + Nmu) * r**2 + c * r**3 for n, r in zip(sizes, r_med)]}
    with plt.rc_context(SIMPLE):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bottom = np.zeros(len(sizes))
        for (key, vals), col in zip(parts.items(), ["0.35", "0.7", "C1"]):
            v = np.array(vals) * 1e3
            ax.bar(xs, v, 0.6, bottom=bottom, color=col, label=key,
                   edgecolor="white", linewidth=1)
            bottom += v
        meas = [np.median(y[Nx_all == n]) for n in sizes]
        ax.plot(xs, meas, "kD", ms=6, label="measured (median)")
        for xi, tot, m in zip(xs, bottom, meas):
            ax.text(xi, max(tot, m) + 0.05, f"{a * 1e3 / tot * 100:.0f}% fixed",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(xs, [f"{n}\n($r$ = {r:.0f})" for n, r in zip(sizes, r_med)])
        ax.set(xlabel="grid points $N_x$ of the subdomain (median rank)",
               ylabel="time per step (ms)",
               ylim=(0, 1.15 * max(bottom.max(), max(meas))))
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")
        fig.tight_layout()
        print(f"Saved {P.save_fig(fig, f'bench_{NAME}_parts')}")


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("action", nargs="?", choices=["run", "plot"], default="run")
    args = ps.parse_args()
    if args.action == "run":
        info = C.system_info()
        C.print_system_info(info)
        records = []
        for cfg in RUNS:
            rec = measure(**cfg)
            records.append(rec)
            print(f"{cfg['inflow']:5s} eps={cfg['eps']:g} {cfg['layout']:4s}: "
                  f"{rec['steps']} steps, {len(rec['samples'])} samples, "
                  f"final ranks {rec['final_ranks']}", flush=True)
        path = C.save_json(NAME, info, records=records)
        print(f"Saved {path}")
    data = C.load_json(NAME)
    data["eval"] = evaluate(data["records"])  # cheap, always from the samples
    report(data["records"], data["eval"])
    plot(data)
