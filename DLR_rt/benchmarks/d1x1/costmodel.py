"""
Cost of one time step of a subdomain: how well do the models fit the measured time?

One serial run (beam inflow, uneven subdomains). Every WINDOW steps each subdomain
gives one sample (Nx, rank history, seconds per step), as a balancer collects them.
Three models, each fitted to all samples of the run:

    weights     t = s ((Nx + Nmu) r^2 + r^3)              rank, no fixed cost
    linear      t = a + l Nx                              fixed cost, no rank
    calibrated  t = a + l Nx + b (Nx + Nmu) r^2 + c r^3   CostModel (nnls)

The figure shows the measured time and the three fits over time for the smallest
and the largest subdomain.

    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.costmodel        run and plot
    python -m DLR_rt.benchmarks.d1x1.costmodel plot                 only plot

Results: data/benchmarks/costmodel.json, plots/bench_costmodel.png
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.balancing.costmodel import (  # noqa: E402
    CostModel,
    cost_features,
    plain_cost,
)
from DLR_rt.src.d1x1.domains import setup  # noqa: E402
from DLR_rt.src.d1x1.inflow import beam  # noqa: E402
from DLR_rt.src.d1x1.solver import step  # noqa: E402

NAME = "costmodel"
SIZES = [32, 64, 128, 256, 512, 32]  # uneven, so the fit sees the size dependence
NMU, TOL, CFL, T_F, WINDOW = 128, 1e-7, 0.25, 1.0, 50
MODELS = {"weights": "C0", "linear": "C2", "calibrated": "C1"}


def measure() -> list[dict]:
    """One sample per subdomain and window, the first window is warm-up."""
    subs = setup(sum(SIZES), NMU, 5, len(SIZES), sizes=SIZES)
    dt, t, k = C.dt_of(sum(SIZES), CFL), 0.0, 0
    busy0 = np.zeros(len(subs))
    samples = []
    while t < T_F:
        h = min(dt, T_F - t)
        step(subs, t, h, TOL, beam)
        t, k = t + h, k + 1
        if k % WINDOW == 0:
            busy = np.array([s.timer.total for s in subs])
            if k > WINDOW:
                samples += [dict(i=i, t=t, Nx=s.Nx, r=s.rank_hist[-WINDOW:],
                                 t_step=(busy[i] - busy0[i]) / WINDOW)
                            for i, s in enumerate(subs)]
            busy0 = busy
    return samples


def fit(samples) -> dict:
    """Seconds per step of every sample as predicted by each model."""
    Nx = np.array([s["Nx"] for s in samples], dtype=float)
    y = np.array([s["t_step"] for s in samples])
    # weights: the balancers only use ratios, so the scale with the smallest
    # relative errors, min sum (s w / y - 1)^2
    w = np.array([np.mean(plain_cost(s["Nx"], NMU, s["r"])) for s in samples])
    q = w / y
    X = np.array([cost_features(s["Nx"], NMU, s["r"]) for s in samples])
    cm = CostModel(NMU, max_samples=len(y))
    cm.add(X, y)
    cm.fit()
    assert cm.coef is not None, "calibrated fit failed"
    return dict(weights=w * q.sum() / (q @ q),
                linear=np.polyval(np.polyfit(Nx, y, 1), Nx),
                calibrated=X @ cm.coef, coef=cm.coef)


def report(samples, pred):
    y = np.array([s["t_step"] for s in samples])
    a, lin, b, c = pred["coef"]
    print(f"calibrated: a = {a * 1e3:.3f} ms, l = {lin * 1e6:.3f} us/row, "
          f"b = {b * 1e9:.3f} ns, c = {c * 1e9:.3f} ns")
    for m in MODELS:
        e = abs(pred[m] - y) / y * 100
        print(f"{m:>11}: median error {np.median(e):5.1f} %, max {e.max():5.1f} %")


def plot(samples):
    pred = fit(samples)
    report(samples, pred)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, i in zip(axes, (SIZES.index(min(SIZES)), SIZES.index(max(SIZES)))):
        sel = [k for k, s in enumerate(samples) if s["i"] == i]
        t = [samples[k]["t"] for k in sel]
        ax.plot(t, [samples[k]["t_step"] * 1e3 for k in sel], "k.", label="measured")
        for m, color in MODELS.items():
            ax.plot(t, pred[m][sel] * 1e3, color=color, lw=2, label=m)
        ax.set(xlabel="$t$", ylabel="time per step (ms)", ylim=(0, None),
               title=f"subdomain {i}, $N_x = {SIZES[i]}$")
    axes[0].legend()
    fig.tight_layout()
    print(f"Saved {P.save_fig(fig, f'bench_{NAME}')}")


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("action", nargs="?", choices=["run", "plot"], default="run")
    if ps.parse_args().action == "run":
        info = C.system_info()
        C.print_system_info(info)
        print(f"Saved {C.save_json(NAME, info, samples=measure())}")
    plot(C.load_json(NAME)["samples"])
