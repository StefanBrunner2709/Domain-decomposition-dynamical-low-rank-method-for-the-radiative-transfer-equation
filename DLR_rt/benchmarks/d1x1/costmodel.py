"""
Cost of one time step of a subdomain: how well do the models fit the measured time?

One serial run per inflow (beam, tanh) on uneven subdomains. Every WINDOW steps each
subdomain gives one sample (Nx, rank history, seconds per step), as a balancer
collects them. Two models, each fitted to all samples of the run:

    complexity  t = s ((Nx + Nmu) r^2 + r^3)              leading-order operation count
                                                          of one step, one scale s
    calibrated  t = a + l Nx + b (Nx + Nmu) r^2 + c r^3   CostModel (nnls): plus the
                                                          fixed cost per subdomain and
                                                          the cost per grid point

One figure per inflow: on top f at t_f with the subdomains, below the measured time
and both fits over time for the smallest and the largest subdomain.

    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.costmodel        run and plot
    python -m DLR_rt.benchmarks.d1x1.costmodel plot                 only plot

Results: data/benchmarks/costmodel.json, costmodel_<inflow>_f.npy,
         plots/bench_costmodel_<inflow>.png
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.balancing.costmodel import (  # noqa: E402
    CostModel,
    cost_features,
    complexity_cost,
)
from DLR_rt.src.d1x1.domains import setup  # noqa: E402
from DLR_rt.src.d1x1.grid import subgrids  # noqa: E402
from DLR_rt.src.d1x1.inflow import INFLOWS  # noqa: E402
from DLR_rt.src.d1x1.solver import step  # noqa: E402

NAME = "costmodel"
SIZES = [256, 512, 1024, 256]  # uneven, so the fit sees the size dependence
NMU, TOL, CFL, T_F, WINDOW = 128, 1e-7, 0.25, 1.0, 50
INFLOW_NAMES = ["beam", "tanh"]
MODELS = {  # colour, legend label
    "complexity": ("C0", r"complexity $s\,((N_x + N_\mu)\,r^2 + r^3)$"),
    "calibrated": ("C1", r"calibrated $a + l N_x + b\,(N_x + N_\mu)\,r^2 + c\,r^3$"),
}


def measure(inflow: str) -> list[dict]:
    """
    One sample per subdomain and window, the first window is warm-up.
    Saves f at t_f as costmodel_<inflow>_f.npy for the plot.
    """
    subs = setup(sum(SIZES), NMU, 5, len(SIZES), sizes=SIZES)
    dt, t, k = C.dt_of(sum(SIZES), CFL), 0.0, 0
    busy0 = np.zeros(len(subs))
    samples = []
    while t < T_F:
        h = min(dt, T_F - t)
        step(subs, t, h, TOL, INFLOWS[inflow])
        t, k = t + h, k + 1
        if k % WINDOW == 0:
            busy = np.array([s.timer.total for s in subs])
            if k > WINDOW:
                samples += [dict(i=i, t=t, Nx=s.Nx, r=s.rank_hist[-WINDOW:],
                                 t_step=(busy[i] - busy0[i]) / WINDOW)
                            for i, s in enumerate(subs)]
            busy0 = busy
    np.save(C.DATA_DIR / f"{NAME}_{inflow}_f.npy",
            np.concatenate([s.lr.full() for s in subs]))
    return samples


def fit(samples) -> dict:
    """Seconds per step of every sample as predicted by each model."""
    y = np.array([s["t_step"] for s in samples])
    # complexity: the balancers only use ratios, so the scale with the smallest
    # relative errors, min sum (s w / y - 1)^2
    w = np.array([np.mean(complexity_cost(s["Nx"], NMU, s["r"])) for s in samples])
    q = w / y
    X = np.array([cost_features(s["Nx"], NMU, s["r"]) for s in samples])
    cm = CostModel(NMU, max_samples=len(y))
    cm.add(X, y)
    cm.fit()
    assert cm.coef is not None, "calibrated fit failed"
    return dict(complexity=w * q.sum() / (q @ q), calibrated=X @ cm.coef,
                coef=cm.coef)


def report(inflow: str, samples, pred):
    y = np.array([s["t_step"] for s in samples])
    a, lin, b, c = pred["coef"]
    print(f"\n{inflow}, calibrated: a = {a * 1e3:.3f} ms, l = {lin * 1e6:.3f} us/row, "
          f"b = {b * 1e9:.3f} ns, c = {c * 1e9:.3f} ns")
    for m in MODELS:
        e = abs(pred[m] - y) / y * 100
        print(f"{m:>11}: median error {np.median(e):5.1f} %, max {e.max():5.1f} %")


def plot_domains(ax, f: np.ndarray):
    """f at t_f over (x, mu), the subdomains separated by white lines."""
    grids = subgrids(sum(SIZES), NMU, len(SIZES), sizes=SIZES)
    im = ax.imshow(f.T, extent=[0, 1, -1, 1], origin="lower", aspect="auto")
    for a, b in zip(grids, grids[1:]):
        ax.axvline(0.5 * (a.X[-1] + b.X[0]), color="w", lw=1.5)
    top = ax.secondary_xaxis("top")  # subdomain labels above the image
    top.set_xticks([0.5 * (g.X[0] + g.X[-1]) for g in grids],
                   [f"{i}: $N_x = {g.Nx}$" for i, g in enumerate(grids)])
    top.tick_params(length=0)
    ax.set(xlabel="$x$", ylabel=r"$\mu$")
    ax.figure.colorbar(im, ax=ax, label=f"$f$ at $t = {T_F:g}$")


def plot(inflow: str, samples, f: np.ndarray):
    pred = fit(samples)
    report(inflow, samples, pred)
    fig = plt.figure(figsize=(10, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])
    plot_domains(fig.add_subplot(gs[0, :]), f)
    for col, i in enumerate((SIZES.index(min(SIZES)), SIZES.index(max(SIZES)))):
        ax = fig.add_subplot(gs[1, col])
        sel = [k for k, s in enumerate(samples) if s["i"] == i]
        t = [samples[k]["t"] for k in sel]
        ax.plot(t, [samples[k]["t_step"] * 1e3 for k in sel], "k.", label="measured")
        for m, (color, label) in MODELS.items():
            ax.plot(t, pred[m][sel] * 1e3, color=color, lw=2, label=label)
        ax.set(xlabel="$t$", ylabel="time per step (ms)", ylim=(0, None),
               title=f"subdomain {i}, $N_x = {SIZES[i]}$")
        if col == 0:
            ax.legend()
    fig.tight_layout()
    print(f"Saved {P.save_fig(fig, f'bench_{NAME}_{inflow}')}")


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("action", nargs="?", choices=["run", "plot"], default="run")
    if ps.parse_args().action == "run":
        info = C.system_info()
        C.print_system_info(info)
        runs = {inflow: measure(inflow) for inflow in INFLOW_NAMES}
        print(f"Saved {C.save_json(NAME, info, runs=runs)}")
    for inflow, samples in C.load_json(NAME)["runs"].items():
        plot(inflow, samples, np.load(C.DATA_DIR / f"{NAME}_{inflow}_f.npy"))
