"""
Shared plots for the 1x1d domain decomposition, saved as PNG in plots/.

Wording in all plot labels: "rank" only means the low rank r of a subdomain.
An MPI rank is called a "process" (P0, P1, ...), so the two never get mixed up.
The plots that only one benchmark needs are in that benchmark.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, Normalize
from matplotlib.ticker import MaxNLocator

from DLR_rt.paths import output_root
from DLR_rt.src.d1x1.domains import RunResult

# Only the path; the folder is created when the first figure is saved
PLOTS_DIR = output_root() / "plots"
FLOOR = 1e-17  # errors of exactly 0 are drawn at this value on log scales
# Fixed colour per phase, so a phase has the same colour in every plot
PHASES = ["PSI", "add_basis", "drop_basis", "F_b", "exchange"]


def save_fig(fig, name: str, dpi: int = 200) -> Path:
    """Save as plots/<name>.png and close the figure."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


### Helpers

def interfaces(res: RunResult) -> list[float]:
    """x positions of the interfaces between neighbouring subdomains."""
    return [0.5 * (a.X[-1] + b.X[0]) for a, b in zip(res.grids, res.grids[1:])]


def proc_blocks(res: RunResult) -> list[int]:
    """Subdomain indices where the block of a new process starts (without 0)."""
    return [i for i in range(1, len(res.owner)) if res.owner[i] != res.owner[i - 1]]


def rank_matrix(res: RunResult, times) -> tuple[np.ndarray, np.ndarray]:
    """Low ranks at the time steps closest to times, shape [n_times, n_domains]."""
    time = np.asarray(res.time)
    idx = [int(np.argmin(np.abs(time - t))) for t in times]
    return time[idx], np.array(res.rank_hist)[:, idx].T


def owner_matrix(history, t, n_domains: int) -> np.ndarray:
    """
    Owner process of every subdomain at the times t, shape [time][domain].

    history: the balancer's history, [(t, bounds)] after every change, starts at t = 0.
    """
    t_change = np.array([h[0] for h in history])
    idx = np.searchsorted(t_change, t, side="right") - 1
    domains = np.arange(n_domains)
    return np.array([np.searchsorted(history[i][1], domains, side="right") - 1
                     for i in idx])


def bounds_steps(history, t_end: float):
    """Times and bounds [time][process boundary] for a step plot of the history."""
    t = [h[0] for h in history] + [t_end]
    bounds = np.array([h[1] for h in history] + [history[-1][1]])
    return t, bounds


### Plots into a given axis

def plot_solution(ax, res: RunResult, f=None, title: str | None = None):
    """f over (x, mu) with dashed lines at the interfaces, default f at t_f."""
    f = res.f() if f is None else f
    g0, g1 = res.grids[0], res.grids[-1]
    im = ax.imshow(f.T, extent=[g0.X[0], g1.X[-1], g0.MU[0], g0.MU[-1]],
                   origin="lower", aspect="auto")
    for x in interfaces(res):
        ax.axvline(x, color="w", ls="--", lw=0.8, alpha=0.6)
    ax.set(xlabel="$x$", ylabel=r"$\mu$",
           title=title or f"$f$ at $t={res.time[-1]:.3f}$")
    ax.figure.colorbar(im, ax=ax)
    return im


def plot_rank_history(ax, res: RunResult, max_legend: int = 8):
    """Low rank of every subdomain over time, like plot (a) in Stefan's paper, Fig. 6."""
    n = res.n_domains
    if n <= max_legend:
        colors = [f"C{i}" for i in range(n)]
    else:
        # Too many subdomains for a legend, colour by position instead
        cmap, norm = plt.cm.viridis, Normalize(0, n - 1)
        colors = cmap(norm(np.arange(n)))

    for i, (hist, c) in enumerate(zip(res.rank_hist, colors)):
        ax.step(res.time, hist, where="post", color=c, lw=1.2, label=f"domain {i}")
    ax.set(xlabel="$t$", ylabel="low rank $r(t)$", xlim=(res.time[0], res.time[-1]),
           title="Low rank $r$ per subdomain")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if n <= max_legend:
        ax.legend(fontsize=8)
    else:
        ax.figure.colorbar(ScalarMappable(norm, cmap), ax=ax, label="subdomain")


def plot_rank_snapshots(ax, res: RunResult, times, annotate: bool | None = None):
    """
    Low rank of every subdomain at several times, like plot (b) in Stefan's paper.

    x: subdomain, y: time. Vertical lines separate the blocks of the processes,
    so the load of each process can be read off directly.
    """
    t_snap, R = rank_matrix(res, times)
    n_t, n = R.shape
    # One colour per integer rank
    norm = BoundaryNorm(np.arange(R.min(), R.max() + 2) - 0.5, plt.cm.viridis.N)
    im = ax.imshow(R, origin="lower", aspect="auto", cmap="viridis", norm=norm)
    if annotate is None:
        annotate = n <= 24 and n_t <= 16
    if annotate:
        # Dark text on the light end of viridis, white on the dark end
        mid = 0.5 * (R.min() + R.max())
        for (k, i), r in np.ndenumerate(R):
            ax.text(i, k, str(r), ha="center", va="center", fontsize=8,
                    color="k" if r > mid else "w")
    blocks = proc_blocks(res)
    for i in blocks:
        ax.axvline(i - 0.5, color="w", lw=2)
    if res.owner:
        # Processes on top, at the centre of their block
        starts, stops = [0] + blocks, blocks + [n]
        top = ax.secondary_xaxis("top")
        top.set_xticks([(a + b - 1) / 2 for a, b in zip(starts, stops)],
                       [f"P{p}" for p in range(len(starts))])
        top.tick_params(length=0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n_t), [f"{t:.2f}" for t in t_snap])
    ax.set(xlabel="subdomain", ylabel="$t$")
    cbar = ax.figure.colorbar(im, ax=ax, label="low rank $r$")
    cbar.set_ticks(np.arange(R.min(), R.max() + 1))


def plot_timings_per_proc(ax, res: RunResult):
    """Measured time per phase, stacked per process."""
    per_proc = res.timings_per_proc()
    x = np.arange(len(per_proc))
    bottom = np.zeros(len(per_proc))
    for phase in PHASES:
        values = np.array([tim.get(phase, 0.0) for tim in per_proc])
        if not values.any():
            continue
        ax.bar(x, values, bottom=bottom, width=0.6, label=phase,
               color=f"C{PHASES.index(phase)}", edgecolor="w", linewidth=1)
        bottom += values
    ax.set_xticks(x, [f"P{p}" for p in x])
    ax.set(xlabel="process", ylabel="time (s)", title="Measured time per process")
    ax.legend(fontsize=8)


def plot_error_over_time(ax, t, curves: dict, floor: float = FLOOR):
    """Several error curves on a log scale, exact zeros are drawn at floor."""
    for label, err in curves.items():
        ax.semilogy(t, np.maximum(err, floor), label=label)
    if any(np.any(np.asarray(err) == 0) for err in curves.values()):
        ax.axhline(floor, color="k", lw=0.5, ls=":")
        ax.text(t[-1], floor, "0 (bit-identical)", ha="right", va="bottom", fontsize=8)
    ax.set(xlabel="$t$", ylabel=r"relative $L^2$ error")
    ax.legend(fontsize=8)


### Whole figures

def plot_reassignment(res: RunResult, max_points: int = 400):
    """
    Reassignment of the subdomains to the processes by the ReassignBalancer.

    (a) Owner of every subdomain over time, one colour per process.
    (b) Low rank r of every subdomain over time, with the process boundaries on
        top: the boundaries should follow the expensive (high r) subdomains.
    (c) Imbalance max / mean of the summed r per process, static start split vs.
        the dynamic split (from the ranks r, not measured time).
    """
    bal = res.balance
    history = [(float(t), list(b)) for t, b in bal["history"]]
    p, n = len(history[0][1]) - 1, res.n_domains
    time = np.array(res.time)
    every = max(1, len(time) // max_points)
    t = time[::every]
    R = np.array(res.rank_hist)[:, ::every].T  # [time][domain]
    O = owner_matrix(history, t, n)
    O_static = owner_matrix(history[:1], t, n)
    t_steps, bounds = bounds_steps(history, time[-1])
    t_change = [h[0] for h in history[1:]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    # Edges for pcolormesh: time between the samples, subdomains at k - 0.5
    t_edges = np.append(t, time[-1])
    d_edges = np.arange(n + 1) - 0.5

    # (a) Owner map, qualitative colours, neighbouring processes clearly different
    cmap = plt.get_cmap("tab20" if p > 10 else "tab10", p)
    im = axes[0].pcolormesh(t_edges, d_edges, O.T, cmap=cmap, shading="flat",
                            norm=BoundaryNorm(np.arange(p + 1) - 0.5, p))
    cbar = fig.colorbar(im, ax=axes[0], label="process")
    cbar.set_ticks(range(p), labels=[f"P{k}" for k in range(p)])
    for tc in t_change:  # times where the split changed
        axes[0].axvline(tc, color="k", lw=0.6, ls=":", alpha=0.6)
    axes[0].set(xlabel="$t$", ylabel="subdomain",
                title=f"(a) Owner of each subdomain "
                      f"({bal['n_changes']} changes, {bal['n_moved']} moves)")

    # (b) Low rank r with the process boundaries
    r_bounds = np.arange(R.min(), R.max() + 2) - 0.5
    im = axes[1].pcolormesh(t_edges, d_edges, R.T, cmap="viridis", shading="flat",
                            norm=BoundaryNorm(r_bounds, plt.cm.viridis.N))
    fig.colorbar(im, ax=axes[1], label="low rank $r$")
    for k in range(1, p):
        axes[1].step(t_steps, bounds[:, k] - 0.5, where="post", color="w", lw=1.5)
    axes[1].set(xlabel="$t$", ylabel="subdomain",
                title="(b) Low rank $r$ and process boundaries (white)")
    for ax in axes[:2]:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # (c) Imbalance of the summed r per process, static vs. dynamic
    # Dynamic first, the static dashed line on top stays visible where they agree
    for i, (owner, label, style) in enumerate(
            [(O, f"dynamic, every {bal['every']} steps", "-"),
             (O_static, "static (start split)", "--")]):
        load = np.array([[R[k, owner[k] == q].sum() for q in range(p)]
                         for k in range(len(t))])
        axes[2].plot(t, load.max(axis=1) / load.mean(axis=1), f"C{1 - i}", ls=style,
                     lw=2, label=label)
    axes[2].axhline(1.0, color="k", ls=":", lw=1)
    axes[2].set(xlabel="$t$", ylabel="max / mean of the summed $r$ per process",
                ylim=(0.95, None), title="(c) Load imbalance over time")
    axes[2].legend(fontsize=9)

    fig.suptitle(f"Dynamic load balancing: {n} subdomains on {p} processes, "
                 f"Nx = {sum(g.Nx for g in res.grids)}, measured weights")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # Demo with the serial version, the process blocks are only drawn for MPI results
    from DLR_rt.src.d1x1.domains import integrate_serial, setup_domains
    from DLR_rt.src.d1x1.inflow import beam

    grids, lrs, rngs = setup_domains(Nx=256, Nmu=64, r=5, n_domains=8, seed=0)
    res = integrate_serial(lrs, grids, rngs, t_f=0.5, dt=1e-3, tol_sing_val=1e-5,
                           drop_tol=1e-5, inflow=beam)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plot_solution(axes[0], res)
    plot_rank_history(axes[1], res)
    plot_rank_snapshots(axes[2], res, times=np.linspace(0, 0.5, 6))
    print(f"Saved {save_fig(fig, 'demo_plotting')}")
