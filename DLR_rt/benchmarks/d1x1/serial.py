"""
Serial benchmarks of the 1x1d DLR solver on one core.

    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.serial nx
    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.serial nmu
    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.serial tol
    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.serial domains
    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.serial memory
    python -m DLR_rt.benchmarks.d1x1.serial plot nx         (only plot)
    python -m DLR_rt.benchmarks.d1x1.serial plot combined   (nx time | memory)

nx, nmu: cost per step against the grid size, fit a + b N (fixed + linear part).
tol:     cost per step against the low rank, set by the tolerance.
domains: serial domain decomposition, cost per additional subdomain.
memory:  full f vs. low-rank storage and the peak memory of a run (tracemalloc).
eps:     rank against eps = mean free path (coeff = 1/eps), beam and tanh inflow.
         Not a timing benchmark, dt and t_f depend on eps (see measure_eps).
dd:      error of the domain decomposition against one domain (rel. L2), against
         the number of subdomains, the tolerance and the time step. Not a timing
         benchmark either.

Pin to a core outside the MPI range (mpirun binds rank i to core i), one run at a time.
Results: data/benchmarks/serial_<experiment>.json,
         plots/benchmark_serial/serial_<experiment>.png
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402
import tracemalloc  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402

BYTES = 8  # float64
MIB = 2**20

EXPERIMENTS = {
    "nx": [dict(Nx=Nx, Nmu=128) for Nx in [128, 256, 512, 1024, 2048, 4096]],
    "nmu": [dict(Nx=512, Nmu=Nmu) for Nmu in [32, 64, 128, 256, 512, 1024]],
    "tol": [dict(Nx=512, Nmu=256, tol=tol)
            for tol in [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]],
    "domains": [dict(Nx=2048, Nmu=128, n_domains=n) for n in [1, 2, 4, 8, 16, 32]],
    # Nx = Nmu: the full f grows like N^2, the low-rank storage like N
    "memory": [dict(Nx=N, Nmu=N, repeat=1, trace_memory=True)
               for N in [256, 512, 1024, 2048, 4096]],
    # Rank against eps = mean free path (coeff = 1/eps), not a timing benchmark
    "eps": [dict(eps=e, inflow=inflow) for inflow in ["beam", "tanh"]
            for e in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]],
    # tol and dt with 4 subdomains; dt also at tol 1e-8, where the rank truncation
    # is negligible and the coupling error remains
    "dd": [dict(sweep="n", n_domains=n) for n in [2, 4, 8, 16]]
    + [dict(sweep="tol", tol=tol) for tol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]]
    + [dict(sweep="dt", cfl=cfl, tol=tol) for tol in [1e-5, 1e-8]
       for cfl in [0.4, 0.2, 0.1, 0.05]],
}
DD = dict(Nx=256, Nmu=64, r=5, t_f=0.5, cfl=0.25, tol=1e-5)  # the dd case


def measure(Nx, Nmu, n_domains=1, tol=1e-5, t_f=0.2, cfl=0.25, r0=5, seed=0,
            repeat=5, trace_memory=False) -> dict:
    """One configuration: warm-up, `repeat` timed runs, optional memory run."""
    case = dict(Nmu=Nmu, r=r0, t_f=t_f, cfl=cfl, tol=tol, seed=seed)
    best = C.run_serial(Nx, n_domains, **case, repeat=repeat)
    steps = len(best.time) - 1
    per_step = np.array(best.extra["runtimes"]) / steps
    ranks = np.array(best.rank_hist)  # [domain][step]

    # Time per step and phase, summed over the subdomains
    phases = {}
    for tim in best.timings:
        for k, s in tim.items():
            phases[k] = phases.get(k, 0.0) + s / steps

    # Storage at the largest rank of each subdomain: U (Nx r), S (r r), V (Nmu r)
    r_max = ranks.max(axis=1)
    mem_lr = sum((g.Nx * r + r * r + Nmu * r) * BYTES
                 for g, r in zip(best.grids, r_max))

    rec = dict(
        Nx=Nx, Nmu=Nmu, n_domains=n_domains, tol=tol, t_f=t_f, steps=steps,
        repeat=repeat,
        t_step_min=float(per_step.min()),
        t_step_median=float(np.median(per_step)),
        t_step_all=per_step.tolist(),
        phases=phases,
        rank_mean=float(ranks.mean()),
        rank_max=int(ranks.max()),
        rank_final=ranks[:, -1].tolist(),
        mem_lowrank=int(mem_lr),
        mem_full=Nx * Nmu * BYTES,
    )

    if trace_memory:
        # Own run, tracemalloc makes the code much slower. It sees the numpy
        # arrays, not the temporaries inside the numba kernels.
        tracemalloc.start()
        C.run_serial(Nx, n_domains, **case, warmup=False)
        rec["mem_end"], rec["mem_peak"] = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return rec


def measure_eps(eps, inflow, Nx=256, Nmu=128, tol=1e-6, cfl=0.25, r0=5, seed=0,
                T_par=0.5, T_kin=1.0, n_snap=40) -> dict:
    """
    One run with coeff = 1/eps: speed 1/eps, scattering rate 1/eps^2, mean free
    path eps (domain length 1), optical thickness 1/eps.

    t_f = max(T_par, T_kin eps): at least T_par in the parabolic time of the diffusion
    limit rho_t = rho_xx / 3 (independent of eps), and for large eps long enough that
    a particle crosses the domain T_kin times at speed 1/eps.
    dt from C.dt_eps (transport CFL and RK4 limit of the scattering).

    The rank is measured independent of the min_rank floor of drop_basis: rank_eff
    is the drop_basis criterion on the singular values of f (= those of S).

    Needs the mu weights 2/Nmu of the grid: with 2/(Nmu - 1) f would grow like
    exp(t / (eps^2 (Nmu - 1))), e.g. a factor 1e13 at eps = 0.01.
    """
    t_f = max(T_par, T_kin * eps)
    dt = C.dt_eps(Nx, cfl, eps)
    n_steps = int(np.ceil(t_f / dt))
    res = C.run_serial(Nx, 1, Nmu=Nmu, r=r0, t_f=t_f, cfl=cfl, tol=tol, seed=seed,
                       inflow=inflow, coeffs=[1.0 / eps], dt=dt, warmup=False,
                       snap_every=max(1, n_steps // n_snap))
    g, lr = res.grids[0], res.lrs[0]
    threshold = C.drop_threshold(g.Nx, g.Nmu, g.dx, g.dmu, tol)
    steps = len(res.time) - 1
    ranks = np.array(res.rank_hist[0])

    sig_snap = [C.singular_values(f, g.dx, g.dmu) for f in res.snap_f]
    rank_eff_hist = [C.eff_rank(s, threshold) for s in sig_snap]
    sigma = np.linalg.svd(lr.S, compute_uv=False)

    # Distance to the isotropic part (mean over mu), O(eps) in the diffusion limit
    f = lr.full()
    f_iso = f.mean(axis=1, keepdims=True)
    anisotropy = float(np.linalg.norm(f - f_iso) / np.linalg.norm(f))

    return dict(
        eps=eps, inflow=inflow, Nx=Nx, Nmu=Nmu, dx=g.dx, tol=tol, cfl=cfl, r0=r0,
        t_f=t_f, dt=dt, steps=steps, runtime=res.runtime,
        t_step=res.runtime / steps,
        # inflow <= 1: a larger f means the run blew up
        finite=bool(np.isfinite(f).all() and np.abs(f).max() < 1.5),
        rank_final=int(ranks[-1]), rank_max=int(ranks.max()),
        rank_eff_final=C.eff_rank(sigma, threshold), rank_eff_max=max(rank_eff_hist),
        sigma_final=sigma.tolist(), threshold=threshold,
        snap_t=list(res.snap_t), rank_eff_hist=rank_eff_hist,
        rank_hist_snap=[int(ranks[round(t / dt)]) if round(t / dt) < len(ranks)
                        else int(ranks[-1]) for t in res.snap_t],
        anisotropy=anisotropy, f_max=float(np.abs(f).max()),
    )


def measure_dd(sweep: str, n_domains: int = 4, **change) -> dict:
    """Rel. L2 error of n subdomains against one domain, over time and at t_f."""
    case = {**DD, **change}
    Nx = case.pop("Nx")
    one, dd = (C.run_serial(Nx, n, **case, warmup=False, snap_every=10)
               for n in (1, n_domains))
    err = [float(np.linalg.norm(a - b) / np.linalg.norm(b)) if b.any() else None
           for a, b in zip(dd.snap_f, one.snap_f)]  # f(0) = 0
    return dict(sweep=sweep, Nx=Nx, n_domains=n_domains, **case,
                dt=C.dt_of(Nx, case["cfl"]), rel_l2=err[-1], t=list(dd.snap_t),
                rel_l2_t=err, rank_max=int(np.max(dd.rank_hist)))


def run(name: str):
    info = C.system_info()
    C.print_system_info(info)
    records = []
    for cfg in EXPERIMENTS[name]:
        if name == "eps":
            rec = measure_eps(**cfg)
            print(f"{rec['inflow']:5s} eps={rec['eps']:5.2f}  t_f={rec['t_f']:4.2f} "
                  f"dt={rec['dt']:.2e} steps={rec['steps']:6d}  "
                  f"rank_eff final/max {rec['rank_eff_final']:2d}/{rec['rank_eff_max']:2d}"
                  f"  lr.r max {rec['rank_max']:2d}  aniso {rec['anisotropy']:.2e}  "
                  f"{rec['runtime']:6.1f} s" + ("" if rec["finite"] else "  UNSTABLE"))
        elif name == "dd":
            rec = measure_dd(**cfg)
            print(f"{rec['sweep']:4s} n={rec['n_domains']:3d} tol={rec['tol']:.0e} "
                  f"dt={rec['dt']:.1e}  rel L2 = {rec['rel_l2']:.2e}")
        else:
            rec = measure(**cfg)
            print(f"Nx={rec['Nx']:5d} Nmu={rec['Nmu']:5d} dom={rec['n_domains']:3d} "
                  f"tol={rec['tol']:.0e}  {rec['t_step_min'] * 1e3:8.3f} ms/step "
                  f"(median {rec['t_step_median'] * 1e3:.3f})  "
                  f"r_mean={rec['rank_mean']:.1f}")
        records.append(rec)
        path = C.save_json(f"serial_{name}", info, records=records)  # after every one
    print(f"Saved {path}")
    plot(name)


### Plots

def save(fig, name: str):
    """plots/benchmark_serial/<name>.png"""
    out = P.PLOTS_DIR / "benchmark_serial"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"Saved {out / f'{name}.png'}")


def data_xticks(ax, x, labels=None):
    """Ticks at the measured sizes with plain labels, no overlapping minor labels."""
    ax.set_xticks(x)
    ax.set_xticklabels(labels or [str(v) for v in x])
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_times(ax, x, records):
    """Fastest of the repeats as point, in ms."""
    t = np.array([r["t_step_min"] for r in records]) * 1e3
    repeats = sorted({r["repeat"] for r in records})
    n_rep = "/".join(str(k) for k in repeats)  # normally one value, e.g. "5"
    ax.plot(x, t, "o", label=f"measured, fastest of {n_rep} repeats")
    return t


def linear_fit(ax, x, t, var: str, unit_b: str, scale_b: float = 1.0):
    """
    Fit t = a + b x and draw it: a is the fixed cost per step, b the cost per unit x.

    A power law on log-log axes would mix both parts into a meaningless slope.
    """
    if len(x) < 3:  # e.g. an interrupted run, a fit would be meaningless
        return None, None
    b, a = np.polyfit(np.asarray(x, float), t, 1)
    xx = np.linspace(0, 1.05 * max(x), 200)
    ax.plot(xx, a + b * xx, "k--", lw=1,
            label=f"fit $a + b\\,{var}$: $a$ = {a:.2f} ms, $b$ = {b * scale_b:.2f} {unit_b}")
    return a, b


def phase_bars(ax, records, ticklabels, xlabel):
    """Time per step and phase in ms, stacked (absolute, so the growth is visible)."""
    pos = np.arange(len(records))
    bottom = np.zeros(len(records))
    for ph in records[0]["phases"]:
        v = np.array([r["phases"][ph] for r in records]) * 1e3
        ax.bar(pos, v, bottom=bottom, label=ph)
        bottom += v
    ax.set(xticks=pos, xticklabels=ticklabels, xlabel=xlabel,
           ylabel="time per step (ms)", title="Time per phase")


def plot_eps():
    """Left: rank against eps. Right: rank over time of the beam, one line per eps."""
    records = C.load_json("serial_eps")["records"]
    inflows = list(dict.fromkeys(r["inflow"] for r in records))
    by = {inf: sorted((r for r in records if r["inflow"] == inf),
                      key=lambda r: r["eps"]) for inf in inflows}
    r0 = records[0]
    beam = by.get("beam", by[inflows[0]])
    # Single hue for eps: light = small eps (diffusive), dark = large eps (kinetic)
    cmap = plt.get_cmap("Blues")
    shade = [cmap(0.35 + 0.65 * i / max(1, len(beam) - 1)) for i in range(len(beam))]

    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

        for k, inf in enumerate(inflows):
            ax1.semilogx([r["eps"] for r in by[inf]], [r["rank_max"] for r in by[inf]],
                         "o-", color=f"C{k}", label=f"{inf} inflow")
        ax1.set(xlabel=r"$\varepsilon$ (mean free path)", ylabel="max rank",
                ylim=(0, None), title=r"Rank vs $\varepsilon$")

        for r, c in zip(beam, shade):
            ax2.plot(np.array(r["snap_t"]) / r["t_f"], r["rank_hist_snap"], "-",
                     color=c, lw=2, label=rf"$\varepsilon$ = {r['eps']:g}")
        ax2.set(xlabel="$t / t_f$", ylabel="rank", ylim=(0, None),
                title=f"Rank over time, {beam[0]['inflow']} inflow")

        ax1.legend()
        ax2.legend(fontsize=9, ncol=2)
        for ax in (ax1, ax2):
            ax.grid(True, which="both", alpha=0.3)
        fig.suptitle(rf"Rank vs mean free path $\varepsilon$ ($N_x$ = {r0['Nx']}, "
                     rf"$N_\mu$ = {r0['Nmu']}, tol {r0['tol']:.0e}, "
                     rf"$t_f = \max(0.5, \varepsilon)$)")
        fig.tight_layout()
        save(fig, "serial_eps")


def plot_dd():
    """DD error vs. n and over time; vs. the tolerance and the time step."""
    records = C.load_json("serial_dd")["records"]
    by = lambda sweep: [r for r in records if r["sweep"] == sweep]  # noqa: E731
    ylabel = "rel. $L^2$ error vs. 1 domain"
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        n = [r["n_domains"] for r in by("n")]
        ax1.loglog(n, [r["rel_l2"] for r in by("n")], "o-")
        ax1.set_xscale("log", base=2)
        data_xticks(ax1, n)
        ax1.set(xlabel="subdomains $n$", ylabel=ylabel, title="Error at $t_f$")
        for i, r in enumerate(by("n")):
            t, e = zip(*[(t, e) for t, e in zip(r["t"], r["rel_l2_t"]) if e])
            ax2.semilogy(t, e, color=f"C{i}", label=f"n = {r['n_domains']}")
        ax2.set(xlabel="$t$", ylabel=ylabel, title="Error over time")
        ax2.legend()
        fig.tight_layout()
        save(fig, "serial_dd")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
        ax1.loglog([r["tol"] for r in by("tol")], [r["rel_l2"] for r in by("tol")],
                   "o-")
        ax1.invert_xaxis()
        ax1.set(xlabel="tolerance", ylabel=ylabel, title="Error vs. tolerance")
        for i, tol in enumerate(sorted({r["tol"] for r in by("dt")}, reverse=True)):
            recs = [r for r in by("dt") if r["tol"] == tol]
            ax2.loglog([r["dt"] for r in recs], [r["rel_l2"] for r in recs], "o-",
                       color=f"C{i}", label=f"tol = {tol:.0e}")
        ax2.set(xlabel=r"$\Delta t$", ylabel=ylabel, title="Error vs. time step")
        ax2.legend()
        for ax in (ax1, ax2):
            ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        save(fig, "serial_dd_sweeps")


def plot(name: str):
    if name == "eps":
        return plot_eps()
    if name == "dd":
        return plot_dd()
    records = C.load_json(f"serial_{name}")["records"]
    get = lambda key: [r[key] for r in records]  # noqa: E731
    r0 = records[0]
    fixed = f"tol {r0['tol']:.0e}, $t_f$ = {r0['t_f']}, 1 core"
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

        if name in ("nx", "nmu"):
            if name == "nx":
                x, var, xlabel = get("Nx"), "N_x", "$N_x$"
                title = rf"Cost per step vs $N_x$ ($N_\mu$ = {r0['Nmu']}, {fixed})"
            else:
                x, var, xlabel = get("Nmu"), r"N_\mu", r"$N_\mu$"
                title = rf"Cost per step vs $N_\mu$ ($N_x$ = {r0['Nx']}, {fixed})"
            t = plot_times(ax1, x, records)
            linear_fit(ax1, x, t, var, r"µs/point", scale_b=1e3)
            ax1.set(xlabel=xlabel, ylabel="time per step (ms)", xlim=(0, None),
                    ylim=(0, None), title="Time per step")
            phase_bars(ax2, records, x, xlabel)

        elif name == "tol":
            r, t = np.array(get("rank_mean")), plot_times(ax1, get("rank_mean"), records)
            # Fixed cost + rank-dependent part
            c2, c1, c0 = np.polyfit(r, t, 2)
            rr = np.linspace(0, 1.05 * r.max(), 200)
            ax1.plot(rr, c0 + c1 * rr + c2 * rr**2, "k--", lw=1,
                     label=f"fit $a + b r + c r^2$, $a$ = {c0:.2f} ms")
            ax1.set(xlabel=r"mean rank $\bar r$", ylabel="time per step (ms)",
                    xlim=(0, None), ylim=(0, None), title="Time per step vs rank")
            ax2.semilogx(get("tol"), get("rank_mean"), "o-", label="mean rank")
            ax2.semilogx(get("tol"), get("rank_max"), "s-", label="max rank")
            ax2.set(xlabel="tolerance", ylabel="rank", title="Rank vs tolerance")
            ax2.invert_xaxis()
            title = (rf"Cost per step vs rank ($N_x$ = {r0['Nx']}, "
                     rf"$N_\mu$ = {r0['Nmu']}, $t_f$ = {r0['t_f']}, 1 core)")

        elif name == "domains":
            n = np.array(get("n_domains"))
            t = plot_times(ax1, n, records)
            # Cost per additional subdomain. Only as text: on the log2 axis a straight
            # line a + b n would look like an exponential curve.
            ax1.plot(n, t, "-", color="C0", lw=1, alpha=0.5)
            if len(n) >= 3:
                b = np.polyfit(n, t, 1)[0]
                ax1.text(0.03, 0.62, f"linear fit: {b:.2f} ms\nper additional subdomain",
                         transform=ax1.transAxes, fontsize=11,
                         bbox=dict(facecolor="white", edgecolor="0.7"))
            ax1.axhline(t[0], color="C2", ls=":", lw=1.5, label="1 domain")
            ax1.set_xscale("log", base=2)
            ticklabels = [f"{k}\n({r0['Nx'] // k})" for k in n]
            data_xticks(ax1, n, ticklabels)
            ax1.set(xlabel="subdomains $n$ (grid points each)",
                    ylabel="time per step (ms)", ylim=(0, None),
                    title="Time per step (serial)")
            ax2.plot(n, get("rank_mean"), "o-", label="mean rank per subdomain")
            ax2.set_xscale("log", base=2)
            data_xticks(ax2, n, ticklabels)
            ax2.set(xlabel="subdomains $n$ (grid points each)", ylabel="rank",
                    title="Rank per subdomain")
            title = (rf"Serial domain decomposition ($N_x$ = {r0['Nx']}, "
                     rf"$N_\mu$ = {r0['Nmu']}, {fixed})")

        elif name == "memory":
            x = get("Nx")
            square = all(r["Nx"] == r["Nmu"] for r in records)
            xlabel = r"$N_x = N_\mu$" if square else rf"$N_x$ ($N_\mu$ = {r0['Nmu']})"
            full, lowrank, peak, end = (np.array(get(k)) / MIB for k in
                                        ("mem_full", "mem_lowrank", "mem_peak",
                                         "mem_end"))
            ax1.loglog(x, full, "s-", label="full $f$")
            ax1.loglog(x, peak, "^-", label="peak of the run (tracemalloc)")
            ax1.loglog(x, lowrank, "o-", label="low-rank storage $U, S, V$")
            ax1.set(xlabel=xlabel, ylabel="memory (MiB)",
                    title="Storage and working memory")
            ax2.loglog(x, peak - end, "o-", label="peak - memory at the end")
            ax2.set(xlabel=xlabel, ylabel="working memory (MiB)",
                    title="Working memory of the time steps")
            data_xticks(ax1, x)
            data_xticks(ax2, x)
            title = f"Memory ({fixed})"

        for ax in (ax1, ax2):
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
            ax.grid(True, which="both", alpha=0.3)
        fig.suptitle(title)
        fig.tight_layout()
        save(fig, f"serial_{name}")


def plot_combined():
    """Left: time per step vs N_x. Right: full f vs low-rank storage U, S, V."""
    fig = combined_figure(C.load_json("serial_nx")["records"],
                          C.load_json("serial_memory")["records"])
    save(fig, "serial_combined")


def combined_figure(rec_nx, rec_mem):
    """The figure of plot_combined, not saved."""
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

        r0 = rec_nx[0]
        x = [r["Nx"] for r in rec_nx]
        t = plot_times(ax1, x, rec_nx)
        linear_fit(ax1, x, t, "N_x", r"µs/point", scale_b=1e3)
        ax1.set(xlabel="$N_x$", ylabel="time per step (ms)", xlim=(0, None),
                ylim=(0, None),
                title=rf"Time per step ($N_\mu$ = {r0['Nmu']}, tol = {r0['tol']:.0e}, "
                      rf"$t_f$ = {r0['t_f']})")

        m0 = rec_mem[0]
        x = [r["Nx"] for r in rec_mem]
        square = all(r["Nx"] == r["Nmu"] for r in rec_mem)
        xlabel = r"$N_x = N_\mu$" if square else rf"$N_x$ ($N_\mu$ = {m0['Nmu']})"
        ax2.loglog(x, np.array([r["mem_full"] for r in rec_mem]) / MIB, "s-",
                   label="full $f$")
        ax2.loglog(x, np.array([r["mem_lowrank"] for r in rec_mem]) / MIB, "o-",
                   label="low-rank storage $U, S, V$")
        data_xticks(ax2, x)
        ax2.set(xlabel=xlabel, ylabel="memory (MiB)",
                title=rf"Storage (tol = {m0['tol']:.0e}, $t_f$ = {m0['t_f']})")

        for ax in (ax1, ax2):
            ax.legend()
            ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
    return fig


STYLE = {"font.size": 13, "axes.titlesize": 13, "legend.fontsize": 11}


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("experiment", choices=[*EXPERIMENTS, "plot"])
    ps.add_argument("plot_experiment", nargs="?", choices=[*EXPERIMENTS, "combined"])
    args = ps.parse_args()
    if args.experiment == "plot" and args.plot_experiment == "combined":
        plot_combined()
    elif args.experiment == "plot":
        plot(args.plot_experiment)
    else:
        run(args.experiment)
