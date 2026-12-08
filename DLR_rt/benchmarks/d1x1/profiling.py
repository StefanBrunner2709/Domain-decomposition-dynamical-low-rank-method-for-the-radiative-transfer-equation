"""
Profiling of the 1x1d solver on one core: where the time per step goes and how
much memory a run needs.

Run via:

    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.profiling run
    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.profiling run --Nx 8192 --n_domains 1
    python -m DLR_rt.benchmarks.d1x1.profiling plot

Three separate runs per configuration, because each tool distorts the others:

- timing    clean run, fastest of --repeat: ms per step and per phase (PhaseTimer)
- hotspots  cProfile: self time and calls per step of every function. Functions
            whose time per subdomain stays the same when n_domains grows at fixed
            Nx are the fixed cost per subdomain.
- memory    tracemalloc: extra peak per phase and the allocation sites with the
            most memory at the end; RAM of the process (VmRSS) and its peak (VmHWM)

Results: data/benchmarks/profile_Nx<Nx>.json, data/benchmarks/profile/<case>.prof
(open with python -m pstats <file>.prof), plots/profile_Nx<Nx>_hotspots.png
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

import argparse  # noqa: E402
import cProfile  # noqa: E402
import pstats  # noqa: E402
import tracemalloc  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402

MIB = 2**20
NAME = "profile"
PROF_DIR = C.DATA_DIR / "profile"

# memory of the whole process

def proc_rss() -> dict:
    """ 
    Current Ram (VmRSS) and its peak (VmHWM) in MiB, on Linux only!
    """
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, val = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                out[key] = int(val.split()[0]) / 1024 # kB -> MiB
    except OSError:
        pass
    return out

def reset_peak_rss():
    """ 
    Resets the VmHWM back to the current RSS (Linux >= 4.0). The next peak is of one run
    """
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass

def timing(case: dict, Nx: int, n: int, repeat: int) -> dict:
    """ 
    Clean run: ms per step and per phase (summed over the subdomains)
    """
    res = C.run_serial(Nx, n, **case, repeat=repeat)
    steps = len(res.time) - 1
    phases = {}
    for tim in res.timings:
        for k, s in tim.items():
            phases[k] = phases.get(k, 0.0) + s / steps
    return dict(steps=steps, t_step=res.runtime / steps, phases=phases, rank_mean=float(np.mean(res.rank_hist)))

def label(key) -> str:
    """ 
    pstats key (file, line, function) -> short name e.g lowrank.psi_step
    """
    file, line, func = key
    if file == "~":  # built-in, e.g. <method 'outer' of 'numpy.ufunc' objects>
        return func
    # several lambdas in one module: keep them apart by their line
    return f"{Path(file).stem}.{func}" + (f":{line}" if func.startswith("<") else "")

def hotspots(case: dict, Nx: int, n: int, top: int, name: str) -> dict:
    """One run under cProfile; the top functions by self time, per step."""
    prof = cProfile.Profile()
    prof.enable()
    res = C.run_serial(Nx, n, **case, warmup=False)
    prof.disable()
    PROF_DIR.mkdir(parents=True, exist_ok=True)
    prof.dump_stats(PROF_DIR / f"{name}.prof")

    st = pstats.Stats(prof)
    steps = len(res.time) - 1
    rows = [dict(func=label(k),
                 self_ms=tt / steps * 1e3,           # time in the function itself
                 cum_ms=ct / steps * 1e3,            # including what it calls
                 calls_per_sub_step=nc / (steps * n))
            for k, (_, nc, tt, ct, _) in st.stats.items()]
    rows.sort(key=lambda r: -r["self_ms"])
    # profiled_t_step vs timing t_step = overhead of cProfile itself
    return dict(profiled_t_step=st.total_tt / steps, top=rows[:top])

def memory(case: dict, Nx: int, n: int, top: int) -> dict:
    """One run under tracemalloc plus the RAM of the process before and after."""
    reset_peak_rss()
    rss0 = proc_rss()
    tracemalloc.start()
    res = C.run_serial(Nx, n, **case, warmup=False)
    snap = tracemalloc.take_snapshot()
    traced_end = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    rss = proc_rss()
    # Lines of our code that hold the most memory at the end (numpy arrays count
    # at the line that created them)
    stats = snap.filter_traces([tracemalloc.Filter(True, "*DLR_rt*")]).statistics("lineno")
    return dict(
        # PhaseTimer: largest extra memory a phase needed on top of its start
        phase_peak_mib={k: max(m.get(k, 0) for m in res.mem_peak) / MIB
                        for k in res.mem_peak[0]},
        traced_end_mib=traced_end / MIB,
        rss_start_mib=rss0.get("VmRSS"), rss_end_mib=rss.get("VmRSS"),
        rss_peak_mib=rss.get("VmHWM"),
        sites=[dict(site=str(s.traceback[0]), mib=s.size / MIB, count=s.count)
               for s in stats[:top]],
    )


### Run, print, plot

def report(rec: dict):
    t, h, m, n = rec["timing"], rec["hotspots"], rec["memory"], rec["n_domains"]
    print(f"\nNx={rec['Nx']} Nmu={rec['Nmu']} n_domains={n}: "
          f"{t['t_step'] * 1e3:.3f} ms/step ({t['t_step'] * 1e3 / n:.3f} per subdomain), "
          f"under cProfile {h['profiled_t_step'] * 1e3:.3f}")
    print("  phases [ms/step]: "
          + ", ".join(f"{k} {v * 1e3:.3f}" for k, v in t["phases"].items()))
    print(f"  {'function':55s} {'self ms':>9s} {'cum ms':>9s} {'calls/sub/step':>15s}")
    for r in h["top"][:15]:
        print(f"  {r['func'][:55]:55s} {r['self_ms']:9.4f} {r['cum_ms']:9.4f} "
              f"{r['calls_per_sub_step']:15.1f}")
    print(f"  RAM start/end/peak {m['rss_start_mib']:.0f}/{m['rss_end_mib']:.0f}/"
          f"{m['rss_peak_mib']:.0f} MiB, extra peak per phase [MiB]: "
          + ", ".join(f"{k} {v:.2f}" for k, v in m["phase_peak_mib"].items()))
    for s in m["sites"][:5]:
        print(f"    {s['mib']:8.3f} MiB  {s['site']}")


def run(args):
    info = C.system_info()
    C.print_system_info(info)
    case = dict(Nmu=args.Nmu, r=5, t_f=args.t_f, cfl=0.25, tol=args.tol,
                inflow=args.inflow)
    records = []
    for n in args.n_domains:
        name = f"Nx{args.Nx}_Nmu{args.Nmu}_n{n}"
        rec = dict(Nx=args.Nx, Nmu=args.Nmu, n_domains=n, tol=args.tol,
                   t_f=args.t_f, inflow=args.inflow)
        rec["timing"] = timing(case, args.Nx, n, args.repeat)
        rec["hotspots"] = hotspots(case, args.Nx, n, args.top, name)
        rec["memory"] = memory(case, args.Nx, n, args.top)
        report(rec)
        records.append(rec)
        path = C.save_json(f"{NAME}_Nx{args.Nx}", info, records=records)
    print(f"Saved {path}")
    plot(f"{NAME}_Nx{args.Nx}")


def plot(name: str):
    """Self time per subdomain and step of the top functions, one bar per n_domains."""
    recs = C.load_json(name)["records"]
    funcs = [r["func"] for r in recs[-1]["hotspots"]["top"][:12]][::-1]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    h = 0.8 / len(recs)
    y = np.arange(len(funcs))
    for j, rec in enumerate(recs):
        per_sub = {r["func"]: r["self_ms"] / rec["n_domains"]
                   for r in rec["hotspots"]["top"]}
        ax.barh(y + j * h, [per_sub.get(f, 0.0) * 1e3 for f in funcs], h,
                label=f"{rec['n_domains']} subdomains")
    ax.set_yticks(y + h * (len(recs) - 1) / 2, funcs, fontsize=8)
    ax.set_xlabel("self time per subdomain and step [µs]")
    ax.legend()
    P.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = P.PLOTS_DIR / f"{name}_hotspots.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ps.add_argument("cmd", choices=["run", "plot"])
    ps.add_argument("--Nx", type=int, default=2048)
    ps.add_argument("--Nmu", type=int, default=128)
    ps.add_argument("--n_domains", type=int, nargs="+", default=[1, 8, 32])
    ps.add_argument("--tol", type=float, default=1e-5)
    ps.add_argument("--t_f", type=float, default=0.2)
    ps.add_argument("--inflow", default="tanh")
    ps.add_argument("--repeat", type=int, default=3)
    ps.add_argument("--top", type=int, default=40, help="functions / sites kept")
    args = ps.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        plot(f"{NAME}_Nx{args.Nx}")
