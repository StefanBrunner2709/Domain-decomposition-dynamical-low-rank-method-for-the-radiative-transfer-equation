"""
np.linalg.qr vs scipy.linalg.qr in the 1x1d solver: time per step and whether
the results agree (same ranks, relative difference of f).

    taskset -c 20 python -m DLR_rt.benchmarks.d1x1.qr_compare

Results: data/benchmarks/qr_compare.json
"""
from DLR_rt.benchmarks.d1x1 import common as C  # first, sets the BLAS threads

from DLR_rt.src.d1x1 import lowrank  # noqa: E402

CASES = [dict(Nx=2048, n=1), dict(Nx=2048, n=8), dict(Nx=2048, n=32),
         dict(Nx=8192, n=1)]
SETUP = dict(Nmu=128, r=5, t_f=0.2, cfl=0.25, tol=1e-5)


def measure(Nx: int, n: int, backend: str, repeat: int = 3):
    """Fastest of repeat runs with this QR: result, ms per step, ms per phase."""
    lowrank.QR_BACKEND = backend
    res = C.run_serial(Nx, n, **SETUP, repeat=repeat)
    steps = len(res.time) - 1
    phases = {}
    for tim in res.timings:
        for k, s in tim.items():
            phases[k] = phases.get(k, 0.0) + s / steps * 1e3
    return res, res.runtime / steps * 1e3, phases


if __name__ == "__main__":
    info = C.system_info()
    C.print_system_info(info)
    records = []
    print(f"{'case':15s} {'numpy ms':>9s} {'scipy ms':>9s} {'speedup':>8s} "
          f"{'rel. diff f':>12s}  ranks")
    for case in CASES:
        res_np, t_np, ph_np = measure(case["Nx"], case["n"], "numpy")
        res_sp, t_sp, ph_sp = measure(case["Nx"], case["n"], "scipy")
        rel = C.rel_diff(res_sp, res_np)
        same_ranks = res_sp.rank_hist == res_np.rank_hist
        print(f"Nx={case['Nx']:5d} n={case['n']:3d} {t_np:9.3f} {t_sp:9.3f} "
              f"{t_np / t_sp:7.2f}x {rel:12.2e}  {'same' if same_ranks else 'DIFFER'}")
        print("    numpy: " + ", ".join(f"{k} {v:.3f}" for k, v in ph_np.items()))
        print("    scipy: " + ", ".join(f"{k} {v:.3f}" for k, v in ph_sp.items()))
        records.append(dict(**case, **SETUP, t_step_numpy=t_np, t_step_scipy=t_sp,
                            phases_numpy=ph_np, phases_scipy=ph_sp, rel_diff=rel,
                            same_ranks=same_ranks,
                            identical=C.identical(res_sp, res_np)))
        path = C.save_json("qr_compare", info, records=records)  # after every case
    lowrank.QR_BACKEND = "scipy"
    print(f"Saved {path}")