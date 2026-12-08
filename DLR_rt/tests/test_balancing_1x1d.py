"""
Tests for DLR_rt/benchmarks/d1x1/balancing.py.

The experiments run in-process with p = 1 (singleton MPI, no mpirun). The plots get
records copied to p = 2, 4. Runs with several processes are tested by the mpirun
self-check of mpi.py (test_mpi_1x1d) and the fake-rank tests of the strategies.
"""
import matplotlib

matplotlib.use("Agg")
import pytest  # noqa: E402

pytest.importorskip("mpi4py")
from mpi4py import MPI  # noqa: E402

from DLR_rt.benchmarks.d1x1 import balancing as B  # noqa: E402
from DLR_rt.benchmarks.d1x1 import common as C  # noqa: E402
from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.src.d1x1.balancing.partition import even_bounds  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    monkeypatch.setattr(P, "PLOTS_DIR", tmp_path)
    return tmp_path


def args_for(experiment, *extra):
    args = B.parser().parse_args([experiment, "--Nx", "64", "--Nmu", "16",
                                  "--t_f", "0.02", "--tol", "1e-6", "--inflow", "beam",
                                  "--n_domains", "4", *extra])
    args.procs = [1]
    return args


def test_tag():
    assert B.tag(args_for("compare")) == "beam_Nx64_measured_n4"
    assert B.tag(args_for("balanced", "--mfp", "5", "--suffix", "_x")) \
        == "beam_Nx64_measured_n4_eps5_x"


def test_balancer_kw():
    args = args_for("compare", "--eps", "0.2", "--damping", "0.5")
    assert B.balancer_kw(args, "reassign", 10) == dict(strategy="reassign", every=10,
                                                      eps=0.2)
    assert B.balancer_kw(args, "split", 10) == dict(
        strategy="split", every=10, eps=0.2, drop_tol=1e-6, min_size=16,
        max_domains=128)
    assert B.balancer_kw(args_for("compare"), "shift", 5) == dict(
        strategy="shift", every=5, drop_tol=1e-6, min_size=16, damping=0.3)


def test_balanced_reference():
    (rec,) = B.balanced(args_for("balanced"), MPI.COMM_WORLD)
    assert rec["split"] == "even" and rec["identical"]
    assert len(rec["weights"]) == 4 and all(w > 0 for w in rec["weights"])


def test_compare_reference():
    (rec,) = B.compare(args_for("compare"), MPI.COMM_WORLD)
    assert rec["split"] == "even" and rec["identical"] and rec["rel_diff"] == 0.0


def fake_records(ref: dict, splits: list[str]) -> list[dict]:
    """The 1-process record copied to p = 2, 4 for every split."""
    records = [ref]
    for p in (2, 4):
        for split in splits:
            bounds = even_bounds(4, p)
            rec = {**ref, "p": p, "split": split, "bounds": bounds,
                   "time_per_step": ref["time_per_step"] / p,
                   "predicted_imbalance": 1.0}
            if split.startswith("shift"):
                sizes = [64 // p] * p
                rec["balancer"] = dict(name="shift", layout=[
                    (0.0, sizes, list(range(p + 1))),
                    (0.01, [sizes[0] + 2, *sizes[1:-1], sizes[-1] - 2],
                     list(range(p + 1)))])
            records.append(rec)
    return records


def test_plot_balanced(tmp_dirs):
    (ref,) = B.balanced(args_for("balanced"), MPI.COMM_WORLD)
    B.plot_balanced(fake_records(ref, ["even", "balanced"]), "x")
    assert (tmp_dirs / "bench_balanced_x.png").exists()


def test_plot_compare(tmp_dirs):
    (ref,) = B.compare(args_for("compare"), MPI.COMM_WORLD)
    B.plot_compare(fake_records(ref, ["even", "reassign 5", "split 5", "shift 5"]),
                   "x")
    for part in ("gain", "imbalance", "boundaries"):
        assert (tmp_dirs / f"bench_compare_x_{part}.png").exists()
