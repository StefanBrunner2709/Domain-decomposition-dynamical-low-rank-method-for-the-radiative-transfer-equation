"""Tests for DLR_rt/src/d1x1/plotting.py: the helpers, and every plot draws."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from DLR_rt.src.d1x1 import plotting as P  # noqa: E402
from DLR_rt.tests.d1x1.conftest import run_ranks  # noqa: E402

HISTORY = [(0.0, [0, 3, 5, 8]), (0.05, [0, 2, 5, 8]), (0.1, [0, 1, 4, 8])]


@pytest.fixture(scope="module")
def res():
    """8 subdomains on 3 fake processes with the reassign balancer."""
    return run_ranks(3, n=8, balance=dict(strategy="reassign", every=5))


@pytest.fixture(autouse=True)
def plots_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PLOTS_DIR", tmp_path)
    return tmp_path


def test_helpers(res):
    assert len(P.interfaces(res)) == 7
    assert P.proc_blocks(res) == [i for i in range(1, 8)
                                  if res.owner[i] != res.owner[i - 1]]
    t, R = P.rank_matrix(res, [0.0, 0.1])
    assert R.shape == (2, 8) and t[0] == 0.0 and np.all(R[0] == 5)


def test_owner_matrix_and_bounds_steps():
    O = P.owner_matrix(HISTORY, [0.0, 0.07, 0.2], 8)
    assert O.tolist() == [[0, 0, 0, 1, 1, 2, 2, 2],
                          [0, 0, 1, 1, 1, 2, 2, 2],
                          [0, 1, 1, 1, 2, 2, 2, 2]]
    t, bounds = P.bounds_steps(HISTORY, 0.15)
    assert t == [0.0, 0.05, 0.1, 0.15] and bounds[-1].tolist() == [0, 1, 4, 8]


@pytest.mark.parametrize("plot", [
    lambda ax, res: P.plot_solution(ax, res),
    lambda ax, res: P.plot_rank_history(ax, res),
    lambda ax, res: P.plot_rank_history(ax, res, max_legend=4),  # colour bar
    lambda ax, res: P.plot_rank_snapshots(ax, res, np.linspace(0, 0.1, 4)),
    lambda ax, res: P.plot_timings_per_proc(ax, res),
    lambda ax, res: P.plot_error_over_time(
        ax, np.arange(3), {"zero": np.zeros(3), "dd": np.array([1e-6, 1e-5, 1e-4])}),
])
def test_axis_plots(res, plot, plots_dir):
    fig, ax = plt.subplots()
    plot(ax, res)
    path = P.save_fig(fig, "test")
    assert path == plots_dir / "test.png" and path.stat().st_size > 0


def test_reassignment(res):
    assert P.save_fig(P.plot_reassignment(res), "reassign").stat().st_size > 0
