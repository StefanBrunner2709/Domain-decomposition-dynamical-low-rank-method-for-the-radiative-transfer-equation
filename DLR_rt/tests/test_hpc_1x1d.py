"""
Tests for the file names and the merge selection of DLR_rt/benchmarks/d1x1/hpc.py.

The run files of one balance case must be found by merge with exactly the same
--overlap and --suffix, and only those.
"""
import pytest

from DLR_rt.benchmarks.d1x1 import common as C
from DLR_rt.benchmarks.d1x1 import hpc as H


def args_of(*argv):
    return H.parser().parse_args(["balance", "--Nx", "1024", "--n_domains", "8", *argv])


@pytest.mark.parametrize("argv, name", [
    ([], "hpc_balance_beam_Nx1024_n8_reassign_p004"),
    (["--overlap"], "hpc_balance_beam_Nx1024_n8_overlap_reassign_p004"),
    (["--suffix", "_tf3"], "hpc_balance_beam_Nx1024_n8_reassign_tf3_p004"),
    (["--overlap", "--suffix", "_tf3"],
     "hpc_balance_beam_Nx1024_n8_overlap_reassign_tf3_p004"),
])
def test_run_name(argv, name):
    assert H.run_name("balance", args_of("--strategy", "reassign", *argv), 4) == name


@pytest.fixture
def balance_files(tmp_path, monkeypatch):
    """Run files of all combinations of strategy, --overlap and --suffix."""
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    for strategy in ("static", "reassign"):
        for extra in ([], ["--overlap"], ["--suffix", "_tf3"],
                      ["--overlap", "--suffix", "_tf3"]):
            args = args_of("--strategy", strategy, *extra)
            for p in (2, 4):
                C.save_json(H.run_name("balance", args, p), {}, args=vars(args),
                            records=[dict(strategy=strategy, p=p,
                                          overlap=args.overlap)])


@pytest.mark.parametrize("extra", [[], ["--overlap"], ["--suffix", "_tf3"],
                                   ["--overlap", "--suffix", "_tf3"]])
def test_merge_balance_selects_matching_runs(balance_files, extra):
    args = args_of(*extra)  # merge: strategy None
    pattern = f"{H.merged_name('balance', args, strategy='*')}_p*"
    runs = H.load_runs(pattern, args)
    # 2 strategies x 2 p, nothing from the other overlap / suffix combinations
    assert len(runs) == 4
    assert all(r["args"]["overlap"] == args.overlap
               and r["args"]["suffix"] == args.suffix for r in runs)
    assert sorted((r["records"][0]["strategy"], r["records"][0]["p"]) for r in runs) \
        == [("reassign", 2), ("reassign", 4), ("static", 2), ("static", 4)]


def test_load_runs_old_files_without_overlap(tmp_path, monkeypatch):
    """Files from before --overlap count as blocking runs."""
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    old = {k: v for k, v in vars(args_of("--strategy", "static")).items()
           if k != "overlap"}
    C.save_json("hpc_balance_beam_Nx1024_n8_static_p002", {}, args=old,
                records=[dict(strategy="static", p=2)])
    pattern = "hpc_balance_beam_Nx1024_n8_*_p*"
    assert len(H.load_runs(pattern, args_of())) == 1
    with pytest.raises(AssertionError):
        H.load_runs(pattern, args_of("--overlap"))
