"""
setup_domains(local_ic=True, mine=...): every MPI rank builds only its own subdomains.

The unit tests check that the part a rank builds alone is bit-identical to its slice
of the full setup. The end-to-end check (mpi_local_setup_check, under mpirun) runs
the whole pipeline: run_mpi with local_ic on different numbers of ranks has to be
bit-identical to run_serial with local_ic.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing.partition import even_bounds, slice_of
from DLR_rt.src.d1x1.domains import integrate_serial, local_grids, setup_domains
from DLR_rt.src.grid import Grid_1x1d
from DLR_rt.src.initial_condition import setInitialCondition_1x1d_lr


def same_lr(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in ((a.U, b.U), (a.S, b.S), (a.V, b.V)))


### local_grids

@pytest.mark.parametrize("Nx, n", [(64, 1), (255, 7), (1000, 64), (2**16 + 3, 13)])
def test_local_grids_match_split_n(Nx, n):
    """Bit-identical X, dx, Nx, MU, coeff to building the full grid and splitting it."""
    ref = Grid_1x1d(Nx, 16, 5).split_n(n)
    loc = local_grids(Nx, 16, 5, n)
    assert len(ref) == len(loc) == n
    for a, b in zip(ref, loc):
        assert np.array_equal(a.X, b.X) and a.dx == b.dx and a.Nx == b.Nx
        assert np.array_equal(a.MU, b.MU) and a.dmu == b.dmu and a.coeff == b.coeff


def test_local_grids_sizes_coeffs_and_slice():
    sizes, coeffs = [10, 30, 20, 4], [1.0, 2.0, 0.5, 1.0]
    ref = Grid_1x1d(64, 8, 5).split_n(4, _coeffs=coeffs, _sizes=sizes)
    loc = local_grids(64, 8, 5, 4, slice(1, 3), coeffs, sizes)
    assert len(loc) == 2
    for a, b in zip(ref[1:3], loc):
        assert np.array_equal(a.X, b.X) and a.dx == b.dx and a.coeff == b.coeff


def test_local_grids_invalid_sizes():
    with pytest.raises(AssertionError):
        local_grids(64, 8, 5, 4, sizes=[10, 30, 20, 5])  # sum 65
    with pytest.raises(AssertionError):
        local_grids(6, 8, 5, 4)  # fewer than 2 points per subdomain


### setup_domains

@pytest.mark.parametrize("p", [1, 2, 3, 8])
def test_own_part_equals_slice_of_all(p):
    """What a rank builds alone is exactly its slice of the full local_ic setup."""
    n_domains = 8
    g_all, lr_all, rng_all = setup_domains(256, 16, 5, n_domains, seed=4,
                                           local_ic=True)
    bounds = even_bounds(n_domains, p)
    for rank in range(p):
        mine = slice_of(bounds, rank)
        g, lr, rng = setup_domains(256, 16, 5, n_domains, seed=4, local_ic=True,
                                   mine=mine)
        assert len(g) == len(lr) == len(rng) == bounds[rank + 1] - bounds[rank]
        assert all(np.array_equal(a.X, b.X) for a, b in zip(g_all[mine], g))
        assert all(same_lr(a, b) for a, b in zip(lr_all[mine], lr))
        assert all(a.bit_generator.state == b.bit_generator.state
                   for a, b in zip(rng_all[mine], rng))


def test_own_part_with_sizes_and_coeffs():
    kw = dict(seed=1, local_ic=True, sizes=[40, 8, 8, 200], coeffs=[1, 2, 2, 1])
    g_all, lr_all, _ = setup_domains(256, 16, 5, 4, **kw)
    g, lr, _ = setup_domains(256, 16, 5, 4, mine=slice(2, 4), **kw)
    assert [x.Nx for x in g] == [8, 200] and [x.coeff for x in g] == [2, 1]
    assert all(same_lr(a, b) for a, b in zip(lr_all[2:], lr))


def test_mine_needs_local_ic():
    with pytest.raises(AssertionError):
        setup_domains(64, 8, 5, 4, mine=slice(0, 2))


def test_default_unchanged():
    """local_ic=False is still the global np.random stream (frozen reference)."""
    np.random.seed(0)
    old = [setInitialCondition_1x1d_lr(g) for g in Grid_1x1d(128, 16, 5).split_n(4)]
    _, lrs, rngs = setup_domains(128, 16, 5, 4, seed=0)
    assert all(np.array_equal(a.U, b.U) and np.array_equal(a.V, b.V)
               for a, b in zip(old, lrs))
    assert len(rngs) == 4


def test_ic_rng_separate_from_add_basis_rng():
    """(seed, i, 1) for the initial condition, (seed, i) for add_basis: different."""
    _, lrs, rngs = setup_domains(64, 8, 5, 2, seed=0, local_ic=True)
    assert not np.array_equal(np.random.default_rng([0, 0, 1]).random(5),
                              np.random.default_rng([0, 0]).random(5))
    # the add_basis generators are untouched by the initial condition
    assert np.array_equal(rngs[0].random(5), np.random.default_rng([0, 0]).random(5))


def test_local_ic_differs_but_f0_is_zero():
    """Another random basis than local_ic=False, but S = 0, so f(0) = 0 for any split."""
    _, lrs_g, _ = setup_domains(128, 16, 5, 2, seed=0)
    _, lrs_l, _ = setup_domains(128, 16, 5, 2, seed=0, local_ic=True)
    assert not np.array_equal(lrs_g[0].U, lrs_l[0].U)
    for n in (1, 2, 4):
        _, lrs, _ = setup_domains(128, 16, 5, n, local_ic=True)
        assert np.all(np.abs(np.concatenate([lr.full() for lr in lrs])) < 1e-12)


@pytest.mark.parametrize("n_domains", [1, 4])
def test_local_ic_same_result_as_old_setup(n_domains):
    """
    Other random initial basis, but bit-identical results: S = 0, so K = U S and
    L = V S^T are exactly 0 in the first step and the initial basis is replaced
    (the add_basis rngs (seed, i) are the same). If an initial condition with
    S != 0 is ever used, this test fails: then local_ic changes the results.
    """
    runs = []
    for local_ic in (False, True):
        grids, lrs, rngs = setup_domains(128, 16, 5, n_domains, seed=2,
                                         local_ic=local_ic)
        runs.append(integrate_serial(lrs, grids, rngs, 0.02, 1e-3, 1e-5, 1e-5,
                                     progress=False))
    assert np.all(np.isfinite(runs[1].f()))
    assert np.array_equal(runs[0].f(), runs[1].f())
    assert runs[0].rank_hist == runs[1].rank_hist


### End to end under mpirun

MPIRUN = (shutil.which("mpirun", path=str(Path(sys.executable).parent))
          or shutil.which("mpirun"))


@pytest.mark.skipif(MPIRUN is None, reason="mpirun not found")
@pytest.mark.parametrize("n_procs", [2, 3, 4])
def test_mpi_local_setup_end_to_end(n_procs):
    pytest.importorskip("mpi4py")
    out = subprocess.run(
        [MPIRUN, "-n", str(n_procs), sys.executable, "-m",
         "DLR_rt.tests.mpi_local_setup_check"],
        capture_output=True, text=True, timeout=300,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "All checks passed" in out.stdout, out.stdout + out.stderr
