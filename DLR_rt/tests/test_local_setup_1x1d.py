"""
setup_domains(mine=...): every MPI rank builds only its own subdomains.

The unit tests check that the part a rank builds alone is bit-identical to its slice
of the full setup. The end-to-end check (mpi_local_setup_check, under mpirun) runs
the whole pipeline: run_mpi on different numbers of ranks has to be bit-identical
to run_serial.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing.partition import even_bounds, slice_of
from DLR_rt.src.d1x1.domains import setup_domains


def same_lr(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in ((a.U, b.U), (a.S, b.S), (a.V, b.V)))


@pytest.mark.parametrize("p", [1, 2, 3, 8])
def test_own_part_equals_slice_of_all(p):
    """What a rank builds alone is exactly its slice of the full setup."""
    n_domains = 8
    g_all, lr_all, rng_all = setup_domains(256, 16, 5, n_domains, seed=4)
    bounds = even_bounds(n_domains, p)
    for rank in range(p):
        mine = slice_of(bounds, rank)
        g, lr, rng = setup_domains(256, 16, 5, n_domains, seed=4, mine=mine)
        assert len(g) == len(lr) == len(rng) == bounds[rank + 1] - bounds[rank]
        assert all(np.array_equal(a.X, b.X) for a, b in zip(g_all[mine], g))
        assert all(same_lr(a, b) for a, b in zip(lr_all[mine], lr))
        assert all(a.bit_generator.state == b.bit_generator.state
                   for a, b in zip(rng_all[mine], rng))


def test_own_part_with_sizes_and_coeffs():
    kw = dict(seed=1, sizes=[40, 8, 8, 200], coeffs=[1, 2, 2, 1])
    g_all, lr_all, _ = setup_domains(256, 16, 5, 4, **kw)
    g, lr, _ = setup_domains(256, 16, 5, 4, mine=slice(2, 4), **kw)
    assert [x.Nx for x in g] == [8, 200] and [x.coeff for x in g] == [2, 1]
    assert all(same_lr(a, b) for a, b in zip(lr_all[2:], lr))


def test_ic_rng_separate_from_add_basis_rng():
    """(seed, i, 1) for the initial condition, (seed, i) for add_basis: different."""
    _, lrs, rngs = setup_domains(64, 8, 5, 2, seed=0)
    assert not np.array_equal(np.random.default_rng([0, 0, 1]).random(5),
                              np.random.default_rng([0, 0]).random(5))
    # the add_basis generators are untouched by the initial condition
    assert np.array_equal(rngs[0].random(5), np.random.default_rng([0, 0]).random(5))


@pytest.mark.parametrize("n", [1, 2, 4])
def test_f0_is_zero_with_orthonormal_bases(n):
    """S = 0, so f(0) = 0 for any split; U, V orthonormal with the dx, dmu weights."""
    grids, lrs, _ = setup_domains(128, 16, 5, n)
    for g, lr in zip(grids, lrs):
        assert lr.r == 5 and not lr.S.any()
        np.testing.assert_allclose(lr.U.T @ lr.U * g.dx, np.eye(5), atol=1e-12)
        np.testing.assert_allclose(lr.V.T @ lr.V * g.dmu, np.eye(5), atol=1e-12)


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
