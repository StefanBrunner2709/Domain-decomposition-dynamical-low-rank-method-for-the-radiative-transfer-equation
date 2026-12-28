"""
Reference results of the original 2x1d solver, the ground truth for src/d2x1.

The publication problems on small grids with their domain decomposition ("dd"), the
hohlraum also on one domain ("one"). Lattice and linesource on one domain are left
out: there f depends on the seed of the random basis directions (0.5 to 12 %).

data/reference_2x1d.npz holds for every case f (Nx * Ny, Nphi), x runs fastest, and
the ranks after drop_basis per step (dd: one row per subdomain, row by row from the
bottom left). Round-off alone changes f by 2e-3 (lattice) and 1e-4 (hohlraum,
linesource) with the domain decomposition, and also single ranks. Regenerate:

    python -m DLR_rt.tests.legacy.test_reference
"""
from pathlib import Path

import numpy as np
import pytest

from DLR_rt.legacy import run_functions as rf
from DLR_rt.legacy.grid import Grid_2x1d
from DLR_rt.legacy.initial_condition import (
    setInitialCondition_2x1d_lr,
    setInitialCondition_2x1d_lr_subgrids,
)
from DLR_rt.legacy.util import generate_full_f, setup_coeff_source_1domain

REFERENCE = Path(__file__).parent / "data" / "reference_2x1d.npz"
NPHI, R0, T_F, TOL = 32, 5, 0.3, 1e-8
NX = dict(lattice=42, hohlraum=80, linesource=40)  # Ny = Nx
SPLIT = dict(lattice=dict(option_coeff="lattice"),
             hohlraum=dict(option_split="hohlraum"),
             linesource=dict(n_split_x=8, n_split_y=8))
CASES = ["lattice_dd", "hohlraum_dd", "linesource_dd", "hohlraum_one"]
OPTIONS = dict(option_scheme="upwind", option_rank_adaptivity="v2", drop_tol=TOL)


def boundary(grid, cond="zero"):
    """Rank 1 neighbour outside the domain with the same points as grid."""
    g = Grid_2x1d(grid.Nx, grid.Ny, grid.Nphi, 1, _X=grid.X, _Y=grid.Y,
                  _coeff=[1.0, 1.0, 1.0], _option_dd="dd")
    return g, setInitialCondition_2x1d_lr(g, option_cond=cond)


def run_one(problem):
    """The hohlraum on one domain."""
    Nx = NX[problem]
    c_adv, c_s, c_t, source, _, _ = setup_coeff_source_1domain(Nx, Nx, problem)
    grid = Grid_2x1d(Nx, Nx, NPHI, R0, _option_dd="dd", _coeff=[c_adv, c_s, c_t])
    zero = boundary(grid)[1]
    lr, _, _, ranks, _ = rf.integrate_1domain(
        setInitialCondition_2x1d_lr(grid, option_cond="lattice"), grid, T_F, 0.5 / Nx,
        source=source.flatten()[:, None], option_bc=problem, tol_lattice=TOL,
        snapshots=0, lr_left=boundary(grid, "one_inflow_left")[1], lr_right=zero,
        lr_top=zero, lr_bottom=zero, **OPTIONS)
    return lr.U @ lr.S @ lr.V.T, np.array(ranks)


def run_dd(problem):
    Nx = NX[problem]
    grid = Grid_2x1d(Nx, Nx, NPHI, R0, _option_dd="dd", _coeff=[1.0, 1.0, 1.0])
    subs = grid.split_grid_into_subgrids(**SPLIT[problem])
    cond = "linesource" if problem == "linesource" else "lattice"
    lr0 = setInitialCondition_2x1d_lr_subgrids(subs, option_cond=cond)
    if problem == "hohlraum":  # left, right, top, bottom
        sides = [[boundary(row[0], "one_inflow_left") for row in subs],
                 [boundary(row[-1]) for row in subs],
                 [boundary(g) for g in subs[-1]], [boundary(g) for g in subs[0]]]
        outside = dict(grid_boundary=[[g for g, _ in side] for side in sides],
                       lr_boundary=[[lr for _, lr in side] for side in sides])
    else:
        outside = dict(lr_boundary=boundary(subs[0][0])[1])
    lr, _, _, ranks, _ = getattr(rf, f"integrate_dd_{problem}")(
        lr0, subs, T_F, 0.5 / Nx, **outside, **OPTIONS)
    return generate_full_f(lr, subs, grid), np.array([r for row in ranks for r in row])


def run(case, seed=0):
    """f and the ranks of one case, without the snapshot plots."""
    problem, domains = case.split("_")
    np.random.seed(seed)  # the original code draws from the global generator
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rf, "plot_rho_subgrids", lambda *args, **kwargs: None)
        return (run_one if domains == "one" else run_dd)(problem)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_reference(case):
    ref, f = np.load(REFERENCE)[f"{case}/f"], run(case)[0]
    assert np.linalg.norm(f - ref) < 1e-2 * np.linalg.norm(ref)


if __name__ == "__main__":
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE, **{f"{case}/{k}": v for case in CASES
                                      for k, v in zip(("f", "ranks"), run(case))})
    print(f"Saved {REFERENCE}")
