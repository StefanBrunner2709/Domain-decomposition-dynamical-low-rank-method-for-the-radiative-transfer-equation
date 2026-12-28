# Restructure of the 1x1d code (before 2x1d)

Backup: git state of `restruc_1x1d` at 13abefa. Safety net per step: the existing
tests (`reference_dd_1x1d.npz`, local-setup and MPI bit-identity checks). No
numerical change in any step: results stay bit-identical.

## Goals

- `src/d1x1` is self-contained: no imports from the legacy `src/*.py`.
- One object per subdomain (`Subdomain`), one time loop for serial and MPI.
- Short modules with one job each, no flags that are always set the same way.
- Generic parts of the balancing (partition, cost model, base, reassign) only see
  size, rank and busy time of a subdomain, so 2x1d strips can reuse them.

## Target layout

```
DLR_rt/
  src/d1x1/
    grid.py        Grid (X, MU, dx, dmu, coeff, min_rank), subgrids()
    lowrank.py     LR, boundary_values, psi_step, add_basis, drop_basis
    inflow.py      inflow(t, mu) -> (left, right), INFLOWS
    subdomain.py   Timer, Subdomain, setup() -> list[Subdomain]
    solver.py      step() on a block, integrate() serial + MPI (comm=None: serial)
    mpi.py         Halo (blocking / overlapping edge exchange), gather()
    result.py      RunResult + metrics (imbalance, load per process)
    plotting.py    figures + one shared style
    balancing/
      partition.py bounds of a chain of subdomains (pure)
      costmodel.py calibrated cost per step (pure)
      geometry.py  split / merge of low-rank subdomains (pure)
      base.py      Balancer: when, measure, log; migrate()
      split.py  shift.py
  benchmarks/d1x1/
    runner.py      run serial / MPI, system info, JSON  (from common.py)
    serial.py costmodel.py profiling.py
    hpc.py         all MPI runs: scaling, asymmetric, balance (one p per launch)
  tests/
    d1x1/          test_<module>.py, one per module above
    legacy/        test_2x1d.py, test_util.py, test_reference.py (2x1d ground truth)
  legacy/          Stefan's code, untouched apart from import paths:
                   grid.py lr.py integrators.py run_functions.py util.py
                   initial_condition.py, examples/{publication,d2x1,d1x1}
```

Removed: `balancing/state.py` (-> subdomain.py), `domains.py` (-> grid, subdomain,
solver, result), `QR_BACKEND` switch, `benchmarks/d1x1/qr_compare.py`, the
`__main__` blocks in domains.py / mpi.py (self-checks -> tests),
`benchmarks/d1x1/{scaling,balancing,correctness}.py` (-> hpc.py, serial.py dd,
tests: test_original_solver, test_mpirun), `examples/d1x1/replot_presentation.py`.

## API after the restructure

```python
subs = setup(Nx=256, Nmu=64, r0=5, n=8, seed=0, mine=slice(...))  # list[Subdomain]
res  = integrate(subs, t_f=0.5, dt=dt, tol=1e-5, inflow=beam,       # serial
                 comm=comm, balancer=bal, overlap=True)             # + MPI
```

- `tol` replaces `tol_sing_val` / `drop_tol` (always equal at every call site).
- `Grid` has no `r` (initial rank only, misleading) and no `option_bc`.
- `setup` always uses one rng per subdomain (no `local_ic`, no global np.random;
  bit-identical, shown by test_local_setup_1x1d).
- Keep `dx = X[1] - X[0]`; an exact `1 / (Nx + 1)` changes round-off -> own commit.

## Steps (one commit each, tests green after every step)

1. `grid.py`: lean Grid + subgrids(), replaces Grid_1x1d / split_n / local_grids
   in src/d1x1, balancing, tests.
2. `subdomain.py`: Timer + Subdomain + setup() with the initial condition inside;
   delete balancing/state.py and the legacy imports.
3. `solver.py` + `mpi.py` + `result.py`: step(subs, ...), one integrate(), Halo,
   gather(); self-checks of mpi.py into tests; one `tol`.
4. Balancing: measured_load into base.py, `Nx` -> `n_points` in the cost model,
   drop QR_BACKEND + qr_compare.py.
5. Benchmarks: common.py -> runner.py + result.py metrics, one plot style; short
   timing run to confirm no slowdown.
6. Tests into tests/d1x1 and tests/legacy; legacy code into DLR_rt/legacy/
   (import paths + README). Done. Reference of the original 2x1d solver in
   tests/legacy/data/reference_2x1d.npz.
7. Decide the open numerics before 2x1d copies them: transport frozen in the RK4
   stages, upwind K vs centered D1, min_rank floor.

Then 2x1d: `src/d2x1` with the same layout; move the generic balancing modules to
`src/balancing/` only when d2x1 actually uses them.
