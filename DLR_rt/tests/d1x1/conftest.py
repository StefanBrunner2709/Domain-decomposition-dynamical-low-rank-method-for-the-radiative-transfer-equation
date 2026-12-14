"""
Shared helpers of the d1x1 tests, imported explicitly:

    from DLR_rt.tests.d1x1.conftest import run, orthonormal

run / run_ranks: a small case serial or on fake ranks. The fake ranks are threads
with the MPI calls of the solver and the balancers (ThreadComm), so the MPI code
paths are tested without mpirun. The mpirun tests are marked slow: pytest -m slow.
"""
import copy
import threading

import numpy as np
import pytest
from mpi4py import MPI

from DLR_rt.src.d1x1.balancing import make_balancer
from DLR_rt.src.d1x1.balancing.partition import even_bounds, slice_of
from DLR_rt.src.d1x1.domains import Subdomain, setup
from DLR_rt.src.d1x1.inflow import beam
from DLR_rt.src.d1x1.lowrank import LR
from DLR_rt.src.d1x1.mpi import gather
from DLR_rt.src.d1x1.solver import integrate

NX, NMU, R0 = 64, 16, 5
T_F, TOL = 0.1, 1e-7
SETUP = ("seed", "sizes", "coeffs", "min_rank", "mine")  # the kw of setup


### Checks

def orthonormal(lr: LR, grid) -> bool:
    """U^T U dx = I and V^T V dmu = I."""
    I = np.eye(lr.r)
    return (np.allclose(lr.U.T @ lr.U * grid.dx, I, atol=1e-10)
            and np.allclose(lr.V.T @ lr.V * grid.dmu, I, atol=1e-10))


def rel_l2(a, b) -> float:
    """||a - b|| / ||b||."""
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def glued(lrs, grids):
    """Full f and X of subdomains, left to right."""
    return (np.vstack([lr.full() for lr in lrs]),
            np.concatenate([g.X for g in grids]))


### Runs

def run(n=4, Nx=NX, Nmu=NMU, t_f=T_F, tol=TOL, inflow=beam, **kw):
    """setup + integrate of a small case, dt = 0.25 dx. kw: of setup or integrate."""
    subs = setup(Nx, Nmu, R0, n, **{k: kw.pop(k) for k in SETUP if k in kw})
    return integrate(subs, t_f, 0.25 / (Nx + 1), tol, inflow, progress=False, **kw)


def run_ranks(p, n=6, bounds=None, balance=None, **kw):
    """
    run on p fake ranks, joined by mpi.gather. bounds: the start split, default even.
    balance: kw of make_balancer, e.g. dict(strategy="split", every=10).
    """
    bounds = even_bounds(n, p) if bounds is None else bounds

    def fn(comm):
        bal = make_balancer(comm=comm, bounds=bounds, **balance) if balance else None
        mine = slice_of(bounds, comm.Get_rank())
        return gather(comm, run(n, comm=comm, balancer=bal, mine=mine, **kw))

    return run_procs(p, fn)[0]


@pytest.fixture(scope="session")
def ref_run():
    """run() with the defaults, computed once: do not change it."""
    return run()


### Fake ranks

class ThreadComm:
    """Fake communicator for p ranks, every rank runs in its own thread."""

    def __init__(self, rank, size, shared=None):
        self.rank, self.size, self.shared = rank, size, shared

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def _exchange(self, obj):
        """Every rank puts obj, every rank gets the list of all p."""
        sh = self.shared
        sh["buf"][self.rank] = obj
        sh["barrier"].wait()
        out = list(sh["buf"])
        sh["barrier"].wait()
        return out

    def allgather(self, obj):
        return self._exchange(obj)

    def gather(self, obj, root=0):
        out = self._exchange(obj)
        return out if self.rank == root else None

    def alltoall(self, send):
        """Rank j receives send[j] of every rank."""
        return [part[self.rank] for part in self._exchange(send)]

    def allreduce(self, x, op=None):
        vals = self._exchange(x)
        return max(vals) if op == MPI.MAX else sum(vals)

    def Sendrecv(self, sendbuf, dest, recvbuf, source):
        """As MPI Sendrecv with PROC_NULL, here all ranks call it together."""
        msgs = self._exchange((dest, np.array(sendbuf, copy=True)))
        if source != MPI.PROC_NULL:
            to, data = msgs[source]
            assert to == self.rank, f"rank {source} sent to {to}, not to {self.rank}"
            recvbuf[:] = data


def run_procs(p, fn, timeout=120):
    """fn(comm) on p fake ranks in parallel, the results by rank."""
    shared = dict(buf=[None] * p, barrier=threading.Barrier(p, timeout=timeout))
    results, errors = [None] * p, []

    def worker(rank):
        try:
            results[rank] = fn(ThreadComm(rank, p, shared))
        except BaseException as e:
            errors.append(e)
            shared["barrier"].abort()  # the other ranks do not wait forever

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(p)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return results


### Balancing: subdomains without a time loop

def synthetic(Nx=1024, Nmu=32, ranks=(20, 5, 5, 5), shared_V=False, seed=1):
    """
    Even split of [0, 1] into subdomains with random orthonormal factors of the
    given ranks and singular values 1 ... 1e-2 (kept by drop_basis with TOL).
    shared_V: all subdomains have the same angular basis.
    """
    rng = np.random.default_rng(seed)
    grids = [s.grid for s in setup(Nx, Nmu, R0, len(ranks))]
    dx, dmu = grids[0].dx, grids[0].dmu
    V0 = np.linalg.qr(rng.standard_normal((Nmu, max(ranks))))[0] / np.sqrt(dmu)
    lrs = []
    for g, r in zip(grids, ranks):
        U = np.linalg.qr(rng.standard_normal((g.Nx, r)))[0] / np.sqrt(dx)
        V = V0[:, :r].copy() if shared_V else \
            np.linalg.qr(rng.standard_normal((Nmu, r)))[0] / np.sqrt(dmu)
        lrs.append(LR(U, np.diag(np.logspace(0, -2, r)), V))
    return lrs, grids


def subs_of(lrs, grids, n_hist=3, seed=0, first=0):
    """Subdomains as integrate hands them to the balancer (copies)."""
    lrs, grids = copy.deepcopy(list(lrs)), copy.deepcopy(list(grids))
    return [Subdomain(lr, g, np.random.default_rng([seed, first + i]),
                      rank_hist=[R0] * (n_hist - 1) + [lr.r])
            for i, (lr, g) in enumerate(zip(lrs, grids))]


def add_busy(subs, seconds):
    """Pretend the subdomains were busy for these extra seconds."""
    for s, b in zip(subs, seconds):
        s.timer.times["PSI"] = s.timer.times.get("PSI", 0.0) + float(b)
