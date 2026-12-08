"""
Shared helpers for the balancing tests (not collected by pytest).

ThreadComm / run_procs: the collective MPI calls (allgather, alltoall, allreduce,
Sendrecv) on fake ranks in threads, without mpirun.
"""
import copy
import threading

import numpy as np
from mpi4py import MPI

from DLR_rt.src.d1x1.balancing.state import Subdomain
from DLR_rt.src.d1x1.domains import integrate_serial, setup_domains
from DLR_rt.src.d1x1.inflow import beam
from DLR_rt.src.d1x1.lowrank import LR

TOL = 1e-7   # tol_sing_val = drop_tol of the runs, small enough for a rank > 5
EXACT = 1e-12


class ThreadComm:
    """Fake communicator for p ranks, every rank runs in its own thread."""

    def __init__(self, rank, size, shared):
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

    def alltoall(self, send):
        """Rank j receives send[j] of every rank."""
        return [part[self.rank] for part in self._exchange(send)]

    def allreduce(self, x, op=None):
        vals = self._exchange(x)
        return max(vals) if op == MPI.MAX else sum(vals)

    def Sendrecv(self, sendbuf, dest, recvbuf, source):
        """As MPI Sendrecv with PROC_NULL; here all ranks call it together."""
        msgs = self._exchange((dest, np.array(sendbuf, copy=True)))
        if source != MPI.PROC_NULL:
            to, data = msgs[source]
            assert to == self.rank, f"rank {source} sent to {to}, not to {self.rank}"
            recvbuf[:] = data

    def Barrier(self):
        self._exchange(None)


def run_procs(p, fn, timeout=10):
    """Run fn(comm) on p fake ranks in parallel, returns the results by rank."""
    shared = dict(buf=[None] * p, barrier=threading.Barrier(p, timeout=timeout))
    results, errors = [None] * p, []

    def worker(rank):
        try:
            results[rank] = fn(ThreadComm(rank, p, shared))
        except BaseException as e:
            errors.append(e)
            shared["barrier"].abort()  # do not let the other ranks wait forever

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(p)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return results


### Subdomains

def orthonormal(lr, g):
    return (np.allclose(lr.U.T @ lr.U * g.dx, np.eye(lr.r), atol=1e-10)
            and np.allclose(lr.V.T @ lr.V * g.dmu, np.eye(lr.r), atol=1e-10))


def l2(f, g):
    """Discrete L2 norm with the dx dmu weights."""
    return np.sqrt(np.sum(f**2) * g.dx * g.dmu)


def glued(lrs, grids):
    """Full f and X of a list of subdomains, left to right."""
    return (np.vstack([lr.full() for lr in lrs]),
            np.concatenate([g.X for g in grids]))


def glued_subs(subs):
    return glued([s.lr for s in subs], [s.grid for s in subs])


def synthetic(Nx=1024, Nmu=32, ranks=(20, 5, 5, 5), shared_V=False, seed=1):
    """
    Even split of [0, 1] with random orthonormal factors of the given ranks and
    singular values 1 ... 1e-2 (not touched by drop_basis with TOL). Cheap.
    shared_V: all subdomains have the same angular basis.
    """
    rng = np.random.default_rng(seed)
    grids = setup_domains(Nx, Nmu, 5, len(ranks))[0]
    V0 = np.linalg.qr(rng.standard_normal((Nmu, max(ranks))))[0] / \
        np.sqrt(grids[0].dmu)
    lrs = []
    for g, r in zip(grids, ranks):
        U = np.linalg.qr(rng.standard_normal((g.Nx, r)))[0] / np.sqrt(g.dx)
        V = V0[:, :r] if shared_V else \
            np.linalg.qr(rng.standard_normal((g.Nmu, r)))[0] / np.sqrt(g.dmu)
        lrs.append(LR(U, np.diag(np.logspace(0, -2, r)), V.copy()))
    return lrs, grids


def subs_of(lrs, grids, n_hist=3, seed=0, first=0):
    """Subdomains as integrate_mpi hands them to the balancer (deep copies)."""
    lrs, grids = copy.deepcopy(list(lrs)), copy.deepcopy(list(grids))
    return [Subdomain(lr, g, np.random.default_rng([seed, first + i]),
                      rank_hist=[5] * (n_hist - 1) + [lr.r])
            for i, (lr, g) in enumerate(zip(lrs, grids))]


def add_busy(subs, seconds):
    """Pretend the subdomains were busy for these extra seconds."""
    for s, b in zip(subs, seconds):
        s.timer.times["PSI"] = s.timer.times.get("PSI", 0.0) + float(b)


def run_serial(Nx, n_domains, t_f, Nmu=32):
    grids, lrs, rngs = setup_domains(Nx, Nmu, 5, n_domains)
    return integrate_serial(lrs, grids, rngs,
                            t_f, 0.25 / (Nx + 1), TOL, TOL, inflow=beam,
                            progress=False)
