"""
MPI parts of the 1x1d domain decomposition: the edge exchange and gathering.

Every rank holds a contiguous block of subdomains, between ranks only one row of
length Nmu per side is exchanged. The time loop is solver.integrate:

    mine = slice_of(even_bounds(n, comm.Get_size()), comm.Get_rank())
    local = integrate(setup(Nx, Nmu, r0, n, mine=mine), t_f, dt, comm=comm)
    res = gather(comm, local)  # rank 0, None elsewhere
"""
import os

# BLAS and LAPACK to 1 thread per MPI rank, has to be set before numpy is imported
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

from DLR_rt.src.d1x1.result import RunResult  # noqa: E402


class Halo:
    """Edge rows of a rank's block to and from its neighbours, one row (Nmu) per side."""

    def __init__(self, comm, Nmu: int, timer):
        rank, p = comm.Get_rank(), comm.Get_size()
        self.comm, self.timer, self.waited = comm, timer, 0.0
        self.left = rank - 1 if rank > 0 else MPI.PROC_NULL
        self.right = rank + 1 if rank < p - 1 else MPI.PROC_NULL
        self.from_left, self.from_right = np.empty(Nmu), np.empty(Nmu)

    def exchange(self, subs, overlap: bool = False):
        """
        Send the outer rows, receive the neighbours'. Returns (left, right, wait):
        the received rows (None at the physical boundary) and, with overlap, wait()
        that blocks until they have arrived (the waiting is not busy time).
        """
        c, wait, self.waited = self.comm, None, 0.0
        with self.timer("exchange"):
            send_r, send_l = subs[-1].lr.last_row(), subs[0].lr.first_row()
            if overlap:  # tag 0: travels right, tag 1: travels left
                reqs = [c.Irecv(self.from_left, source=self.left, tag=0),
                        c.Irecv(self.from_right, source=self.right, tag=1),
                        c.Isend(send_r, dest=self.right, tag=0),
                        c.Isend(send_l, dest=self.left, tag=1)]

                def wait(bufs=(send_r, send_l)):  # bufs: alive until Waitall
                    t0 = perf_counter()
                    with self.timer("exchange"):
                        MPI.Request.Waitall(reqs)
                    self.waited += perf_counter() - t0
            else:
                c.Sendrecv(send_r, dest=self.right, recvbuf=self.from_left,
                           source=self.left)
                c.Sendrecv(send_l, dest=self.left, recvbuf=self.from_right,
                           source=self.right)
        return (None if self.left == MPI.PROC_NULL else self.from_left,
                None if self.right == MPI.PROC_NULL else self.from_right, wait)


def gather(comm, res: RunResult, root: int = 0) -> RunResult | None:
    """All subdomains and processes on root (left to right), None elsewhere."""
    parts = comm.gather(res, root=root)
    if comm.Get_rank() != root:
        return None
    return RunResult(
        subs=[s for p in parts for s in p.subs], time=res.time,
        procs=[q for p in parts for q in p.procs],
        owner=[o for p in parts for o in p.owner],
        runtime=max(p.runtime for p in parts),
        snap_t=res.snap_t,
        snap_f=[np.concatenate(fs) for fs in zip(*(p.snap_f for p in parts))],
        balance=res.balance)
