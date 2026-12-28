""" 
MPI parts of the 2x1d domain decomposition: exchange, gathering, ownership


    comm = MPI.COMM_WORLD
    local = integrate(problem, grids, t_f, dt, tol, comm=comm)
    res = gather(comm, local)          # everything on process 0, None elsewhere

One step on every process, for all its own subdomains:

    phase       communication            work per subdomain
    x           left, right edges        add_basis, sweep "x", drop_basis
    y           bottom, top edges        add_basis, sweep "y", drop_basis
    collision   none                     K, S and L step

Only the edges between subdomains of different processes are sent, as K and V. The
result is the same as in a serial run, bit by bit.

    mpirun -n 4 python -m DLR_rt.src.d2x1.mpi lattice 84    # timed run
    python -m DLR_rt.src.d2x1.mpi                           # plot of the ownership
"""
import os 

# BLAS and LAPACK 1 thread per MPI process
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  
from mpi4py import MPI  

from DLR_rt.src.d2x1.solver import Result, neighbour 

def distribute(grids, p: int) -> list[int]:
    """ 
    owner[k]: the process fo subdomain k, so that all have about as many grid points

    The subdomains in a row, k = 0, 1, ..., are cut into p parts of the same size.
    A subdomain belongs to the part its middle is in.

    A example 5 equals ones on p = 2
        |  0  |  1  |  2  |  3  |  4  |
        |  process 0  |  process 1   |      ->  [0, 0, 1, 1, 1]
    """
    points = np.array([g.Nx * g.Ny for g in grids])
    middle = np.cumsum(points) - points / 2
    return (middle * p // points.sum()).astype(int).tolist()

class Halo:
    """ 
    Halo exchange for the edges of the subdomains around the own ones,
    taken from other processes
    """
    def __init__(self, comm, grids, nx: int):
        self.comm, self.nx, self.ny = comm, nx, len(grids) // nx
        self.owner = distribute(grids, comm.Get_size())
        self.own = [k for k, q in enumerate(self.owner) if q == comm.Get_rank()]

    def exchange(self, edges: dict) -> dict:
        """ 
        Send the own edges {(k, side): Edge} to the processes that need them and 
        return theirs. One message per process, with all edges for it.
        """
        # 1. Sort the edgesby the processes of the subdomain they touch
        send = {}
        for (k, side), e in edges.items():
            b = neighbour(k, side, self.nx, self.ny)
            if b is not None and self.owner[b] != self.comm.Get_rank():
                send.setdefault(self.owner[b], {})[k, side] = e

        # 2. Whenever somebody gets edges from the process it can also send 
        # stuff, meaning the workers donw wait for each other in a circle
        requests = [self.comm.isend(part, dest=q) for q, part in send.items()]
        received = {}
        for q in send:
            received |= self.comm.recv(source=q)
        MPI.Request.waitall(requests)
        return received

def gather(comm, res: Result) -> Result | None:
    """ 
    All subdomains on process 0, None elsewhere
    """
    parts = comm.gather((res.lrs, res.ranks))
    if comm.Get_rank() != 0:
        return None
    lrs, ranks = {}, {}
    for part_lrs, part_ranks in parts:  # process by process, so k = 0, 1, 2, ...
        lrs |= part_lrs
        ranks |= part_ranks
    return Result(res.grids, lrs, res.nx, res.time, ranks)

if __name__ == "__main__":
    import sys
    import matplotlib.pyplot as plt 

    from DLR_rt.src.d2x1.problems import PROBLEMS
    from DLR_rt.src.d2x1.solver import integrate
    from DLR_rt.paths import plots_dir 

    if len(sys.argv) > 1:  # timed run: problem and N
        comm = MPI.COMM_WORLD
        problem, N = PROBLEMS[sys.argv[1]], int(sys.argv[2])
        comm.Barrier()
        start = MPI.Wtime()
        local = integrate(problem, problem.grids(N, N, 32), 0.3, 0.5 / N, 1e-5, comm=comm)
        seconds = comm.reduce(MPI.Wtime() - start, op=MPI.MAX)
        res = gather(comm, local)
        if res is not None:
            print(f"{comm.Get_size()} processes: {seconds:.2f} s, "
                  f"mean density {res.rho().mean()}")
    else:  # which process owns which subdomain: one colour and number per process
        p = 4 # number of processes
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
        for ax, (name, problem) in zip(axes, PROBLEMS.items()):
            grids = problem.grids(280, 280, 16)
            for g, rank in zip(grids, distribute(grids, p)):
                x0, y0 = g.X[0] - g.dx / 2, g.Y[0] - g.dy / 2
                ax.add_patch(plt.Rectangle((x0, y0), g.Nx * g.dx, g.Ny * g.dy,
                                           fc=f"C{rank % 10}", ec="k", lw=0.5,
                                           alpha=0.5))
                ax.text(g.X.mean(), g.Y.mean(), rank, ha="center", va="center", fontsize=9)
            ax.set(title=name, xlabel="$x$", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        axes[0].set_ylabel("$y$")
        fig.tight_layout()
        path = plots_dir() / "mpi_2x1d_distribution.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved {path}")
