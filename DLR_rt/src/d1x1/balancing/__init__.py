"""
Dynamic load balancing of the 1x1d domain decomposition, three strategies, all
driven by the measured busy time of the subdomains:

    reassign   move whole subdomains between the ranks       (bit-identical)
    split      split expensive subdomains, then reassign
    shift      move grid rows across the rank interfaces

    bal = make_balancer("split", comm, bounds, every=50, drop_tol=1e-7)
    local = integrate(subs, t_f, dt, comm=comm, balancer=bal)

Pure helpers without MPI: partition (bounds), costmodel, geometry.
The balancers are imported lazily, so the pure helpers work without mpi4py.
"""
STRATEGIES = ("reassign", "split", "shift")


def make_balancer(strategy: str, comm, bounds, **kw):
    """A new balancer of the given strategy, kw are its parameters."""
    from DLR_rt.src.d1x1.balancing.reassign import ReassignBalancer
    from DLR_rt.src.d1x1.balancing.shift import ShiftBalancer
    from DLR_rt.src.d1x1.balancing.split import SplitBalancer

    classes = dict(reassign=ReassignBalancer, split=SplitBalancer, shift=ShiftBalancer)
    assert strategy in classes, f"Unknown strategy {strategy}"
    return classes[strategy](comm, bounds, **kw)
