"""Tests for DLR_rt/src/d1x1/balancing/partition.py."""
import itertools

import numpy as np
import pytest

from DLR_rt.src.d1x1.balancing.partition import (
    _probe,
    balanced_bounds,
    block_costs,
    even_bounds,
    imbalance,
    max_block,
    owners,
    slice_of,
)

W = np.array([1, 1, 1, 1, 50, 60, 1, 1, 1, 1], dtype=float)


def best_possible(w, p) -> float:
    """Smallest maximum block of all contiguous splits, by brute force."""
    n = len(w)
    return min(max_block(w, [0, *cuts, n])
               for cuts in itertools.combinations(range(1, n), p - 1))


### Splits

@pytest.mark.parametrize("n, p, sizes", [
    (4, 4, [1, 1, 1, 1]), (8, 4, [2, 2, 2, 2]), (10, 4, [3, 3, 2, 2]), (3, 1, [3])])
def test_even_bounds(n, p, sizes):
    bounds = even_bounds(n, p)
    assert bounds[0] == 0 and bounds[-1] == n
    assert [len(range(n)[slice_of(bounds, k)]) for k in range(p)] == sizes


def test_even_bounds_too_many_processes():
    with pytest.raises(AssertionError):
        even_bounds(2, 4)


@pytest.mark.parametrize("bounds, expected", [
    ([0, 2, 5], [0, 0, 1, 1, 1]), ([0, 1, 2, 3], [0, 1, 2]), ([0, 4], [0, 0, 0, 0])])
def test_owners(bounds, expected):
    assert owners(bounds).tolist() == expected


### Cost of a split

def test_block_costs_and_imbalance():
    assert block_costs(W, [0, 5, 6, 9, 10]).tolist() == [54.0, 60.0, 3.0, 1.0]
    assert max_block(W, [0, 5, 6, 9, 10]) == 60.0   # optimal
    assert max_block(W, [0, 3, 6, 8, 10]) == 111.0  # even: 1 + 50 + 60 together
    assert imbalance(np.ones(8), even_bounds(8, 4)) == 1.0
    assert imbalance(W, [0, 3, 6, 8, 10]) == pytest.approx(111 / (118 / 4))


### Balanced splits

def test_probe():
    prefix = np.concatenate(([0.0], np.cumsum(W)))
    assert _probe(prefix, 4, 60) == [0, 5, 6, 9, 10]
    assert _probe(prefix, 4, 59) is None


def test_balanced_example():
    assert balanced_bounds(W, 4) == [0, 5, 6, 9, 10]
    assert balanced_bounds(np.ones(12), 4) == even_bounds(12, 4)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("n, p", [(8, 3), (12, 4), (16, 5), (9, 9), (7, 1)])
def test_balanced_is_optimal(seed, n, p):
    """The bisection finds a split as good as the best of all splits."""
    w = np.random.default_rng(seed).lognormal(size=n)
    bounds = balanced_bounds(w, p)
    assert len(bounds) == p + 1 and bounds[0] == 0 and bounds[-1] == n
    assert all(a < b for a, b in zip(bounds, bounds[1:]))
    assert max_block(w, bounds) == pytest.approx(best_possible(w, p), rel=1e-9)
