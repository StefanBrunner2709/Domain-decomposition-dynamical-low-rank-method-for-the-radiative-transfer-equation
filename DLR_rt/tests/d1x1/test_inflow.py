"""Tests for DLR_rt/src/d1x1/inflow.py."""
import numpy as np
import pytest

from DLR_rt.src.d1x1.inflow import INFLOWS, beam, pulse, tanh, two_beam

MU = np.linspace(-1, 1, 32)


@pytest.mark.parametrize("name", INFLOWS)
def test_shape_and_zero_at_t0(name):
    """Both sides of shape (Nmu,), 0 at t = 0 like the initial condition f = 0."""
    left, right = INFLOWS[name](0.5, MU)
    assert left.shape == right.shape == MU.shape
    left, right = INFLOWS[name](0.0, MU)
    np.testing.assert_allclose([left, right], 0.0, atol=1e-3)


def test_tanh_everywhere():
    left, right = tanh(0.7, MU)
    assert np.array_equal(left, np.full(len(MU), np.tanh(0.7)))
    assert np.array_equal(right, left) and right is not left


def test_beam_only_in_its_cone():
    left, right = beam(1.0, MU, mu_min=0.8)
    assert np.all(left[MU <= 0.8] == 0.0) and np.all(left[MU > 0.8] > 0.99)
    assert not right.any()
    narrow = INFLOWS["sharp_beam"](1.0, MU)[0]
    assert 0 < np.count_nonzero(narrow) < np.count_nonzero(left)


def test_two_beam_symmetric():
    left, right = two_beam(1.0, MU)
    np.testing.assert_array_equal(left, right[::-1])


def test_pulse_switches_on_and_off():
    assert pulse(0.0, MU)[0].max() == 0.0
    assert pulse(0.1, MU, t_off=0.2)[0].max() > 0.9
    assert pulse(1.0, MU, t_off=0.2)[0].max() < 1e-6
