import numpy as np
import pytest

from wannierberri.result import EnergyResult
from wannierberri.smoother import GaussianSmoother


def test_set_smoother_invalidates_cached_data():
    energy = np.linspace(-1, 1, 11)
    data = energy ** 2
    result = EnergyResult(energy, data)
    before = result.dataSmooth.copy()
    smoother = GaussianSmoother(energy, 0.4)
    result.set_smoother(smoother)
    expected = EnergyResult(energy, data, smoothers=[smoother]).dataSmooth
    assert not np.allclose(before, expected)
    np.testing.assert_allclose(result.dataSmooth, expected)


def test_add_invalidates_cached_data():
    energy = np.linspace(-1, 1, 11)
    smoother = GaussianSmoother(energy, 0.4)
    left = EnergyResult(energy, energy ** 2, smoothers=[smoother])
    right = EnergyResult(energy, 1 + energy ** 4, smoothers=[smoother])
    before = left.dataSmooth.copy()
    expected = (left + right).dataSmooth
    left.add(right)
    assert not np.allclose(before, expected)
    np.testing.assert_allclose(left.dataSmooth, expected)


@pytest.mark.parametrize("first_axis_identity", [False, True])
def test_energy_axis_smoothers_compose(first_axis_identity):
    e = np.linspace(-1, 1, 11)
    omega = np.linspace(0, 2, 9)
    data = e[:, None] ** 2 * omega[None, :] ** 2
    smooth_e = None if first_axis_identity else GaussianSmoother(e, 0.4)
    smooth_omega = GaussianSmoother(omega, 0.5)

    result = EnergyResult([e, omega], data, smoothers=[smooth_e, smooth_omega])

    expected = smooth_omega(data, axis=1)
    if smooth_e is not None:
        expected = smooth_e(expected, axis=0)
        assert not np.allclose(expected, smooth_e(data, axis=0))
    else:
        assert not np.allclose(expected, data)
    np.testing.assert_allclose(result.dataSmooth, expected)
