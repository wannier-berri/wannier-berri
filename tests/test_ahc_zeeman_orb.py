import numpy as np
import pytest
from scipy.constants import angstrom, elementary_charge, hbar
from scipy.special import expit

import wannierberri as wb
from wannierberri.calculators.static import AHC, LFAHE_orb_fsurf
from wannierberri.data_K.data_K_R import Data_K_R
from wannierberri.formula.covariant import morb

from .test_dynamic_tetra import random_system


ZEEMAN_UNIT = elementary_charge * angstrom ** 2 / (2 * hbar)
AHC_UNIT = -elementary_charge ** 2 / (hbar * angstrom)


@pytest.mark.parametrize("external", [False, True], ids=["internal", "external"])
@pytest.mark.parametrize("override", [False, True], ids=["default", "override"])
def test_orbital_zeeman_matches_fixed_projector_ahc(external, override):
    model = random_system(seed=42)
    if external:
        model.force_internal_terms_only = False
        rng = np.random.default_rng(43)
        for key in ("AA", "BB", "CC"):
            matrix = rng.normal(size=(3, 3, 3)) + 1j * rng.normal(size=(3, 3, 3))
            model.set_R_mat(key, 0.2 * (matrix + matrix.swapaxes(0, 1).conj()), R=(0, 0, 0))
    grid = wb.Grid(model, NKdiv=1, NKFFT=1)
    # Test the kernel at one fixed point, not convergence of a BZ integral.
    data = Data_K_R(model, grid=grid, dK=np.zeros(3))
    energies = data.E_K[0]
    formula_kwargs = dict(external_terms=external)
    if external:
        # Use the single-band moment, not the moment-curvature product under test.
        formula = morb(data, **formula_kwargs)
        internal = morb(data, external_terms=False)
        band_moments = []
        for n in range(len(energies)):
            others = np.delete(np.arange(len(energies)), n)
            band_moments.append(formula.trace(0, [n], others))
        assert not np.allclose(band_moments[0], internal.trace(0, [0], np.arange(1, len(energies))))
        moments = -ZEEMAN_UNIT * np.array(band_moments)
    else:
        # Independent interband moment from the Cartesian Hamiltonian derivatives.
        velocity = data.Xbar("Ham", der=1)[0]
        pairs = velocity[..., [1, 2, 0]] * velocity.swapaxes(0, 1)[..., [2, 0, 1]]
        gaps = energies[None, :] - energies[:, None]
        np.fill_diagonal(gaps, np.inf)
        moments = 2 * ZEEMAN_UNIT * (pairs.imag / gaps[..., None]).sum(axis=1)

    custom = 1.7 * AHC_UNIT * ZEEMAN_UNIT
    override_kwargs = dict(constant_factor=custom) if override else {}
    mu, kbt = energies[1] + 0.08, 0.25
    dE = 1e-3
    jumps = []
    smeared = np.zeros((3, 3))
    for energy in energies:
        # The two-bin delta has unit area and is centered exactly on the band.
        # Weight its area with -f' at the actual band energy, as for the FD AHC.
        kwargs = dict(Efermi=energy + dE * np.array([-0.5, 0.5]),
                      kwargs_formula=formula_kwargs, save_mode="")
        ahc = AHC(**kwargs)(data).data
        jumps.append(ahc[1] - ahc[0])
        surface = LFAHE_orb_fsurf(**kwargs, **override_kwargs)(data).data
        occupation = expit((mu - energy) / kbt)
        smeared += dE * surface.sum(axis=0) * occupation * (1 - occupation) / kbt

    def shifted_ahc(axis, field):
        occupation = expit((mu - (energies - moments[:, axis] * field)) / kbt)
        return occupation @ np.array(jumps)

    def derivative(step):
        return np.column_stack([(shifted_ahc(axis, step) - shifted_ahc(axis, -step)) / (2 * step)
                                for axis in range(3)])

    coarse, fine = derivative(0.1), derivative(0.05)
    assert np.max(np.abs(fine)) > 1e-6
    np.testing.assert_allclose(coarse, fine, rtol=1e-6, atol=1e-8)
    scale = custom / (-AHC_UNIT * ZEEMAN_UNIT) if override else 1
    np.testing.assert_allclose(smeared, scale * fine, rtol=1e-6, atol=1e-8)
