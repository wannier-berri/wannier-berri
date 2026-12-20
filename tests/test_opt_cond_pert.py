
import os

import numpy as np
import copy

from pytest import approx
from wannierberri.grid import Grid
from wannierberri import run
from .common import OUTPUT_DIR


def test_opt_cond(system_Chiral_left):
    from wannierberri.calculators.dynamic import (OpticalConductivity,
                                                  PertOpticalConductivity, PertOpticalConductivity_fsea_A,
                                                  PertOpticalConductivity_fsea_E, PertOpticalConductivity_fsurf)
    from wannierberri.symmetry.point_symmetry import transform_ident, transform_trans
    lam = 0.01
    Efermi = np.array([0])
    omega = np.linspace(0.1, 4.0, 20)
    kwargs_calc = dict(omega=omega, Efermi=Efermi, smr_fixed_width=0.01, kBT=0.025)
    kwargs_calc_pert = dict(kwargs_formula=dict(transformTR=transform_trans, transformInv=transform_ident), **kwargs_calc)
    kwargs_run = dict(fout_name=os.path.join(OUTPUT_DIR, "test_opt_cond_pert"), use_irred_kpt=False, symmetrize=False)
    system0 = copy.deepcopy(system_Chiral_left)
    system_pert = copy.deepcopy(system_Chiral_left)
    shape = system0.get_R_mat('Ham').shape
    pert = np.random.random(shape) + 1j * np.random.random(shape)
    pert += system0.rvec.conj_XX_R(pert)
    system0.set_R_mat('pertHam', pert)
    system_pert.set_R_mat('Ham', pert * lam, add=True)
    grid = Grid(system0, NKdiv=1, NKFFT=6)
    result_finite = run(system_pert, grid, calculators={"opt_cond": OpticalConductivity(**kwargs_calc)}, **kwargs_run)
    result_pert = run(system0, grid, calculators={"opt_cond": OpticalConductivity(**kwargs_calc),
                                                  "pert_opt_cond_A": PertOpticalConductivity_fsea_A(**kwargs_calc_pert),
                                                  "pert_opt_cond_E": PertOpticalConductivity_fsea_E(**kwargs_calc_pert),
                                                  "pert_opt_cond_fsurf": PertOpticalConductivity_fsurf(**kwargs_calc_pert),
        "pert_opt_cond": PertOpticalConductivity(**kwargs_calc_pert)}, **kwargs_run)
    result_findiff = (result_finite.results["opt_cond"].data - result_pert.results["opt_cond"].data) / lam
    result_pert_sum = result_pert.results["pert_opt_cond_A"].data + result_pert.results["pert_opt_cond_E"].data + result_pert.results["pert_opt_cond_fsurf"].data
    result_pert_tot = result_pert.results["pert_opt_cond"].data
    assert result_pert_tot == approx(result_pert_sum, abs=1e-8)
    assert result_findiff == approx(result_pert_tot, rel=1e-2)
