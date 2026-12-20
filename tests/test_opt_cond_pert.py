
import os

import numpy as np

from pytest import approx
from wannierberri.grid import Grid
from wannierberri import run
from .common import OUTPUT_DIR
from wannierberri.system import System_R


def test_opt_cond():
    from wannierberri.calculators.dynamic import (OpticalConductivity,
                                                  PertOpticalConductivity, PertOpticalConductivity_fsea_A,
                                                  PertOpticalConductivity_fsea_E, PertOpticalConductivity_fsurf)
    from wannierberri.calculators.static import DOS
    from wannierberri.symmetry.point_symmetry import transform_ident, transform_trans
    lam = 0.0001
    Efermi = np.array([-1])
    omega = np.linspace(0.1, 6.0, 20)
    kwargs_calc = dict(omega=omega, Efermi=Efermi, smr_fixed_width=0.01, kBT=0.025)
    kwargs_calc_pert = dict(kwargs_formula=dict(transformTR=transform_trans, transformInv=transform_ident), **kwargs_calc)
    kwargs_run = dict(fout_name=os.path.join(OUTPUT_DIR, "test_opt_cond_pert"), use_irred_kpt=False, symmetrize=False)
    from wannierberri.models import Haldane_ptb
    dhop1 = 1.
    dhop2 = -0.5
    dphi = 0.4
    ddelta = 2
    shiftE = 0.
    model = Haldane_ptb(hop1=1.0, hop2=0.1, phi=np.pi / 2, delta=0.8)
    model1 = Haldane_ptb(hop1=1.0 + dhop1 * lam, hop2=0.1 + dhop2 * lam, phi=np.pi / 2 + dphi * lam, delta=0.8 + ddelta * lam)
    system0 = System_R.from_pythtb(model)
    system1 = System_R.from_pythtb(model1)
    assert np.all(system0.rvec.iRvec == system1.rvec.iRvec)
    system1.set_R_mat('Ham', shiftE * np.eye(2) * lam, add=True, R=(0, 0, 0))
    pert = (system1.get_R_mat('Ham') - system0.get_R_mat('Ham')) / lam
    system0.set_R_mat('pertHam', pert, add=True)
    grid = Grid(system0, NKdiv=1, NKFFT=6)
    result_finite = run(system1, grid, calculators={"opt_cond": OpticalConductivity(**kwargs_calc)}, **kwargs_run)
    result_pert = run(system0, grid, calculators={"opt_cond": OpticalConductivity(**kwargs_calc),
                                                  "dos": DOS(Efermi=np.linspace(-3, 3, 10001), tetra=True),
                                                  "pert_opt_cond_A": PertOpticalConductivity_fsea_A(**kwargs_calc_pert),
                                                  "pert_opt_cond_E": PertOpticalConductivity_fsea_E(**kwargs_calc_pert),
                                                  "pert_opt_cond_fsurf": PertOpticalConductivity_fsurf(**kwargs_calc_pert),
        "pert_opt_cond": PertOpticalConductivity(**kwargs_calc_pert)}, **kwargs_run)
    result_findiff = (result_finite.results["opt_cond"].data[0] - result_pert.results["opt_cond"].data[0]) / lam
    result_pert_sum = result_pert.results["pert_opt_cond_A"].data[0] + result_pert.results["pert_opt_cond_E"].data[0] + result_pert.results["pert_opt_cond_fsurf"].data[0]
    result_pert_tot = result_pert.results["pert_opt_cond"].data[0]
    assert result_pert_tot == approx(result_pert_sum, abs=1e-8)
    # assert result_findiff == approx(result_pert_tot, rel=1e-2)

    from matplotlib import pyplot as plt
    plt.plot(result_pert.results["dos"].Energies[0], result_pert.results["dos"].data)
    plt.savefig(os.path.join(OUTPUT_DIR, "test_opt_cond_pert_dos.png"), dpi=300)
    fig, ax = plt.subplots(2, 4, figsize=(12, 12))
    for i in range(2):
        for j in range(2):
            for k, part in ((0, np.real), (1, np.imag)):
                ax[i, j + 2 * k].scatter(omega, part(result_findiff[:, i, j]), label="finite diff")
                ax[i, j + 2 * k].plot(omega, part(result_pert_tot[:, i, j]), label="perturbation")
                ax[i, j + 2 * k].plot(omega, part(result_pert.results["pert_opt_cond_A"].data[0, :, i, j]), label="perturbation A", linestyle="-.")
                ax[i, j + 2 * k].plot(omega, part(result_pert.results["pert_opt_cond_E"].data[0, :, i, j]), label="perturbation E", linestyle=":")
                ax[i, j + 2 * k].plot(omega, part(result_pert.results["pert_opt_cond_fsurf"].data[0, :, i, j]), label="perturbation fsurf", linestyle="--")
    for i in range(2):
        for j in range(2):
            for k in (0, 1):
                ax[i, j + 2 * k].set_title(f"{'Re' if k == 0 else 'Im'} {'xyz'[i]}{'xyz'[j]} ")
                ax[i, j + 2 * k].set_xlabel("omega")
                ax[i, j + 2 * k].set_ylabel("sigma")
                ax[i, j + 2 * k].grid()
                if (i, j, k) == (2, 2, 1):
                    ax[i, j + 2 * k].legend()
    # plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "test_opt_cond_pert.png"), dpi=300)
