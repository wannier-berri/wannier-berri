
import os

import numpy as np
import pytest
import copy

from pytest import approx
from wannierberri.grid import Grid
from wannierberri import run
from .common import OUTPUT_DIR
from wannierberri.system import System_R
from wannierberri.symmetry.point_symmetry import transform_ident, transform_trans_odd
from wannierberri.calculators.dynamic import (OpticalConductivity,
                                              PertOpticalConductivity, PertOpticalConductivity_fsea_A,
                                              PertOpticalConductivity_fsea_E,
                                              PertOpticalConductivity_fsurf,
                                              PertOpticalConductivity_fsurf1,
                                              PertOpticalConductivity_fsurf2
                                              )
from wannierberri.calculators.static import DOS



def get_systems_Haldane(lam):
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
    Efermi = np.array([-1, 0, 1])
    omega = np.linspace(0.1, 6.0, 20)
    return system0, system1, Efermi, omega


def get_hermitean_R(rvec, shape):
    pert = np.random.rand(*shape) + 1j * np.random.rand(*shape)
    pert = (pert + rvec.conj_XX_R(pert)) / 2
    return pert


def get_systems_dft(system, lam, pert="random"):
    system0 = copy.deepcopy(system)
    system1 = copy.deepcopy(system)
    if pert == "random":
        shape_H = system0.get_R_mat('Ham').shape
        shape_A = system0.get_R_mat('AA').shape
        pertHam = get_hermitean_R(system0.rvec, shape_H)
        pertA = get_hermitean_R(system0.rvec, shape_A)
        system1.set_R_mat('AA', pertA * lam, add=True)
        system0.set_R_mat('pertA', pertA)
        system1.set_R_mat('Ham', pertHam * lam, add=True)
        system0.set_R_mat('pertHam', pertHam)
    elif pert == "spin":
        S = system0.get_R_mat('SS')
        system0.set_R_mat('pertHam', S[..., 2])
        system1.set_R_mat('Ham', S[..., 2] * lam, add=True)

    Efermi = np.array([8.5, 9.0, 9.5])
    omega = np.linspace(0.2, 5.0, 20)
    # Efermi = np.array([9.0])
    # omega = np.array([1.23])
    return system0, system1, Efermi, omega







@pytest.mark.parametrize("plot", [False])  # Set to True to generate plots for visual inspection
@pytest.mark.parametrize("lam", [1e-5, 3e-6])
@pytest.mark.parametrize("system_type", ["Haldane", "dft", "dftspin"])
def test_opt_cond(plot, lam, system_type, system_Fe_gpaw_soc_z_R):
    if system_type == "Haldane":
        system0, system1, Efermi, omega = get_systems_Haldane(lam)
    elif system_type == "dft":
        system0, system1, Efermi, omega = get_systems_dft(system_Fe_gpaw_soc_z_R, lam)
    elif system_type == "dftspin":
        system0, system1, Efermi, omega = get_systems_dft(system_Fe_gpaw_soc_z_R, lam, pert="spin")
    symmetrize = (system_type == "dftspin")
    point_group = system0.pointgroup
    print(f"Point group for system_type={system_type}: {point_group}")
    kwargs_calc = dict(omega=omega, Efermi=Efermi, smr_fixed_width=0.01, kBT=0.025)
    kwargs_calc_pert = dict(kwargs_formula=dict(transformTR=transform_trans_odd, transformInv=transform_ident), **kwargs_calc)
    kwargs_run_0 = dict(fout_name=os.path.join(OUTPUT_DIR, "test_opt_cond_pert"), use_irred_kpt=symmetrize, symmetrize=symmetrize)
    kwargs_run_1 = dict(fout_name=os.path.join(OUTPUT_DIR, "test_opt_cond_pert"), use_irred_kpt=False, symmetrize=False)
    kwargs_calc = dict(omega=omega, Efermi=Efermi, smr_fixed_width=0.01, kBT=0.025)
    kwargs_calc_pert = dict(kwargs_formula=dict(transformTR=transform_trans_odd, transformInv=transform_ident), **kwargs_calc)
    if system_type == "dftspin":
        kwargs_calc_pert["component_pert"] = "z"
        kwargs_calc_pert["transformTR"] = transform_trans_odd
        kwargs_calc_pert["transformInv"] = transform_ident
    grid = Grid(system0, NKdiv=1, NKFFT=6)
    result_finite = run(system1, grid, calculators={"opt_cond": OpticalConductivity(**kwargs_calc)}, **kwargs_run_1)
    result_pert = run(system0, grid,
                      calculators={
                          "opt_cond": OpticalConductivity(**kwargs_calc),
                          "dos": DOS(Efermi=np.linspace(Efermi.min() - 3, Efermi.max() + 3, 10001), tetra=True),
                          "pert_opt_cond_A": PertOpticalConductivity_fsea_A(**kwargs_calc_pert),
                          "pert_opt_cond_E": PertOpticalConductivity_fsea_E(**kwargs_calc_pert),
                          "pert_opt_cond_fsurf": PertOpticalConductivity_fsurf(**kwargs_calc_pert),
                          "pert_opt_cond_fsurf1": PertOpticalConductivity_fsurf1(**kwargs_calc_pert),
                          "pert_opt_cond_fsurf2": PertOpticalConductivity_fsurf2(**kwargs_calc_pert),
                          "pert_opt_cond": PertOpticalConductivity(**kwargs_calc_pert)
                      },
                      **kwargs_run_0)
    for key, val in result_pert.results.items():
        print(f"Result key: {key}, shape: {val.data.shape} transformTR: {val.transformTR}, transformInv: {val.transformInv} component: {getattr(val, 'component', None)}")
    result_findiff = (result_finite.results["opt_cond"].data - result_pert.results["opt_cond"].data) / lam
    result_pert_sum = result_pert.results["pert_opt_cond_A"].data + result_pert.results["pert_opt_cond_E"].data + result_pert.results["pert_opt_cond_fsurf"].data
    result_pert_tot = result_pert.results["pert_opt_cond"].data
    result_pert_fsurf1 = result_pert.results["pert_opt_cond_fsurf1"].data
    result_pert_fsurf2 = result_pert.results["pert_opt_cond_fsurf2"].data
    assert np.allclose(result_pert_fsurf1 + result_pert_fsurf2, result_pert.results["pert_opt_cond_fsurf"].data, atol=1e-12), "Perturbation fsurf1 + fsurf2 does not match fsurf"

    if plot:
        from matplotlib import pyplot as plt
        plt.plot(result_pert.results["dos"].Energies[0], result_pert.results["dos"].data)
        plt.xlabel("Energy")
        plt.ylabel("DOS")
        plt.title(f"DOS for {system_type}")
        plt.savefig(os.path.join(OUTPUT_DIR, f"test_opt_cond_pert_{system_type}_dos.png"), dpi=300)
        for iEF, EF in enumerate(Efermi):
            figre, axre = plt.subplots(3, 3, figsize=(12, 12))
            figim, axim = plt.subplots(3, 3, figsize=(12, 12))
            for i in range(3):
                for j in range(3):
                    for k, part, ax in ((0, np.real, axre), (1, np.imag, axim)):
                        ax[i, j].scatter(omega, part(result_findiff[iEF, :, i, j]), label="finite diff")
                        ax[i, j].plot(omega, part(result_pert_tot[iEF, :, i, j]), label="perturbation")
                        ax[i, j].plot(omega, part(result_pert.results["pert_opt_cond_A"].data[iEF, :, i, j]), label="perturbation A", linestyle="-.")
                        ax[i, j].plot(omega, part(result_pert.results["pert_opt_cond_E"].data[iEF, :, i, j]), label="perturbation E", linestyle=":")
                        ax[i, j].plot(omega, part(result_pert.results["pert_opt_cond_fsurf"].data[iEF, :, i, j]), label="perturbation fsurf", linestyle="--")
            for i in range(3):
                for j in range(3):
                    for k in (0, 1):
                        ax = axre if k == 0 else axim
                        ax[i, j].set_title(f"{'Re' if k == 0 else 'Im'} {'xyz'[i]}{'xyz'[j]} ")
                        ax[i, j].set_xlabel("omega")
                        ax[i, j].set_ylabel("sigma")
                        ax[i, j].grid()
                        if (i, j) == (2, 2):
                            ax[i, j].legend()
            # plt.legend()
            figre.tight_layout()
            figim.tight_layout()
            figre.savefig(os.path.join(OUTPUT_DIR, f"test_opt_cond_{system_type}_EF={EF}_lam{lam}_pert_re.png"), dpi=300)
            figim.savefig(os.path.join(OUTPUT_DIR, f"test_opt_cond_{system_type}_EF={EF}_lam{lam}_pert_im.png"), dpi=300)


    prec = 1e-2 if system_type == "Haldane" else 2e-2
    for iEF, EF in enumerate(Efermi):
        data_max = max(np.max(np.abs(result_findiff[iEF, :, :, :])), np.max(np.abs(result_pert_tot[iEF, :, :, :])))
        assert result_pert_tot[iEF, :, :, :] == approx(result_pert_sum[iEF, :, :, :], abs=1e-8 * data_max), f"Perturbation sum does not match total perturbation for system_type={system_type}, lam={lam} and Efermi[{iEF}]={EF}"
        datamax_findiff = np.max(np.abs(result_findiff[iEF, :, :, :]))
        datamax_pert = np.max(np.abs(result_pert_tot[iEF, :, :, :]))
        abs_prec = prec * max(datamax_findiff, datamax_pert)
        mean_diff = np.mean(np.abs(result_findiff[iEF, :, :, :] - result_pert_tot[iEF, :, :, :]))
        assert mean_diff < abs_prec, f"Mean difference {mean_diff} exceeds absolute precision {abs_prec} for Efermi={EF}, lam={lam}, system_type={system_type}"
