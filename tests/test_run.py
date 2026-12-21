"""Test `wberri.run function"""
from functools import lru_cache
import os

import numpy as np
import pytest
from pytest import approx

import wannierberri as wberri
from wannierberri import calculators as calc
from wannierberri.smoother import FermiDiracSmoother
from wannierberri.result import EnergyResult
from wannierberri.symmetry.point_symmetry import transform_odd_trans_102
from wannierberri.data_K.data_K_R import Data_K_R

from .common import OUTPUT_DIR_RUN, OUTPUT_DIR, REF_DIR_INTEGRATE
from .common_comparers import compare_quant
from .common_systems import (
    Efermi_Fe,
    Efermi_Fe_FPLO,
    Efermi_GaAs,
    Efermi_Haldane,
    Efermi_CuMnAs_2d,
    Efermi_Chiral,
    Efermi_Te_gpaw,
    Efermi_Te_qe,
    Efermi_Si,
    omega_chiral,
    omega_phonon,
    mass_kp_iso
)

grid_param_Fe = {
    'NK': [4, 4, 4],
    'NKFFT': [2, 2, 2]
}


@pytest.fixture
def check_run(compare_any_result):
    def _inner(
            system,
            calculators={},
            fout_name="berry",
            compare_zero=False,
            adpt_num_iter=0,
            grid_param={
                'NK': [6, 6, 6],
                'NKFFT': [3, 3, 3]
            },
            grid=None,
            use_symmetry=False,
            suffix="",
            suffix_ref="",
            extra_precision={},
            precision=-1e-8,
            do_not_compare=False,
            skip_compare=[],
            transformTR=None,
            transformInv=None,
            **kwargs_run
    ):

        if grid is None:
            grid = wberri.Grid(system=system, **grid_param)

        kwargs_run_default = dict(
            parallel=False,
            adpt_num_iter=adpt_num_iter,
            use_irred_kpt=use_symmetry,
            dump_results=False,
            symmetrize=use_symmetry,
            parameters_K={},
            fout_name=os.path.join(OUTPUT_DIR_RUN, fout_name),
            suffix=suffix,
            allow_restart=False,
            file_Klist_path=None,
            restart=False
        )
        kwargs_run_default.update(kwargs_run)


        result = wberri.run(
            system,
            grid=grid,
            calculators=calculators,
            **kwargs_run_default
        )

        if do_not_compare:
            return result  # compare result externally

        if len(suffix) > 0:
            suffix = "-" + suffix
        if len(suffix_ref) > 0:
            suffix_ref = "-" + suffix_ref

        for quant in calculators.keys():
            print(quant, skip_compare)
            if quant not in skip_compare:
                prec = extra_precision[quant] if quant in extra_precision else precision
                compare_any_result(
                    fout_name,
                    quant + suffix,
                    adpt_num_iter,
                    suffix_ref=compare_quant(quant) + suffix_ref,
                    compare_zero=compare_zero,
                    precision=prec,
                    result_type=resultType(quant),
                    transformTR=transformTR,
                    transformInv=transformInv
                )

        return result

    return _inner


calculators_Fe = {
    'ahc': calc.static.AHC,
    'ahc_test': calc.static.AHC_test,
    'conductivity_ohmic': calc.static.Ohmic_FermiSea,
    'conductivity_ohmic_fsurf': calc.static.Ohmic_FermiSurf,
    'Morb': calc.static.Morb,
    'Morb_test': calc.static.Morb_test,
    'dos': calc.static.DOS,
    'cumdos': calc.static.CumDOS,
    'spin': calc.static.Spin,
}

calculators_phonons = {
    'dos': calc.static.DOS,
    'cumdos': calc.static.CumDOS,
}

calculators_GaAs_internal = {
    'dos': calc.static.DOS,
    'cumdos': calc.static.CumDOS,
    'conductivity_ohmic': calc.static.Ohmic_FermiSea,
}

calculators_Haldane = {
    'dos': calc.static.DOS,
    'ahc': calc.static.AHC,
    'conductivity_ohmic': calc.static.Ohmic_FermiSea,
}

calculators_Te = {
    'dos': calc.static.DOS,
    'cumdos': calc.static.CumDOS,
    'berry_dipole': calc.static.NLAHC_FermiSea,
}

calculators_Te_all = {
    'dos': calc.static.DOS,
    'cumdos': calc.static.CumDOS,
    'berry_dipole': calc.static.NLAHC_FermiSea,
    'GME_orb_FermiSurf': calc.static.GME_orb_FermiSurf,
    'GME_orb_FermiSea': calc.static.GME_orb_FermiSea,
    'GME_orb_FermiSea_test': calc.static.GME_orb_FermiSea_test,
    'BerryDipole_FermiSea': calc.static.BerryDipole_FermiSea,
    'BerryDipole_FermiSea_test': calc.static.BerryDipole_FermiSea_test,
    'NLDrude_FermiSea': calc.static.NLDrude_FermiSea,
    'NLDrude_FermiSurf': calc.static.NLDrude_FermiSurf,
    'NLDrude_Fermider2': calc.static.NLDrude_Fermider2,
    'eMChA_FermiSurf': calc.static.eMChA_FermiSurf,
    'NLDrude_Zeeman_spin': calc.static.NLDrude_Zeeman_spin,
    'NLDrude_Zeeman_orb': calc.static.NLDrude_Zeeman_orb,
    'LFAHE_spin_fsea': calc.static.LFAHE_spin_fsea,
    'LFAHE_spin_fsurf': calc.static.LFAHE_spin_fsurf,
}


calculators_CuMnAs_2d = {
    'dos': calc.static.DOS,
    'cumdos': calc.static.CumDOS,
    'conductivity_ohmic': calc.static.Ohmic_FermiSea,
    'Hall_morb_fsurf': calc.static.LFAHE_orb_fsurf,
    'Hall_classic_fsurf': calc.static.Hall_classic_FermiSea,
}

smoother_Chiral = FermiDiracSmoother(Efermi_Chiral, T_Kelvin=1200, maxdE=8)

parameters_Chiral_optical = dict(
    Efermi=Efermi_Chiral, omega=omega_chiral, smr_fixed_width=0.20, smr_type="Gaussian")

parameters_Chiral_shiftcurrent = dict(sc_eta=0.1)

calculators_Chiral = {
    'conductivity_ohmic': calc.static.Ohmic_FermiSea(Efermi=Efermi_Chiral, smoother=smoother_Chiral),
    'conductivity_ohmic_fsurf': calc.static.Ohmic_FermiSurf(Efermi=Efermi_Chiral),
    'berry_dipole': calc.static.BerryDipole_FermiSea(Efermi=Efermi_Chiral, use_factor=False, smoother=smoother_Chiral),
    'berry_dipole_fsurf': calc.static.BerryDipole_FermiSurf(Efermi=Efermi_Chiral, use_factor=False),
    'ahc': calc.static.AHC(Efermi=Efermi_Chiral, smoother=smoother_Chiral),
    'Der3E': calc.static.NLDrude_FermiSea(Efermi=Efermi_Chiral),
    'Hall_classic_fsurf': calc.static.Hall_classic_FermiSurf(Efermi=Efermi_Chiral),
    'Hall_classic': calc.static.Hall_classic_FermiSea(Efermi=Efermi_Chiral),
    'dos': calc.static.DOS(Efermi=Efermi_Chiral),
    'cumdos': calc.static.CumDOS(Efermi=Efermi_Chiral),
    'opt_conductivity': wberri.calculators.dynamic.OpticalConductivity(**parameters_Chiral_optical),
    'opt_shiftcurrent': wberri.calculators.dynamic.ShiftCurrent(**parameters_Chiral_shiftcurrent,
                                                                **parameters_Chiral_optical),
    'jdos': wberri.calculators.dynamic.JDOS(**parameters_Chiral_optical),
}


@lru_cache(maxsize=None)
def get_calculators_sdct(implementation=1):
    if implementation == 1:
        import wannierberri.calculators.sdct as sdct
    else:
        raise ValueError("Invalid implementation number")
    return {
        'SDCT_sym_sea_I': sdct.SDCT_sym_sea_I,
        'SDCT_sym_sea_II': sdct.SDCT_sym_sea_II,
        'SDCT_asym_sea_I': sdct.SDCT_asym_sea_I,
        'SDCT_asym_sea_II': sdct.SDCT_asym_sea_II,
        'SDCT_asym_surf_I': sdct.SDCT_asym_surf_I,
        'SDCT_asym_surf_II': sdct.SDCT_asym_surf_II,
        'SDCT_sym_surf_I': sdct.SDCT_sym_surf_I,
        'SDCT_sym_surf_II': sdct.SDCT_sym_surf_II,
        'SDCT_sym': sdct.SDCT_sym,
        'SDCT_asym': sdct.SDCT_asym,
    }



calculators_Chiral_tetra = {
    'conductivity_ohmic': calc.static.Ohmic_FermiSea(Efermi=Efermi_Chiral, tetra=True),
    'conductivity_ohmic_fsurf': calc.static.Ohmic_FermiSurf(Efermi=Efermi_Chiral, tetra=True),
    'berry_dipole': calc.static.BerryDipole_FermiSea(Efermi=Efermi_Chiral, tetra=True, use_factor=False),
    'berry_dipole_fsurf': calc.static.BerryDipole_FermiSurf(Efermi=Efermi_Chiral, tetra=True, use_factor=False),
    'ahc': calc.static.AHC(Efermi=Efermi_Chiral, tetra=True),
    'Der3E': calc.static.NLDrude_FermiSea(Efermi=Efermi_Chiral, tetra=True),
    'Hall_classic_fsurf': calc.static.Hall_classic_FermiSurf(Efermi=Efermi_Chiral, tetra=True),
    'Hall_classic': calc.static.Hall_classic_FermiSea(Efermi=Efermi_Chiral, tetra=True),
    'dos': calc.static.DOS(Efermi=Efermi_Chiral, tetra=True),
    'cumdos': calc.static.CumDOS(Efermi=Efermi_Chiral, tetra=True),
    'spin': wberri.calculators.static.Spin(Efermi=Efermi_Chiral, tetra=True),
}

Efermi_Chiral_half = Efermi_Chiral[:len(Efermi_Chiral) // 2]
calculators_Chiral_half = {
    'dos': calc.static.DOS(Efermi=Efermi_Chiral_half, tetra=False),
    'cumdos': calc.static.CumDOS(Efermi=Efermi_Chiral_half, tetra=False),
}

calculators_Chiral_tetra_half = {
    'dos': calc.static.DOS(Efermi=Efermi_Chiral_half, tetra=True),
    'cumdos': calc.static.CumDOS(Efermi=Efermi_Chiral_half, tetra=True),
}


def resultType(quant):
    if quant in []:  # in future - add other options (tabulateresult)
        pass
    else:
        return EnergyResult


def test_TabulatorAll_fail():
    with pytest.raises(ValueError):
        calc.TabulatorAll(
            {
                "Energy": calc.tabulate.Energy(),  # yes, in old implementation degen_thresh was applied to qunatities,
                # but not to energies
                "V": calc.tabulate.Velocity(ibands=[5, 6]),
            },
            ibands=[5, 6, 7, 8])


def test_Fe(check_run, system_Fe_W90, compare_any_result, compare_fermisurfer):
    param = {'Efermi': Efermi_Fe}
    param_tab = {'degen_thresh': 5e-2}
    calculators = {k: v(**get_param_FFrotAA(param, k)) for k, v in calculators_Fe.items()}
    calculators["tabulate"] = calc.TabulatorAll(
        {
            "Energy": calc.tabulate.Energy(),  # yes, in old implementation degen_thresh was applied to qunatities,
            # but not to energies
            "V": calc.tabulate.Velocity(**param_tab),
            "Der_berry": calc.tabulate.DerBerryCurvature(**param_tab),
            "berry": calc.tabulate.BerryCurvature(ibands=[5, 6, ], **param_tab),
            'spin': calc.tabulate.Spin(**param_tab),
            'spin_berry': calc.tabulate.SpinBerry(**param_tab),
            'morb': calc.tabulate.OrbitalMoment(**param_tab),
            'Der_morb': calc.tabulate.DerOrbitalMoment(**param_tab),
        },
        ibands=[5, 6],
        save_mode="bin")

    parameters_optical = dict(
        Efermi=np.array([17.0, 18.0]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian")

    calculators['opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)
    calculators['opt_SHCqiao'] = wberri.calculators.dynamic.SHC(SHC_type="qiao", **parameters_optical)
    calculators['opt_SHCryoo'] = wberri.calculators.dynamic.SHC(SHC_type="ryoo", **parameters_optical)

    result = check_run(
        system_Fe_W90,
        calculators,
        grid_param=grid_param_Fe,
        fout_name="Fe_W90",
        extra_precision={"Morb": -1e-6},
        skip_compare=['tabulate', 'opt_conductivity', 'opt_SHCqiao', 'opt_SHCryoo'])

    for quant in 'opt_conductivity', 'opt_SHCryoo', 'opt_SHCryoo':
        compare_any_result(
            "Fe_W90",
            quant,
            0,
            suffix_ref=quant,
            precision=-1e-8,
            result_type=EnergyResult)

    extra_precision = {'Morb': 1e-6, 'Der_berry': 5e-8}
    npz_tabulate = os.path.join(OUTPUT_DIR_RUN, "Fe_W90-tabulate.npz")
    npz_tabulate_ref = os.path.join(REF_DIR_INTEGRATE, "Fe_W90-tabulate.npz")

    for quant, comp in [("berry", "z"), ("Der_berry", "xx"), ]:
        # result.results.get("tabulate").results.keys():  # ["Energy", "berry","Der_berry","spin","morb"]:
        # for comp in result.results.get("tabulate").results.get(quant).get_component_list():
        _quant = "E" if quant == "Energy" else quant
        _comp = "-" + comp if comp not in ("", None) else ""
        prec = extra_precision[quant] if quant in extra_precision else 2e-8

        wberri.result.tabresult.npz_to_fermisurfer(npz_file=npz_tabulate,
                                  quantity=None if quant == "Energy" else quant,
                                  component=comp,
                                  frmsf_file=os.path.join(OUTPUT_DIR_RUN,
                                                            "Fe_W90-tabulate_" + _quant + _comp +
                                                            "-from-npz.frmsf")
                               )
        result.results.get("tabulate").write_frmsf(name=os.path.join(OUTPUT_DIR_RUN, "Fe_W90-tabulate"), quantity=quant, components=[comp])
        for end in "", "-from-npz":
            compare_fermisurfer(
                fout_name="Fe_W90-tabulate",
                suffix=_quant + _comp + end,
                suffix_ref=_quant + _comp,
                precision=prec)

    npz_tabulate = np.load(os.path.join(OUTPUT_DIR_RUN, "Fe_W90-tabulate.npz"))
    npz_tabulate_ref = np.load(os.path.join(REF_DIR_INTEGRATE, "Fe_W90-tabulate.npz"))


    for quant in result.results.get("tabulate").results.keys():  # ["Energy", "berry","Der_berry","spin","morb"]:
        data = npz_tabulate[quant]
        data_ref = npz_tabulate_ref[quant]
        assert data.shape == data_ref.shape, f"Shape of {quant} is not equal to reference : {data.shape} and {data_ref.shape}"
        assert data == approx(data_ref, rel=1e-5), f"Data of {quant} is not equal to reference. the maximal difference is {np.max(np.abs(data - data_ref))}"




def test_Fe_sparse(check_run, system_Fe_W90_sparse, compare_any_result):
    param = {'Efermi': Efermi_Fe}
    calculators = {k: v(**get_param_FFrotAA(param, k)) for k, v in calculators_Fe.items()}

    parameters_optical = dict(
        Efermi=np.array([17.0, 18.0]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian")

    calculators['opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)
    calculators['opt_SHCqiao'] = wberri.calculators.dynamic.SHC(SHC_type="qiao", **parameters_optical)
    calculators['opt_SHCryoo'] = wberri.calculators.dynamic.SHC(SHC_type="ryoo", **parameters_optical)

    check_run(
        system_Fe_W90_sparse,
        calculators,
        fout_name="Fe_W90",
        grid_param=grid_param_Fe,

        suffix="sparse",
        extra_precision={"Morb": -1e-6},
        skip_compare=['tabulate', 'opt_conductivity', 'opt_SHCqiao', 'opt_SHCryoo'])

    for quant in 'opt_conductivity', 'opt_SHCryoo', 'opt_SHCryoo':
        compare_any_result(
            "Fe_W90",
            quant + "-sparse",
            0,
            fout_name_ref="Fe_W90",
            suffix_ref=quant,
            precision=-1e-8,
            result_type=EnergyResult)


def test_Fe_dynamic_noband(check_run, system_Fe_W90, compare_any_result):
    calculators = {}
    parameters_optical = dict(
        Efermi=np.array([117.0, 118.0]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian")

    calculators['opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)
    calculators['opt_SHCqiao'] = wberri.calculators.dynamic.SHC(SHC_type="qiao", **parameters_optical)
    calculators['opt_SHCryoo'] = wberri.calculators.dynamic.SHC(SHC_type="ryoo", **parameters_optical)

    check_run(
        system_Fe_W90,
        calculators,
        grid_param=grid_param_Fe,
        fout_name="Fe_W90",
        suffix="run_noband",
        precision=1e-15,
        compare_zero=True)



def test_Fe_save_load(check_run, system_Fe_W90, compare_any_result):
    param_kwargs = {'Efermi': Efermi_Fe}
    param = {'Efermi': Efermi_Fe}
    calculators = {}
    for k, v in calculators_Fe.items():
        if k in ['dos', 'cumdos', 'conductivity_ohmic', 'conductivity_ohmic_fsurf', 'spin']:
            calculators[k] = v(**get_param_FFrotAA(param, k))
        else:
            calculators[k] = v(**get_param_FFrotAA(param_kwargs, k))

    name = "Fe_save"
    path = os.path.join(OUTPUT_DIR, name)
    system_Fe_W90.save_npz(path, extra_properties=["recip_lattice"])
    system = wberri.system.system_R.System_R()
    system.load_npz(path)

    check_run(
        system,
        calculators,
        grid_param=grid_param_Fe,
        fout_name="Fe_W90",
        suffix="load",
        use_symmetry=False,
        extra_precision={"Morb": -1}
    )


def test_Fe_sym(check_run, system_Fe_W90, compare_any_result):
    param = {'Efermi': Efermi_Fe}
    calculators = {k: v(**get_param_FFrotAA(param, k)) for k, v in calculators_Fe.items()}

    parameters_optical = dict(
        Efermi=np.array([17.0, 18.0]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian")

    calculators['opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)
    calculators['opt_SHCqiao'] = wberri.calculators.dynamic.SHC(SHC_type="qiao", **parameters_optical)
    calculators['opt_SHCryoo'] = wberri.calculators.dynamic.SHC(SHC_type="ryoo", **parameters_optical)

    check_run(
        system_Fe_W90,
        calculators,
        fout_name="Fe_W90_sym",
        grid_param=grid_param_Fe,
        use_symmetry=True,
        skip_compare=['tabulate', 'opt_conductivity', 'opt_SHCqiao', 'opt_SHCryoo']
    )

    for quant in 'opt_conductivity', 'opt_SHCryoo', 'opt_SHCryoo':
        compare_any_result(
            "Fe_W90_sym",
            quant,
            0,
            suffix_ref=quant,
            precision=-1e-8,
            result_type=EnergyResult)


def test_Fe_set_spin(check_run, system_Fe_W90_proj_set_spin, compare_any_result):
    param = {'Efermi': Efermi_Fe}
    calculators = {"spin": wberri.calculators.static.Spin(**param),
                   "cumdos": wberri.calculators.static.CumDOS(**param),
                   }

    parameters_shc = dict(
        Efermi=np.array([Efermi_Fe[0], Efermi_Fe[-1]]), omega=np.arange(0.0, 7.1, 1.0),
        smr_fixed_width=0.20, smr_type="Gaussian",
        SHC_type="simple"
    )
    calculators['opt_SHCsimple'] = wberri.calculators.dynamic.SHC(kwargs_formula={"external_terms": True},
                                                                  **parameters_shc)
    calculators['opt_SHCsimple_internal'] = wberri.calculators.dynamic.SHC(kwargs_formula={"external_terms": False},
                                                                           **parameters_shc)

    check_run(
        system_Fe_W90_proj_set_spin,
        calculators,
        grid_param=grid_param_Fe,

        fout_name="Fe_set_spin",
        use_symmetry=False,
    )


def test_Fe_FPLO(check_run, system_Fe_FPLO, compare_any_result):
    param = {'Efermi': Efermi_Fe_FPLO}
    param_kwargs = {'Efermi': Efermi_Fe_FPLO}
    for k, v in calculators_Fe.items():
        if k in ['ahc', 'ahc_test', 'Morb', 'Morb_test']:
            calculators = {k: v(**param_kwargs)}
        else:
            calculators = {k: v(**param)}
    calculators.update({'spin': calc.static.Spin(**param)})

    parameters_optical = dict(
        Efermi=np.array([-0.5, 0.5]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian",
        kwargs_formula={"external_terms": True})

    calculators['opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)
    calculators['opt_SHCsimple'] = wberri.calculators.dynamic.SHC(SHC_type="simple", **parameters_optical)

    check_run(
        system_Fe_FPLO,
        calculators,
        fout_name="Fe_FPLO",
    )



def test_Fe_FPLO_sym(check_run, system_Fe_FPLO, compare_any_result):
    param = {'Efermi': Efermi_Fe_FPLO}
    param_kwargs = {'Efermi': Efermi_Fe_FPLO}
    for k, v in calculators_Fe.items():
        if k in ['ahc', 'ahc_test', 'Morb', 'Morb_test']:
            calculators = {k: v(**param_kwargs)}
        else:
            calculators = {k: v(**param)}
    calculators.update({'spin': calc.static.Spin(**param)})
    check_run(
        system_Fe_FPLO,
        calculators,
        fout_name="Fe_FPLO",
        suffix="sym",
        use_symmetry=True,
    )


@pytest.mark.parametrize("parallel", [True, False])
def test_Fe_parallel(check_run, system_Fe_W90, compare_any_result, parallel):
    param = {'Efermi': Efermi_Fe}
    calculators = {k: v(**get_param_FFrotAA(param, k)) for k, v in calculators_Fe.items()}
    check_run(
        system_Fe_W90,
        calculators,
        fout_name="Fe_W90",
        grid_param=grid_param_Fe,
        suffix="serial",
        parallel=parallel,
    )


def get_param_FFrotAA(param, key):
    param_loc = {}
    param_loc.update(param)
    if key.endswith("_test"):
        kwargs_formula = param_loc.get("kwargs_formula", {})
        kwargs_formula["FF_rotAA"] = True
        kwargs_formula["CCab_antisym"] = True
        param_loc["kwargs_formula"] = kwargs_formula
    return param_loc


@pytest.mark.parametrize("adpt_num_iter_list", [(3,), (1, 2), (0, 2, 1)])
def test_Fe_sym_refine(check_run, system_Fe_W90, compare_any_result, adpt_num_iter_list):
    suffix = "refine-" + '-'.join([str(i) for i in adpt_num_iter_list])
    fKl = os.path.join(OUTPUT_DIR, f"_tmp_K_{suffix}")
    param = {'Efermi': Efermi_Fe}
    calculators = {k: v(**get_param_FFrotAA(param, k)) for k, v in calculators_Fe.items()}

    restart = False
    for adpt_num_iter in adpt_num_iter_list:
        print(f"adpt_num_iter={adpt_num_iter}, restart={restart}")
        check_run(
            system_Fe_W90,
            calculators,
            grid_param=grid_param_Fe,
            fout_name="Fe_W90_sym",
            suffix=suffix,
            adpt_num_iter=adpt_num_iter,
            restart=restart,
            use_symmetry=True,
            allow_restart=True,
            file_Klist_path=fKl,
        )
        restart = True






def test_GaAs_dynamic(check_run, system_GaAs_W90):
    "Test shift current and injection current"

    param = dict(
        Efermi=Efermi_GaAs,
        omega=np.arange(1.0, 5.1, 0.5),
        smr_fixed_width=0.2,
        smr_type='Gaussian',
        kBT=0.01,
    )
    calculators = dict(
        shift_current=calc.dynamic.ShiftCurrent(sc_eta=0.1, **param),
        injection_current=calc.dynamic.InjectionCurrent(**param)
    )
    calculators["quantum_metric"] = calc.static.QuantumMetric_FermiSea(Efermi=Efermi_GaAs)
    calculators["quantum_metric_dqm"] = calc.static.QuantumMetric_Vel_DQ(Efermi=Efermi_GaAs)

    check_run(
        system_GaAs_W90,
        calculators,
        fout_name="dynamic_GaAs_W90",
        grid_param={
            'NK': [6, 6, 6],
            'NKFFT': [3, 3, 3]
        },
        extra_precision=dict(shift_current=1e-9, injection_current=1e-7)
    )


def test_GaAs_SDCT(check_run, system_GaAs_W90, system_GaAs_W90_OOGG, compare_any_result):
    system = system_GaAs_W90

    param = {'Efermi': Efermi_GaAs,
             'omega': np.linspace(0.0, 7, 8),
             'kBT': 0.05, 'smr_fixed_width': 0.1
             }
    calculators_SDCT = get_calculators_sdct(implementation=1)
    calculators = {k + "_internal": v(kwargs_formula=dict(external_terms=False), **param)
                   for k, v in calculators_SDCT.items()}
    # calculators.update({k + "_full": v(**param) for k, v in calculators_SDCT.items()})

    check_run(
        system,
        calculators,
        fout_name="GaAs_W90",
        precision=5e-3,
        compare_zero=True,
        transformTR=transform_odd_trans_102
    )


@pytest.mark.parametrize("implementation", [1])
def test_Chiral_SDCT(check_run, system_Chiral_OSD, compare_any_result, implementation):
    param = {'Efermi': np.linspace(-2, 2, 5),
             'omega': np.linspace(0.0, 4, 5),
             'kBT': 0.5, 'smr_fixed_width': 0.5,
             }
    calculators = {k: v(**param) for k, v in get_calculators_sdct(implementation).items()}

    check_run(
        system_Chiral_OSD,
        calculators,
        fout_name="Chiral_OSD_SDCT",
        transformTR=transform_odd_trans_102
        # precision=,
    )


def test_random(check_run, system_random_load_bare, compare_any_result):
    Efermi = np.linspace(-2, 2, 5)
    param = {'Efermi': Efermi}
    calculators = {k: v(**get_param_FFrotAA(param, k)) for k, v in calculators_Fe.items()
                   if not k.endswith("_test")}
    parameters_optical = dict(
        Efermi=np.array([17.0, 18.0]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian")

    calculators['opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)
    calculators['opt_SHCqiao'] = wberri.calculators.dynamic.SHC(SHC_type="qiao", **parameters_optical)
    calculators['opt_SHCryoo'] = wberri.calculators.dynamic.SHC(SHC_type="ryoo", **parameters_optical)

    check_run(
        system_random_load_bare,
        calculators,
        fout_name="random",
    )


def test_random_SDCT(check_run, system_random_load_bare, compare_any_result):
    Efermi = np.linspace(-2, 2, 5)
    param = {'Efermi': Efermi}

    param = {'Efermi': Efermi,
             'omega': np.linspace(0.0, 4, 5),
             'kBT': 0.5, 'smr_fixed_width': 0.5,
             'kwargs_formula': dict(external_terms=False)
             }
    calculators = {k: v(**param) for k, v in get_calculators_sdct(implementation=1).items()}

    check_run(
        system_random_load_bare,
        calculators,
        fout_name="random",
        transformTR=transform_odd_trans_102,
    )


def check_Haldane(check_run, system, code, use_symmetry, tetra=False, **kwargs_run):
    param = {'Efermi': Efermi_Haldane, 'tetra': tetra}
    calculators = {k: v(**param) for k, v in calculators_Haldane.items()}
    check_run(
        system,
        calculators,
        fout_name="Haldane",
        suffix=code + ("-sym" if use_symmetry else ""),
        adpt_num_iter=1 if use_symmetry else 0,
        use_symmetry=use_symmetry,
        grid_param={
            'NK': [10, 10, 1],
            'NKFFT': [5, 5, 1]
        },
        **kwargs_run)


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Haldane_PythTB(check_run, compare_any_result, use_symmetry, system_Haldane_PythTB):
    check_Haldane(check_run, system_Haldane_PythTB, "PythTB", use_symmetry)


def test_Haldane_PythTB_custom_datak(check_run, compare_any_result, system_Haldane_PythTB):
    check_Haldane(check_run, system_Haldane_PythTB, "PythTB", use_symmetry=True, data_k_class=Data_K_R)



def test_Haldane_PythTB_dump(check_run, compare_any_result, system_Haldane_PythTB):
    check_Haldane(
        check_run,
        system_Haldane_PythTB,
        "PythTB",
        use_symmetry=True,
        dump_results=True,
        print_Kpoints=True,
    )


@pytest.mark.parametrize("tetra", [True, False])
def test_Haldane_PythTB_refine3(check_run, compare_any_result, system_Haldane_PythTB, tetra):
    suffix = "PythTB-adpt3" + ("-tetra" if tetra else "")
    check_Haldane(check_run, system_Haldane_PythTB, suffix, use_symmetry=True,
                  dump_results=True, adpt_mesh=3, tetra=tetra,
                  suffix_ref=suffix + "-sym",
                  parameters_K={'use_tetra_in_low_D': tetra},)



@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Haldane_TBmodels(check_run, compare_any_result, use_symmetry, system_Haldane_TBmodels):
    check_Haldane(check_run, system_Haldane_TBmodels, "TBmodels", use_symmetry)


@pytest.mark.parametrize("symmetrize", [True, False])
def test_Silicon_double(check_run, symmetrize,
                        system_Si_W90_sym_double, system_Si_W90_sym,
                        system_Si_W90_double, system_Si_W90,
                        ):
    param = {'Efermi': Efermi_Si, 'tetra': True}
    if symmetrize:
        system_scalar = system_Si_W90_sym
        system_double = system_Si_W90_sym_double
    else:
        system_scalar = system_Si_W90
        system_double = system_Si_W90_double


    calculators = {}
    calculators["1dos"] = wberri.calculators.static.DOS(**param)
    calculators["2cumdos"] = wberri.calculators.static.CumDOS(**param)
    calculators["4conductivity_ohmic"] = wberri.calculators.static.Ohmic_FermiSea(**param)
    calculators["3conductivity_ohmic_fsurf"] = wberri.calculators.static.Ohmic_FermiSurf(**param)
    parameters_optical = dict(
        Efermi=np.array([2.0, 4.0]), omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=0.20, smr_type="Gaussian")
    calculators['5opt_conductivity'] = wberri.calculators.dynamic.OpticalConductivity(**parameters_optical)

    result_scalar = check_run(
        system_scalar,
        calculators,
        fout_name="Si_scalar",
        suffix="sym" if symmetrize else "nosym",
        use_symmetry=symmetrize,
        do_not_compare=True,
    )

    result_double = check_run(
        system_double,
        calculators,
        fout_name="Si_double",
        suffix="sym" if symmetrize else "nosym",
        use_symmetry=symmetrize,
        do_not_compare=True,
    )

    for key in sorted(calculators.keys()):
        data_scalar = result_scalar.results[key].data
        data_double = result_double.results[key].data
        assert data_scalar.shape == data_double.shape, (
            f"Shape of {key} {symmetrize} is not equal to reference : {data_scalar.shape} and {data_double.shape}")
        maxval = max(np.max(np.abs(2 * data_scalar)), np.max(np.abs(data_double)))
        assert data_scalar * 2 == approx(data_double, abs=maxval * 1e-8), (
            f"Data of {key} {symmetrize} is not equal to reference. the maximal difference is "
            f"{np.max(np.abs(data_scalar - data_double))}"
            f"at position {np.argmax(np.abs(data_scalar - data_double))} "
        )



def test_Chiral_left(check_run, compare_any_result, compare_energyresult, system_Chiral_left):
    grid_param = {'NK': [10, 10, 4], 'NKFFT': [5, 5, 2]}

    check_run(
        system_Chiral_left,
        calculators_Chiral,
        fout_name="Chiral",
        suffix="left",
        grid_param=grid_param,
        skip_compare=["opt_shiftcurrent"],
        use_symmetry=False,  # !!! temporary
        extra_precision={"Morb": -1e-6},
    )
    # for quant in calculators_Chiral.keys():#["conductivity_ohmic", "berry_dipole", "ahc"]:
    for quant in ["conductivity_ohmic", "berry_dipole", "ahc"]:
        compare_energyresult(
            fout_name="Chiral",
            suffix=quant + "-left",
            adpt_num_iter=0,
            suffix_ref=quant,
            mode="txt",
            compare_smooth=True,
            precision=-1e-8)

    #        skip_compare=['tabulate', 'opt_conductivity', 'opt_SHCqiao', 'opt_SHCryoo'])

    for quant in 'opt_conductivity', "opt_shiftcurrent":  # 'opt_SHCryoo', 'opt_SHCryoo':
        compare_any_result(
            "Chiral",
            quant + "-left",
            0,
            suffix_ref=quant,
            precision=-1e-8,
            result_type=EnergyResult)


def test_Chiral_left_tetra(check_run, system_Chiral_left, compare_any_result):
    grid_param = {'NK': [10, 10, 4], 'NKFFT': [5, 5, 2]}
    result_full = check_run(
        system_Chiral_left,
        calculators_Chiral_tetra,
        fout_name="Chiral_tetra",
        suffix="left",
        grid_param=grid_param,
        use_symmetry=True,
        extra_precision={"Morb": -1e-6},
    )

    result_half = check_run(
        system_Chiral_left,
        calculators_Chiral_tetra_half,
        fout_name="Chiral_tetra",
        suffix="left",
        grid_param=grid_param,
        use_symmetry=True,
        extra_precision={"Morb": -1e-6},
        do_not_compare=True,
    )

    for key, res_half in result_half.results.items():
        print(key)
        res_full = result_full.results[key]
        nef = len(res_half.Energies[0])
        data1 = res_half.data
        data2 = res_full.data[:nef]
        assert data1.shape == data2.shape
        precision = 1e-14 * np.max(abs(data1))
        assert data1 == approx(
            data2, abs=precision), (
                f"calculated data of {key}  of full and half sets of Fermi levels give a maximal "
                f"absolute difference of {np.max(abs(data1 - data2))} greater than"
                f"the required precision {precision}. ")


@pytest.mark.parametrize("tetra", [True, False])
@pytest.mark.parametrize("use_sym", [True, False])
def test_Chiral_left_tab_static(check_run, system_Chiral_left, use_sym, tetra):
    grid_param = {'NK': [10, 10, 4], 'NKFFT': [5, 5, 2]}
    param = dict(Efermi=Efermi_Chiral, tetra=tetra)
    system = system_Chiral_left

    calculators = {"AHC": calc.static.AHC(**param),
                   "Morb": calc.static.Morb(**param)
                   }
    calculators["tabulate"] = calc.TabulatorAll(
        {
            "AHC": calc.static.AHC(**param, k_resolved=True),
            "Morb": calc.static.Morb(**param, k_resolved=True)
        },
        mode="grid",
        ibands=(0, 1))

    result = check_run(
        system,
        calculators,
        fout_name="Chiral_static_tab",
        suffix="",
        grid_param=grid_param,
        use_symmetry=use_sym,
        do_not_compare=True
    )

    print(result.results.keys())
    for key in "AHC", "Morb":
        print(key)
        data_int = result.results[key].data
        data_tab = result.results["tabulate"].results[key].data
        data_tab_int = data_tab.mean(axis=0)
        assert data_tab_int.shape == data_int.shape
        prec = 1e-8 * np.max(abs(data_int))
        assert abs(data_tab_int - data_int).max() < prec


@pytest.mark.parametrize("tetra", [True, False])
@pytest.mark.parametrize("use_sym", [True, False])
def test_Haldane_tab_static(check_run, system_Haldane_PythTB, use_sym, tetra):
    grid_param = {'NK': [10, 10, 1], 'NKFFT': [5, 5, 1]}
    param = dict(Efermi=Efermi_Haldane, tetra=tetra)
    system = system_Haldane_PythTB

    calculators = {"AHC": calc.static.AHC(**param),
                   "Morb": calc.static.Morb(**param)
                   }
    calculators["tabulate"] = calc.TabulatorAll(
        {
            "AHC": calc.static.AHC(**param, k_resolved=True),
            "Morb": calc.static.Morb(**param, k_resolved=True),
            "berry": calc.tabulate.BerryCurvature()
        },
        mode="grid",
        ibands=(0,))

    result = check_run(
        system,
        calculators,
        fout_name="Haldane_static_tab",
        suffix="",
        grid_param=grid_param,
        use_symmetry=use_sym,
        do_not_compare=True
    )

    print(result.results.keys())
    for key in "AHC", "Morb":
        print(key)
        data_int = result.results[key].data
        data_tab = result.results["tabulate"].results[key].data
        data_tab_int = data_tab.mean(axis=0)
        assert data_tab_int.shape == data_int.shape
        prec = 1e-8 * np.max(abs(data_int))
        assert abs(data_tab_int - data_int).max() <= prec

    iEF = np.argmin(abs(Efermi_Haldane))
    ahc_k = result.results["tabulate"].results["AHC"].data[:, iEF]
    berry_k = result.results["tabulate"].results["berry"].data[:, 0] * wberri.factors.factor_ahc / system.cell_volume
    prec = 1e-8 * np.max(abs(berry_k))
    assert abs(berry_k - ahc_k).max() <= prec


def test_Chiral_left_tetra_tetragrid(check_run, system_Chiral_left, compare_any_result):
    grid = wberri.grid.GridTetra(system_Chiral_left, length=8, NKFFT=[5, 5, 2])
    check_run(
        system_Chiral_left,
        calculators_Chiral_tetra,
        fout_name="Chiral_tetragrid",
        suffix="",
        grid=grid,
        use_symmetry=True,
        extra_precision={"Morb": -1e-6},
    )


def test_Chiral_left_tetra_2EF(check_run, system_Chiral_left, compare_any_result):
    grid_param = {'NK': [10, 10, 4], 'NKFFT': [5, 5, 2]}
    nshift = 4
    Efermi_shift = Efermi_Chiral + Efermi_Chiral[nshift] - Efermi_Chiral[0]
    calculators = {
        'dos': calc.static.DOS(Efermi=Efermi_Chiral, tetra=True),
        'dos_trig': calc.static.DOS(Efermi=Efermi_Chiral, tetra=True),
        'dos_trig_2': calc.static.DOS(Efermi=Efermi_shift, tetra=True),
    }
    result = check_run(
        system_Chiral_left,
        calculators,
        fout_name="Chiral_tetra_trigonal",
        suffix="left-2",
        grid_param=grid_param,
        use_symmetry=True,
        skip_compare='dos_trig_2'
    )
    data1 = result.results.get("dos_trig_2").data[:-nshift]
    data2 = result.results.get("dos_trig").data[nshift:]
    assert data1.shape == data2.shape
    assert data1 == approx(data2), \
        f"the result with the shifted set of Fermi levels is different by {np.max(np.abs(data1 - data2))}"


def test_Chiral_leftTR(check_run, system_Chiral_left, system_Chiral_left_TR, compare_any_result):
    "check that for time-reversed model the ohmic conductivity is the same, but the AHC is opposite"
    grid_param = {'NK': [10, 10, 4], 'NKFFT': [5, 5, 2]}
    results = [
        check_run(
            system,
            calculators_Chiral,
            fout_name="Chiral",
            suffix="right",
            grid_param=grid_param,
            use_symmetry=True,
            do_not_compare=True) for system in [system_Chiral_left, system_Chiral_left_TR]
    ]

    for key in ["conductivity_ohmic", "berry_dipole", "ahc"]:
        sign = -1 if key == "ahc" else 1
        data1 = results[0].results[key].dataSmooth
        data2 = results[1].results[key].dataSmooth
        precision = max(np.max(abs(data1)) / 1E12, 1E-11)
        assert data1 == pytest.approx(sign * data2, abs=precision), key


def test_Chiral_right(check_run, system_Chiral_left, system_Chiral_right, compare_any_result):
    "check that for flipped chirality the ohmic conductivity is the same, but the Berry dipole is opposite"
    grid_param = {'NK': [10, 10, 4], 'NKFFT': [5, 5, 2]}
    results = [
        check_run(
            system,
            calculators_Chiral,
            fout_name="Chiral",
            suffix="right",
            grid_param=grid_param,
            use_symmetry=True,
            do_not_compare=True) for system in [system_Chiral_left, system_Chiral_right]
    ]

    for key in ["conductivity_ohmic", "berry_dipole", "ahc"]:
        sign = -1 if key == "berry_dipole" else 1
        data1 = results[0].results[key].dataSmooth
        data2 = results[1].results[key].dataSmooth
        precision = max(np.max(abs(data1)) / 1E12, 1E-11)
        assert data1 == pytest.approx(sign * data2, abs=precision), key


def test_CuMnAs_PT(check_run, system_CuMnAs_2d_broken, compare_any_result):
    "check that for flipped chirality the ohmic conductivity is the same, but the Berry dipole is opposite"

    degen_param = [('degen_thresh', 0.05), ('degen_Kramers', True)]
    calculators = {}
    for tetra in True, False:
        for degen in degen_param:
            param_kwargs = {'Efermi': Efermi_CuMnAs_2d, 'tetra': tetra, degen[0]: degen[1], }
            param = {'Efermi': Efermi_CuMnAs_2d, 'tetra': tetra, degen[0]: degen[1]}
            label = f"-{tetra}-{degen[0]}"
            print(param)
            print(label)
            for k, v in calculators_CuMnAs_2d.items():
                if k == 'Hall_morb_fsurf':
                    calculators.update({k + label: v(**param_kwargs)})
                else:
                    calculators.update({k + label: v(**param)})

    degen_param = [('degen_thresh', 0.05), ('degen_Kramers', True)]
    results = check_run(
        system_CuMnAs_2d_broken,
        calculators,
        fout_name="CuMnAs_2d",
        grid_param={
            'NK': [10, 10, 1],
            'NKFFT': [5, 5, 1]},
        use_symmetry=True,
        do_not_compare=True, )

    for tetra in True, False:
        for k in calculators_CuMnAs_2d.keys():
            label1 = k + f"-{tetra}-{degen_param[0][0]}"
            label2 = k + f"-{tetra}-{degen_param[1][0]}"
            data1 = results.results[label1].data
            data2 = results.results[label2].data
            assert data1.shape == data2.shape
            assert np.all(np.array(data1.shape[1:]) == 3)
            assert np.all(np.array(data2.shape[1:]) == 3)
            precision = 1e-14 * np.max(abs(data1))
            assert data1 == approx(
                data2, abs=precision), (
                    f"calculated data of {label1}  and {label2} give a maximal "
                    f"absolute difference of {np.max(abs(data1 - data2))}"
                    f"greater than the required precision {precision}. ")


def test_Te_ASE(check_run, system_Te_ASE, data_Te_ASE, compare_any_result):
    param = {'Efermi': Efermi_Te_gpaw, "tetra": True, 'use_factor': False}
    calculators = {}
    for k, v in calculators_Te.items():
        par = {}
        par.update(param)
        calculators[k] = v(**par)

    check_run(
        system_Te_ASE,
        calculators,
        fout_name="Te_ASE",
        use_symmetry=True,
    )


@pytest.mark.parametrize("parallel", [True, False])
def test_Te_QE(check_run, system_Te_QE, compare_any_result, parallel):
    param = {'Efermi': Efermi_Te_qe, "tetra": True}
    calculators = {}
    for k, v in calculators_Te_all.items():
        calculators[k] = v(**get_param_FFrotAA(param, k))

    check_run(
        system_Te_QE,
        calculators,
        fout_name="Te_QE",
        grid_param={
            'NK': [3, 3, 4],
            'NKFFT': [1, 1, 4]
        },
        use_symmetry=True,
        parallel=parallel,
    )


def test_shc_static(check_run, system_Fe_W90):
    "Test whether SHC static and dynamic calculators are the same at omega=0"

    parameters_optical = dict(Efermi=np.array([17.0, 18.0]),
                              omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=1e-10, smr_type="Gaussian", kBT=0)
    parameters_static = dict(Efermi=np.array([17.0, 18.0]))

    calculators = {}

    calculators['SHCqiao_dynamic'] = wberri.calculators.dynamic.SHC(SHC_type="qiao", **parameters_optical)
    calculators['SHCryoo_dynamic'] = wberri.calculators.dynamic.SHC(SHC_type="ryoo", **parameters_optical)
    calculators['SHCqiao_static'] = wberri.calculators.static.SHC(kwargs_formula={'spin_current_type': 'qiao'},
                                                                  **parameters_static)
    calculators['SHCryoo_static'] = wberri.calculators.static.SHC(kwargs_formula={'spin_current_type': 'ryoo'},
                                                                  **parameters_static)

    result = check_run(
        system_Fe_W90,
        calculators,
        fout_name="shc_Fe_W90",
        suffix="run",
        do_not_compare=True)

    for mode in ["qiao", "ryoo"]:
        data_static = result.results[f"SHC{mode}_static"].data
        data_dynamic = result.results[f"SHC{mode}_dynamic"].data[:, 0, ...].real
        precision = max(np.average(abs(data_static) / 1E10), 1E-8)
        assert data_static == approx(
            data_dynamic, abs=precision), (
            f"data of"
            f"SHC {mode} from static.SHC and dynamic.SHC give a maximal absolute"
            f"difference of {np.max(np.abs(data_static - data_dynamic))}.")


def test_phonons_GaAs_tetra(check_run, system_Phonons_GaAs):
    """test  dos, cumdos for phonons"""

    calculators = {k: cal(tetra=True, Efermi=omega_phonon) for k, cal in calculators_phonons.items()}
    check_run(
        system_Phonons_GaAs,
        calculators,
        fout_name="phonons_GaAs_tetra",
        use_symmetry=True,
    )


def test_factor_nlahc(check_run, system_GaAs_W90):
    "Test whether constant_factor for NLAHC works as expected"

    from wannierberri.factors import factor_nlahc

    calculators = dict(
        bcd=calc.static.BerryDipole_FermiSurf(Efermi=Efermi_GaAs),
        nlahc=calc.static.NLAHC_FermiSurf(Efermi=Efermi_GaAs),
        nlahc_no_factor=calc.static.NLAHC_FermiSurf(Efermi=Efermi_GaAs, use_factor=False),
    )

    result = check_run(
        system_GaAs_W90,
        calculators,
        fout_name="GaAs_W90_factor",
        do_not_compare=True,
    )

    data_bcd = result.results["bcd"].data
    data_nlahc = result.results["nlahc"].data
    data_nlahc_no_factor = result.results["nlahc_no_factor"].data
    precision = max(np.average(abs(data_bcd) / 1E10), 1E-8)

    assert data_nlahc_no_factor == approx(
        data_bcd, abs=precision), (
        f"data of"
        f"BerryDipole and NLAHC with no units give a maximal absolute"
        f"difference of {np.max(np.abs(data_nlahc_no_factor - data_bcd))}.")

    assert data_nlahc == approx(
        data_bcd * factor_nlahc, abs=precision), (
        f"data of"
        f"BerryDipole times factor_nlahc and NLAHC give a maximal absolute"
        f"difference of {np.max(np.abs(data_nlahc - data_bcd * factor_nlahc))}.")


@pytest.fixture
def check_kp_mass_isotropic(check_run):
    def _inner(system, name, suffix, check_anal=False):

        Efermi = np.linspace(-0.1, 0.5, 101)
        tetra = True
        calculators = {
            'cumdos': calc.static.CumDOS(Efermi=Efermi, tetra=tetra),
            'dos': calc.static.DOS(Efermi=Efermi, tetra=tetra),
            'ohmic_sea': calc.static.Ohmic_FermiSea(Efermi=Efermi, tetra=tetra),
            'ohmic_surf': calc.static.Ohmic_FermiSurf(Efermi=Efermi, tetra=tetra),
        }

        result = check_run(
            system,
            calculators,
            grid_param={
                'length': 20,
                'NKFFT': 5
            },
            fout_name="kp_mass_" + name,
            suffix=suffix,
        )

        if check_anal:
            cumdos = result.results["cumdos"].data / system.cell_volume
            dos = result.results["dos"].data / system.cell_volume
            ohmic = {}
            ohmic["sea"] = result.results["ohmic_sea"].data / wberri.factors.factor_ohmic
            ohmic["surf"] = result.results["ohmic_surf"].data / wberri.factors.factor_ohmic

            precision = 1e-8
            try:
                for ss in "sea", "surf":
                    ohm = ohmic[ss]
                    for i in range(3):
                        for j in range(3):
                            if i == j:
                                assert ohm[:, i, j] == approx(ohm[:, 0, 0], abs=precision)
                            else:
                                assert ohm[:, i, j] == approx(0, abs=precision)
            except AssertionError:
                raise RuntimeError(f"ohmic({ss}) conductivity is not isotropic, componenets {i, j}")
            ohmic["sea"] = ohmic["sea"][:, 0, 0]
            ohmic["surf"] = ohmic["surf"][:, 0, 0]

            select_plus = Efermi > 0.2
            select_minus = Efermi < 0

            assert dos[select_minus] == approx(0, abs=precision)
            assert cumdos[select_minus] == approx(0, abs=precision)
            assert ohmic["sea"][select_minus] == approx(0, abs=precision)
            assert ohmic["surf"][select_minus] == approx(0, abs=precision)

            # compare with results evaluated analytically
            mass = mass_kp_iso
            Efp = Efermi[select_plus]
            dos_anal = mass * np.sqrt(2 * Efp * mass) / (2 * np.pi ** 2)
            cumdos_anal = np.sqrt(2 * Efp * mass) ** 3 / (6 * np.pi ** 2)
            ohmic_anal = np.sqrt(2 * Efp * mass) ** 3 / (6 * np.pi ** 2) / mass
            precision = 0.05
            assert dos[select_plus] == approx(dos_anal, rel=precision)
            assert cumdos[select_plus] == approx(cumdos_anal, rel=precision)
            assert ohmic["sea"][select_plus] == approx(ohmic_anal, rel=precision)
            assert ohmic["surf"][select_plus] == approx(ohmic_anal, rel=precision)

    return _inner


def test_kp_mass_isotropic_0(check_kp_mass_isotropic, system_kp_mass_iso_0):
    check_kp_mass_isotropic(system_kp_mass_iso_0, "iso", "0", check_anal=True)


def test_kp_mass_isotropic_1(check_kp_mass_isotropic, system_kp_mass_iso_1):
    check_kp_mass_isotropic(system_kp_mass_iso_1, "iso", "1", check_anal=True)


def test_kp_mass_isotropic_2(check_kp_mass_isotropic, system_kp_mass_iso_2):
    check_kp_mass_isotropic(system_kp_mass_iso_2, "iso", "2", check_anal=True)


def test_kp_mass_anisotropic_0(check_kp_mass_isotropic, system_kp_mass_aniso_0):
    check_kp_mass_isotropic(system_kp_mass_aniso_0, "aniso", "0", check_anal=False)


def test_kp_mass_anisotropic_1(check_kp_mass_isotropic, system_kp_mass_aniso_1):
    check_kp_mass_isotropic(system_kp_mass_aniso_1, "aniso", "1", check_anal=False)


def test_kp_mass_anisotropic_2(check_kp_mass_isotropic, system_kp_mass_aniso_2):
    check_kp_mass_isotropic(system_kp_mass_aniso_2, "aniso", "2", check_anal=False)



@pytest.fixture
def check_Fe_gpaw_soc(check_run, compare_any_result):
    def _inner(system, suffix, use_symmetry=True, precision=-1e-8, extra_precision={}, tetra=False, R=False):
        Efermi_Fe_gpaw = np.linspace(8.5, 10, 16)
        param = {'Efermi': Efermi_Fe_gpaw, 'tetra': tetra,
                 }
        calculators = {}
        for k, v in calculators_Fe.items():
            if (suffix in ['up', 'dw']) and (k in ["spin"]):
                continue
            elif k.startswith("Morb"):
                param_kwargs = {'Efermi': Efermi_Fe, 'use_factor': False,
                                'kwargs_formula': {'external_terms': False}}
            else:
                param_kwargs = param
            param_kwargs = get_param_FFrotAA(param_kwargs, k)
            calculators[k] = v(**param_kwargs)

        result = check_run(
            system,
            calculators,
            precision=precision,
            fout_name=f"Fe_gpaw_soc_{suffix}" + ("" if not tetra else "-tetra"),
            suffix="_".join([("" if use_symmetry else "nosym"), ("R" if R else "")]).strip("_"),
            use_symmetry=use_symmetry,
            extra_precision=extra_precision,
        )
        if suffix.endswith("_symmetrized") and not tetra:
            suffix_ref = suffix[:-12]
            for quant in calculators.keys():
                prec = -5e-5
                compare_any_result(
                    fout_name=f"Fe_gpaw_soc_{suffix}" + ("" if not tetra else "-tetra"),
                    suffix=quant + ("" if use_symmetry else "-nosym"),
                    adpt_num_iter=0,
                    fout_name_ref=f"Fe_gpaw_soc_{suffix_ref}",
                    suffix_ref=quant[:-5] if quant.endswith("_test") else quant,
                    compare_zero=False,
                    precision=prec,
                    result_type=resultType(quant),
                )
        return result


    return _inner


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_up(system_Fe_gpaw_up, check_Fe_gpaw_soc, use_symmetry):
    check_Fe_gpaw_soc(system_Fe_gpaw_up, suffix="up",
                      use_symmetry=use_symmetry,
                      extra_precision={"ahc": 1e-7, "ahc_test": 1e-7})


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_dw(system_Fe_gpaw_dw, check_Fe_gpaw_soc, use_symmetry):
    check_Fe_gpaw_soc(system_Fe_gpaw_dw, suffix="dw",
                      use_symmetry=use_symmetry,
                      extra_precision={"ahc": 1e-7, "ahc_test": 1e-7})


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_soc_z(system_Fe_gpaw_soc_z, check_Fe_gpaw_soc, use_symmetry):
    check_Fe_gpaw_soc(system_Fe_gpaw_soc_z, suffix="z",
                      use_symmetry=use_symmetry,
                      precision=-1e-8 if use_symmetry else -1e-5,
                      extra_precision={"Morb_test": 1e-7, "ahc_test": 2e-7, 'Morb': 1e-8})


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_soc_z_component(system_Fe_gpaw_soc_z, use_symmetry, check_run):
    from wannierberri.calculators.static import AHC, SHC
    from wannierberri.calculators.dynamic import OpticalConductivity
    system = system_Fe_gpaw_soc_z
    Efermi_Fe_gpaw = np.linspace(8.5, 10, 16)
    param = {'Efermi': Efermi_Fe_gpaw, 'tetra': False}
    calculators = {}
    calculators['ahc_all'] = AHC(**param)
    calculators['ahc_z'] = AHC(**param, kwargs_formula={'component': 'z'})
    kwargs_opt = {'Efermi': np.array([9.0]),
                  'omega': np.linspace(1.0, 7.0, 2),
                  'smr_fixed_width': 0.1,
                  'kBT': 0.1}
    calculators['opt_all'] = OpticalConductivity(**kwargs_opt)
    calculators['opt_zz'] = OpticalConductivity(**kwargs_opt, kwargs_formula={'component': 'zz'})
    calculators['SHC_all'] = SHC(**param, kwargs_formula={"spin_current_type": "simple"})
    calculators['SHC_::z'] = SHC(**param, kwargs_formula={
        "spin_current_type": "simple",
        'component': '::z'})

    result = check_run(
        system,
        calculators,
        fout_name="Fe_gpaw_soc_z_component",
        suffix="symmetry" if use_symmetry else "nosymmetry",
        use_symmetry=use_symmetry,
        do_not_compare=True
    )
    data_z = result.results['ahc_z'].data
    data_all = result.results['ahc_all'].data
    assert np.max(np.abs(data_all[..., 0])) < 1e-06
    assert np.max(np.abs(data_all[..., 1])) < 1e-06
    assert np.max(np.abs(data_all[..., 2])) > 1
    assert data_z.shape + (3,) == data_all.shape
    assert np.allclose(data_all[..., 2], data_z, atol=1e-7)
    assert result.results['ahc_all'].data[..., 2] == approx(result.results['ahc_z'].data, abs=1e-7)
    data_opt_all = result.results['opt_all'].data
    assert np.max(np.abs(data_opt_all[..., 0, 2])) < 1e-06
    assert np.max(np.abs(data_opt_all[..., 1, 2])) < 1e-06
    assert np.max(np.abs(data_opt_all[..., 2, 0])) < 1e-06
    assert np.max(np.abs(data_opt_all[..., 2, 1])) < 1e-06
    assert np.max(np.abs(data_opt_all[..., 2, 2])) > 1
    data_opt_zz = result.results['opt_zz'].data
    assert data_opt_zz.shape + (3, 3) == data_opt_all.shape
    assert data_opt_all[..., 2, 2] == approx(data_opt_zz[...], abs=1e-5)
    data_SHC_all = result.results['SHC_all'].data
    data_SHC_z = result.results['SHC_::z'].data
    assert data_SHC_z.shape + (3,) == data_SHC_all.shape
    assert np.allclose(data_SHC_all[..., 2], data_SHC_z, atol=1e-7)
    assert result.results['SHC_all'].data[..., 2] == approx(result.results['SHC_::z'].data, abs=1e-7)





def test_Fe_gpaw_soc_z_tetra(system_Fe_gpaw_soc_z, check_Fe_gpaw_soc):
    check_Fe_gpaw_soc(system_Fe_gpaw_soc_z, suffix="z", use_symmetry=True, tetra=True,
                      extra_precision={"Morb_test": 1e-7, "ahc_test": 5e-4, 'Morb': 1e-7})


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_soc_111(system_Fe_gpaw_soc_111, check_Fe_gpaw_soc, use_symmetry):
    check_Fe_gpaw_soc(system_Fe_gpaw_soc_111, suffix="111",
                      use_symmetry=use_symmetry,
                      extra_precision={"Morb_test": 2e-7, "ahc_test": 1e-6, "Morb": 1e-7})


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_soc_angle(system_Fe_gpaw_soc_angle, check_Fe_gpaw_soc, use_symmetry):
    check_Fe_gpaw_soc(system_Fe_gpaw_soc_angle, suffix="angle",
                      use_symmetry=use_symmetry,
                      extra_precision={"Morb_test": 2e-7, "ahc_test": 1e-6, 'Morb': 1e-7})


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_Fe_gpaw_soc_angle_R(system_Fe_gpaw_soc_angle_R, check_Fe_gpaw_soc, use_symmetry):
    check_Fe_gpaw_soc(system_Fe_gpaw_soc_angle_R, suffix="angle",
                      use_symmetry=use_symmetry, R=True,
                      precision=-1e-8 if use_symmetry else -2e-5,
                      extra_precision={"Morb": 1e-7, "ahc_test": 1e-6, "Morb_test": 2e-7})
