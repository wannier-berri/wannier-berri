import pytest
from wannierberri.calculators.static import LFAHE_spin_fsea, LFAHE_spin_fsurf, AHC, LFAHE_spin
from wannierberri.calculators import TabulatorAll
from wannierberri.data_K.data_K_R import Data_K_R
from wannierberri import run
from wannierberri.grid import Grid
import numpy as np
from copy import deepcopy
from .common import OUTPUT_DIR

plot_result = False  # Set to True to plot the results for visual inspection


@pytest.mark.parametrize("B_tesla", [10, 50, 100])
def test_LFAHE_vs_FiniteField(B_tesla, system_Haldane_double):
    system = system_Haldane_double
    system_magnetic = deepcopy(system)
    system_magnetic.set_Zeeman_spin(B=np.array([0, 0, B_tesla]))
    EFermi = np.linspace(-1.8, -1.2, 61)
    kwargs = dict(Efermi=EFermi, tetra=True)
    kwargs_ext = dict(kwargs_formula=dict(internal_terms=False, external_terms=True), **kwargs)
    kwargs_int = dict(kwargs_formula=dict(internal_terms=True, external_terms=False), **kwargs)
    grid = Grid(system, NK=(60, 60, 1), NKFFT=(6, 6, 1))
    calculators_mag = {}
    calculators_nomag = {}
    calculators_mag["AHC_int"] = AHC(**kwargs_int)
    calculators_mag["AHC_ext"] = AHC(**kwargs_ext)
    calculators_nomag["LFAHE_spin_fsea_int"] = LFAHE_spin_fsea(**kwargs_int)
    calculators_nomag["LFAHE_spin_fsea_ext"] = LFAHE_spin_fsea(**kwargs_ext)
    calculators_nomag["LFAHE_spin_fsurf_int"] = LFAHE_spin_fsurf(**kwargs_int)
    calculators_nomag["LFAHE_spin_fsurf_ext"] = LFAHE_spin_fsurf(**kwargs_ext)

    kwargs_run = dict(grid=grid, use_irred_kpt=False, symmetrize=False)  # do not use symmetry because tetrahedron is not very symmetric
    result_non_magnetic = run(system, calculators=calculators_nomag, **kwargs_run).results
    result_magnetic = run(system_magnetic, calculators=calculators_mag, **kwargs_run).results

    for term in ["int", "ext"]:
        ahc_Z_fsurf = result_non_magnetic[f"LFAHE_spin_fsurf_{term}"].data[:, 2, 2]
        ahc_Z_fsea = result_non_magnetic[f"LFAHE_spin_fsea_{term}"].data[:, 2, 2]
        AHC_finiteB = result_magnetic[f"AHC_{term}"].data[:, 2]
        ahc_linear = (ahc_Z_fsurf + ahc_Z_fsea) * B_tesla
        if plot_result:
            from matplotlib import pyplot as plt
            plt.close('all')
            plt.plot(EFermi, AHC_finiteB, label=f"AHC_{term} with B={B_tesla} T")
            plt.plot(EFermi, ahc_linear, label=f"LFAHE_{term} with B={B_tesla} T", linestyle="--")
            plt.plot(EFermi, ahc_Z_fsea * B_tesla, label=f"fermi-sea {term} with B={B_tesla} T", linestyle=":")
            plt.plot(EFermi, ahc_Z_fsurf * B_tesla, label=f"fermi-surface {term} with B={B_tesla} T", linestyle=":")
            plt.title(f"AHC {term} comparison for B={B_tesla} T")
            plt.xlabel("Energy (eV)")
            plt.ylabel("AHC (S/m)")
            plt.legend()
            plt.savefig(f"{OUTPUT_DIR}/AHC_comparison_{term}_B{B_tesla}.png")
            plt.close()
        diff = np.max(np.abs(ahc_linear - AHC_finiteB))
        maxval = np.max(np.abs([ahc_linear, AHC_finiteB]))
        assert diff < maxval * 2e-2, f"LFAHE and finite B field AHC do not match for term {term} and B={B_tesla} T. The maximum difference is {diff} S/m with maxval={maxval} S/m"


def test_sanity(system_Haldane_double):
    system = system_Haldane_double
    EFermi = np.linspace(-1.8, -1.2, 61)
    kwargs = dict(Efermi=EFermi, tetra=True)
    kwargs_ext = dict(kwargs_formula=dict(internal_terms=False, external_terms=True), **kwargs)
    kwargs_int = dict(kwargs_formula=dict(internal_terms=True, external_terms=False), **kwargs)
    grid = Grid(system, NK=(12, 12, 1), NKFFT=(6, 6, 1))
    calculators_nomag = {}
    calculators_nomag["LFAHE_spin_fsea_int"] = LFAHE_spin_fsea(**kwargs_int)
    calculators_nomag["LFAHE_spin_fsea_ext"] = LFAHE_spin_fsea(**kwargs_ext)
    calculators_nomag["LFAHE_spin_fsurf_int"] = LFAHE_spin_fsurf(**kwargs_int)
    calculators_nomag["LFAHE_spin_fsurf_ext"] = LFAHE_spin_fsurf(**kwargs_ext)
    calculators_nomag["LFAHE_spin_ext"] = LFAHE_spin(**kwargs_ext)
    calculators_nomag["LFAHE_spin_int"] = LFAHE_spin(**kwargs_int)
    calculators_nomag["LFAHE_spin"] = LFAHE_spin(**kwargs)
    calculators_nomag["LFAHE_spin_fsea"] = LFAHE_spin_fsea(**kwargs)
    calculators_nomag["LFAHE_spin_fsurf"] = LFAHE_spin_fsurf(**kwargs)
    B = np.random.rand(3)  # random B field direction
    B_normalized = B / np.linalg.norm(B)

    calculators_nomag["LFAHE_spin_fsea_dir"] = LFAHE_spin_fsea(**kwargs, kwargs_formula=dict(Bdirection=B))


    kwargs_run = dict(grid=grid, use_irred_kpt=False, symmetrize=False)  # do not use symmetry because tetrahedron is not very symmetric
    result_non_magnetic = run(system, calculators=calculators_nomag, **kwargs_run).results

    # first test additivity of fsea and fsurf
    for terms in ["_int", "_ext", ""]:
        r_fsea = result_non_magnetic[f"LFAHE_spin_fsea{terms}"]
        r_fsurf = result_non_magnetic[f"LFAHE_spin_fsurf{terms}"]
        r_sum = result_non_magnetic[f"LFAHE_spin{terms}"]
        diff = (r_sum - r_fsea - r_fsurf)._maxval
        assert diff < 1e-10, f"fsea{terms} and fsurf{terms} do not add up to total, maximum difference is {diff}"

    for term in ["", "_fsea", "_fsurf"]:
        r_ext = result_non_magnetic[f"LFAHE_spin{term}_ext"]
        r_int = result_non_magnetic[f"LFAHE_spin{term}_int"]
        r_sum = result_non_magnetic[f"LFAHE_spin{term}"]
        diff = (r_sum - r_ext - r_int)._maxval
        assert diff < 1e-10, f"ext{term} and int{term} do not add up to total, maximum difference is {diff}"

    LFAHE_on_direction = result_non_magnetic["LFAHE_spin_fsea"].data @ B_normalized
    LFAHE_on_direction_dir = result_non_magnetic["LFAHE_spin_fsea_dir"].data
    diff = np.max(np.abs(LFAHE_on_direction - LFAHE_on_direction_dir))
    assert diff < 1e-10, f"LFAHE_spin_fsea on direction {B} does not match LFAHE_spin_fsea_dir, maximum difference is {diff}"


def test_LFAHE_spin_kresolved_pointwise(system_Haldane_double):
    grid = Grid(system_Haldane_double, NK=(4, 4, 1), NKFFT=(4, 4, 1))
    data = Data_K_R(system_Haldane_double, grid=grid, dK=np.zeros(3))
    kwargs = dict(Efermi=np.linspace(-1.8, -1.2, 21), save_mode="")
    resolved = LFAHE_spin(k_resolved=True, **kwargs)
    integrated = LFAHE_spin(**kwargs)

    sea = resolved.fsea(data)
    surf = resolved.fsurf(data)
    assert np.max(np.abs(sea.data)) > 1e-6
    assert np.max(np.abs(surf.data)) > 1e-6

    total = resolved(data)
    assert total.nk == data.nk
    assert total.fit(sea)
    np.testing.assert_allclose(total.data, sea.data + surf.data, atol=1e-10)
    np.testing.assert_array_equal(total.other_properties["efermi"], sea.other_properties["efermi"])
    np.testing.assert_allclose(total.data.mean(axis=0), integrated(data).data, atol=1e-10)


@pytest.mark.parametrize("tetra", [False, True])
def test_LFAHE_spin_kresolved_tabulator_all(system_Haldane_double, tmp_path, tetra):
    grid = Grid(system_Haldane_double, NK=(6, 6, 1), NKFFT=(3, 3, 1))
    kwargs = dict(Efermi=np.linspace(-1.8, -1.2, 21), tetra=tetra)
    calculators = {
        "lfahe": LFAHE_spin(**kwargs),
        "tab": TabulatorAll(
            {
                "lfahe": LFAHE_spin(k_resolved=True, **kwargs),
                "fsea": LFAHE_spin_fsea(k_resolved=True, **kwargs),
                "fsurf": LFAHE_spin_fsurf(k_resolved=True, **kwargs),
            },
            mode="grid",
        ),
    }
    res = run(
        system_Haldane_double,
        grid=grid,
        calculators=calculators,
        parallel=False,
        dump_results=False,
        fout_name=str(tmp_path / "lfahe_tab"),
        use_irred_kpt=False,
        symmetrize=False,
    ).results

    tab = res["tab"]
    tab_lfahe = tab.results["lfahe"].data
    tab_fsea = tab.results["fsea"].data
    tab_fsurf = tab.results["fsurf"].data
    assert tab.results["lfahe"].nk == len(tab.kpoints) == 36
    assert np.max(np.abs(tab_fsea)) > 1e-6
    assert np.max(np.abs(tab_fsurf)) > 1e-6
    np.testing.assert_allclose(tab_lfahe, tab_fsea + tab_fsurf, atol=1e-10)
    np.testing.assert_allclose(tab_lfahe.mean(axis=0), res["lfahe"].data, atol=1e-10)

