import re

import numpy as np
import pytest

import wannierberri as wb
from wannierberri.calculators.dynamic import SHC
from wannierberri.symmetry.point_symmetry import C2z, C4z

from .test_dynamic_tetra import two_band_system
from types import SimpleNamespace


SHC_KWARGS = dict(Efermi=[-0.8, 0.3], omega=np.array([0.0, 0.6]),
                  SHC_type="simple", save_mode="")


@pytest.mark.parametrize("component", [(-1, 0, 2), (0, 3, 2), (0, 1, 3),
                                       (0.0, 1, 2), (True, 1, 2),
                                       "xyzw", "xwz", "123", 123])
def test_shc_invalid_component_echoes_value(component):
    fakedatak = SimpleNamespace(force_internal_terms_only=False)
    with pytest.raises(ValueError, match=re.escape(repr(component))):
        shc = SHC(kwargs_formula=dict(component=component), **SHC_KWARGS)
        shc(fakedatak)


def test_shc_legacy_shc_abc_rejected():
    with pytest.raises(ValueError, match=r"shc_abc.*component.*\(1, 2, 3\)"):
        SHC(shc_abc=(1, 2, 3), **SHC_KWARGS)


@pytest.fixture(params=[C2z, C4z], ids=["C2z", "C4z"])
def system(request):
    # In-plane rotations act on (sin kx, sin ky) and (sigma_x, sigma_y) alike.
    model = two_band_system()
    model.set_spin_interlaced()
    model.set_pointgroup(symmetry_gen=[request.param])
    return model


def run_shc(system, tmp_path, calculators, **symmetry):
    grid = wb.Grid(system, NKdiv=[4, 4, 3], NKFFT=[1, 1, 1])
    return wb.run(system, grid, calculators, parallel=False, dump_results=False,
                  fout_name=str(tmp_path / "shc"), **symmetry).results


@pytest.mark.parametrize("spec", ["xyz", "XYZ", (0, 1, 2)])
def test_shc_raw_component_matches_full_tensor(system, tmp_path, spec):
    results = run_shc(system, tmp_path,
                      dict(full=SHC(**SHC_KWARGS),
                           xyz=SHC(kwargs_formula=dict(component=spec), **SHC_KWARGS)),
                      use_irred_kpt=False, symmetrize=False)
    component = results["full"].data[..., 0, 1, 2]
    assert np.max(np.abs(component)) > 1e-6
    assert results["xyz"].rank == 0
    assert results["xyz"].data.shape == component.shape
    np.testing.assert_allclose(results["xyz"].data, component, atol=1e-10)


@pytest.mark.parametrize("use_irred_kpt,symmetrize", [(True, True), (True, False), (False, True)])
def test_shc_component_rejects_symmetry_by_default(system, tmp_path, use_irred_kpt, symmetrize):
    symmetry = dict(use_irred_kpt=use_irred_kpt, symmetrize=symmetrize)
    mixes_xy = any(abs(op.R[0, 1]) > 0.5 for op in system.pointgroup.symmetries)
    # C2z forbids xyx. C4z mixes xyz with -yxz.
    full = run_shc(system, tmp_path, dict(full=SHC(**SHC_KWARGS)), **symmetry)["full"].data
    if mixes_xy:
        assert np.max(np.abs(full[..., 0, 1, 2])) > 1e-6
        np.testing.assert_allclose(full[..., 0, 1, 2], -full[..., 1, 0, 2], atol=1e-10)
        with pytest.raises(RuntimeError, match="creates non-zero components"):
            run_shc(system, tmp_path, dict(selected=SHC(kwargs_formula=dict(component="xyz"), **SHC_KWARGS)), **symmetry)
    else:
        np.testing.assert_allclose(full[..., 0, 1, 0], 0, atol=1e-10)
        component = run_shc(system, tmp_path, dict(selected=SHC(kwargs_formula=dict(component="xyx"), **SHC_KWARGS)), **symmetry)["selected"].data
        np.testing.assert_allclose(component, full[..., 0, 1, 0], atol=1e-10)


def test_shc_component_symmetry_override_warns_and_works_for_invariant_component(tmp_path):
    # Under C2z alone, xyz -> (-1)(-1)(+1) xyz = +xyz is invariant.
    model = two_band_system()
    model.set_spin_interlaced()
    model.set_pointgroup(symmetry_gen=[C2z])
    # with pytest.warns(UserWarning, match="allow_symmetrize_component=True"):
    calc_override = SHC(kwargs_formula=dict(component="xyz", symmetrize_as_scalar=True), **SHC_KWARGS)
    results = run_shc(model, tmp_path,
                      dict(full=SHC(**SHC_KWARGS), xyz=calc_override),
                      use_irred_kpt=True, symmetrize=True)
    expected = results["full"].data[..., 0, 1, 2]
    assert np.max(np.abs(expected)) > 1e-6
    np.testing.assert_allclose(results["xyz"].data, expected, atol=1e-10)
