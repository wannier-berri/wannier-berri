from copy import deepcopy
from .common import OUTPUT_DIR, REF_DIR
import numpy as np
import os


def test_finite_field(system_Fe_W90):
    B_tesla = np.array([0.123, 0.456, 0.789]) * 100
    system = deepcopy(system_Fe_W90)
    system.add_Zeeman_spin(B=B_tesla)
    H_Z = system.get_R_mat('Ham')
    fname = "Fe_W90_Ham_with_B.npy"
    np.save(os.path.join(OUTPUT_DIR, fname), H_Z)
    H_Z_ref = np.load(os.path.join(REF_DIR, "systems", "Fe_W90_Ham_with_B.npy"))
    # order of R-vectors may be different, the original order was not saved, so we compare only permutation-invariant quantities
    assert np.allclose(H_Z.sum(axis=0), H_Z_ref.sum(axis=0), atol=1e-8), f"Hamiltonian with B field does not match reference for {fname}"
    assert np.allclose(abs(H_Z).sum(axis=0), abs(H_Z_ref).sum(axis=0), atol=1e-8), f"Hamiltonian with B field does not match reference for {fname}"


def test_finite_B_soc(system_Fe_gpaw_soc_angle, system_Fe_gpaw_soc_angle_R):
    B_tesla = np.array([0.123, 0.456, 0.789]) * 200
    system_soc = deepcopy(system_Fe_gpaw_soc_angle)
    system_R = deepcopy(system_Fe_gpaw_soc_angle_R)
    system_R2 = system_soc.get_system_R()
    assert np.allclose(system_R2.get_R_mat('Ham'), system_R.get_R_mat('Ham'), atol=1e-8), "Hamiltonian without B field does not match between system_R and system_soc.get_system_R()"
    system_R2 = system_soc.get_system_R()
    assert np.allclose(system_R2.get_R_mat('Ham'), system_R.get_R_mat('Ham'), atol=1e-8), "Hamiltonian without B field does not match between system_R and system_soc.get_system_R()"

    system_R.add_Zeeman_spin(B=B_tesla)
    system_soc.add_Zeeman_spin(B=B_tesla)
    system_R2 = system_soc.get_system_R()
    Hold = system_R.get_R_mat('Ham')
    Hnew = system_R2.get_R_mat('Ham')
    diff = np.abs(Hold - Hnew)
    if diff.max() > 1e-5:
        msg = f"Hamiltonian with B field does not match between system_R and system_soc.get_system_R(), max difference: {diff.max()}\n"
        sel = np.where(diff > 1e-5)
        for i, j, k in zip(*sel):
            msg += f"iR={i}, iwf={j}, iwf'={k}: Hold={Hold[i, j, k]}, Hnew={Hnew[i, j, k]}, diff={diff[i, j, k]}\n"
        raise AssertionError(msg)

    path, bands_soc_B = system_soc.get_bandstructure(dk=0.1)
    bands_R_B = system_R.get_bandstructure(path=path)
    assert np.allclose(bands_soc_B.results["Energy"].data, bands_R_B.results["Energy"].data, atol=1e-5), "Bandstructure with B field does not match between system_R and system_soc.get_system_R()"
