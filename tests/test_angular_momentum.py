import copy

import pytest
from .common import ROOT_DIR

from wannierberri.symmetry.angular_momentum import get_L_shell
import numpy as np
import os
from wannierberri.symmetry.projections import ProjectionsSet, Projection
from irrep.spacegroup import SpaceGroup

from wannierberri.w90files.wandata_soc import WannierDataSOC
from wannierberri.system.system_soc import SystemSOC
from .test_formula import get_datak

r3 = np.sqrt(3)
r6 = np.sqrt(6)
r6h = np.sqrt(6) / 2
r10h = np.sqrt(10) / 2

# s: ['s']
L_s = np.zeros((3, 1, 1), dtype=complex)

# p: ['pz', 'px', 'py']
L_p = np.array([
    # Lx
    [[0, 0, 1j],
     [0, 0, 0],
     [-1j, 0, 0]],
    # Ly
    [[0, -1j, 0],
     [1j, 0, 0],
     [0, 0, 0]],
    # Lz
    [[0, 0, 0],
     [0, 0, -1j],
     [0, 1j, 0]],
], dtype=complex)

# d: ['dz2', 'dxz', 'dyz', 'dx2-y2', 'dxy']
L_d = np.array([
    # Lx
    [[0, 0, 1j * r3, 0, 0],
     [0, 0, 0, 0, 1j],
     [-1j * r3, 0, 0, -1j, 0],
     [0, 0, 1j, 0, 0],
     [0, -1j, 0, 0, 0]],
    # Ly
    [[0, -1j * r3, 0, 0, 0],
     [1j * r3, 0, 0, -1j, 0],
     [0, 0, 0, 0, -1j],
     [0, 1j, 0, 0, 0],
     [0, 0, 1j, 0, 0]],
    # Lz
    [[0, 0, 0, 0, 0],
     [0, 0, -1j, 0, 0],
     [0, 1j, 0, 0, 0],
     [0, 0, 0, 0, -2j],
     [0, 0, 0, 2j, 0]],
], dtype=complex)

# f: ['fz3', 'fxz2', 'fyz2', 'fzx2-zy2', 'fxyz', 'fx3-3xy2', 'f3yx2-y3']
L_f = np.array([
    # Lx
    [[0, 0, 1j * r6, 0, 0, 0, 0],
     [0, 0, 0, 0, 1j * r10h, 0, 0],
     [-1j * r6, 0, 0, -1j * r10h, 0, 0, 0],
     [0, 0, 1j * r10h, 0, 0, 0, 1j * r6h],
     [0, -1j * r10h, 0, 0, 0, -1j * r6h, 0],
     [0, 0, 0, 0, 1j * r6h, 0, 0],
     [0, 0, 0, -1j * r6h, 0, 0, 0]],
    # Ly
    [[0, -1j * r6, 0, 0, 0, 0, 0],
     [1j * r6, 0, 0, -1j * r10h, 0, 0, 0],
     [0, 0, 0, 0, -1j * r10h, 0, 0],
     [0, 1j * r10h, 0, 0, 0, -1j * r6h, 0],
     [0, 0, 1j * r10h, 0, 0, 0, -1j * r6h],
     [0, 0, 0, 1j * r6h, 0, 0, 0],
     [0, 0, 0, 0, 1j * r6h, 0, 0]],
    # Lz
    [[0, 0, 0, 0, 0, 0, 0],
     [0, 0, -1j, 0, 0, 0, 0],
     [0, 1j, 0, 0, 0, 0, 0],
     [0, 0, 0, 0, -2j, 0, 0],
     [0, 0, 0, 2j, 0, 0, 0],
     [0, 0, 0, 0, 0, 0, -3j],
     [0, 0, 0, 0, 0, 3j, 0]],
], dtype=complex)

L_dict = {"s": L_s, "p": L_p, "d": L_d, "f": L_f}

# sanity check
if __name__ == '__main__':
    for l, L in enumerate([L_s, L_p, L_d, L_f]):
        Lx, Ly, Lz = L
        assert np.allclose(Lx, Lx.conj().T)
        assert np.allclose(Lx @ Ly - Ly @ Lx, 1j * Lz)
        assert np.allclose(Ly @ Lz - Lz @ Ly, 1j * Lx)
        assert np.allclose(Lz @ Lx - Lx @ Lz, 1j * Ly)
        assert np.allclose(Lx @ Lx + Ly @ Ly + Lz @ Lz, l * (l + 1) * np.eye(2 * l + 1))
    print("ok")


shells = [["s"],
          ["pz", "px", "py"],
          ["dz2", "dxz", "dyz", "dx2-y2", "dxy"],
          ["fz3", "fxz2", "fyz2", "fzx2-zy2", "fxyz", "fx3-3xy2", "f3yx2-y3"]]
shell_names = ["s", "p", "d", "f"]


@pytest.mark.parametrize("l", [0, 1, 2, 3])
def test_get_l_shell(l):
    assert np.allclose(get_L_shell(tuple(shells[l])), L_dict[shell_names[l]])



@pytest.mark.parametrize("l", [0, 1, 2, 3])
def test_commutation_relations(l):
    shell = shells[l]
    # randomly permute the orbitals
    perm = np.random.permutation(len(shell))
    shell = [shell[i] for i in perm]
    L = get_L_shell(tuple(shell))
    Lx, Ly, Lz = L
    # check commutation relations
    assert np.allclose(Lx, Lx.conj().T)
    assert np.allclose(Lx @ Ly - Ly @ Lx, 1j * Lz)
    assert np.allclose(Ly @ Lz - Lz @ Ly, 1j * Lx)
    assert np.allclose(Lz @ Lx - Lx   @ Lz, 1j * Ly)
    assert np.allclose(Lx @ Lx + Ly @ Ly + Lz @ Lz, l * (l + 1) * np.eye(2 * l + 1))



def test_projection_L():
    from irrep.spacegroup import SpaceGroup
    sg = SpaceGroup.get_trivial(lattice=np.eye(3))
    from wannierberri.symmetry.projections import Projection
    ps = Projection(position_num=[[0, 0, 0]], orbital="s", zaxis=[0, 0, 1], xaxis=[1, 0, 0], spacegroup=sg)
    L = ps.get_orbital_moment_matrix()
    Lp = get_L_shell(tuple(["s"])).transpose(1, 2, 0)
    assert np.allclose(L, Lp)
    assert np.allclose(L, 0)

    p0 = Projection(position_num=[[0, 0, 0]], orbital="p", zaxis=[0, 0, 1], xaxis=[1, 0, 0], spacegroup=sg)
    L0 = p0.get_orbital_moment_matrix()
    L0p = get_L_shell(tuple(["pz", "px", "py"])).transpose(1, 2, 0)
    assert np.allclose(L0, L0p)

    # this is like having non-rotated basis, buit the orbitals are pz, py, -px
    p1 = Projection(position_num=[[0, 0, 0]], orbital="p", zaxis=[0, 0, 1], xaxis=[0, 1, 0], spacegroup=sg)
    L1 = p1.get_orbital_moment_matrix()
    L1p = get_L_shell(tuple(["pz", "py", "px"])).transpose(1, 2, 0)
    L1p[2, :, :] = -L1p[2, :, ::]
    L1p[:, 2, :] = -L1p[:, 2, :]
    assert np.allclose(L1, L1p)



def test_ohe(system_Fe_gpaw_soc_z):
    sg = SpaceGroup.get_trivial(lattice=np.eye(3))
    proj_s = Projection(position_num=[[0., 0, 0]], orbital='s', spacegroup=sg)
    proj_p = Projection(position_num=[[0., 0, 0]], orbital='p', spacegroup=sg)
    proj_d = Projection(position_num=[[0., 0, 0]], orbital='d', spacegroup=sg)
    projections = ProjectionsSet([proj_s, proj_p, proj_d])
    system = copy.deepcopy(system_Fe_gpaw_soc_z)
    system.set_LL_from_projections(projections)
    L = system.system_up.get_R_mat("LL")[system.rvec.iR0]
    print("L-matrix shape:", L.shape)
    print("Lz = 'n", L[:, :, 2])
    print("Lx = 'n", L[:, :, 0])
    print("Ly = 'n", L[:, :, 1])

    from wannierberri.calculators.dynamic import SHC
    shc = SHC(SHC_type="orb_loc", Efermi=np.linspace(8.5, 10, 16),
              omega=np.arange(0.0, 7.1, 1.0), smr_fixed_width=2.20, smr_type="Gaussian")
    data_k = get_datak(system)
    shc_result = shc(data_k)
    print(f"Norm of SHC result: {np.linalg.norm(shc_result.data)}")



def test_oam():
    from gpaw import GPAW
    path_data = os.path.join(ROOT_DIR, "data", "Fe-gpaw-irred")
    calc = GPAW(path_data + "/Fe-nscf-irred-222.gpw", txt=None)
    sg = SpaceGroup.from_gpaw(calc)
    proj_s = Projection(position_num=[[0., 0, 0]], orbital='s', spacegroup=sg)
    proj_p = Projection(position_num=[[0., 0, 0]], orbital='p', spacegroup=sg)
    proj_d = Projection(position_num=[[0., 0, 0]], orbital='d', spacegroup=sg)
    projections = ProjectionsSet([proj_s, proj_p, proj_d])
    wandata = WannierDataSOC.from_gpaw(calc, files=["chk", "eig", "amn", "mmn", "symmetrizer", "oam", "soc"],
                                       irreducible=True,
                                       mp_grid=[2, 2, 2],
                                       projections=projections)
    wandata.wannierise(num_iter=5)
    for ik, data in wandata.data_up.get_file("oam").data.items():
        print(f"K-point {ik}: {np.linalg.norm(data)}")
    system = SystemSOC.from_wannierdata(wandata, LL=True)
    print(system.system_down.get_R_mat('LL'))


def _fake_bandstructure(P):
    """Minimal stand-in for irrep's BandStructure: one k point with PAW projections P (nbands, nproj)."""
    from types import SimpleNamespace
    return SimpleNamespace(spinor=False, num_k=1, num_bands=P.shape[0], kpoints=[None],
                           kpoints_paw=[SimpleNamespace(proj=P)])


# two GPAW-like setups: l_j and n_j (n < 0: unbound partial wave)
PAW_SETUPS = [([0, 0, 1, 1, 2, 2], [4, 4, 4, -1, 3, -1]),
              ([0, 1, 1, 2], [3, 3, -1, -1])]


def _random_projections(nbands=4, seed=0):
    rng = np.random.default_rng(seed)
    nproj = sum(2 * l + 1 for l_j, _ in PAW_SETUPS for l in l_j)
    return rng.normal(size=(nbands, nproj)) + 1j * rng.normal(size=(nbands, nproj))


def test_oam_block_index_matches_gpaw_orbmag():
    """OAM.from_bandstructure with paw_setups (default) against GPAW's own one-centre orbital moment
    (gpaw.new.orbmag.calculate_orbmag_from_density: bound partial waves only, weight 1), band by band."""
    orbmag = pytest.importorskip("gpaw.new.orbmag")
    from wannierberri.w90files.oam import OAM
    P = _random_projections()
    oam = OAM.from_bandstructure(_fake_bandstructure(P), paw_setups=[(l, n, None) for l, n in PAW_SETUPS])
    offsets = np.cumsum([0] + [sum(2 * l + 1 for l in l_j) for l_j, _ in PAW_SETUPS])
    for ib in range(P.shape[0]):
        D_asii = {}
        for a, (s, e) in enumerate(zip(offsets[:-1], offsets[1:])):
            D = np.zeros((4, e - s, e - s), complex)
            D[0] = np.outer(P[ib, s:e].conj(), P[ib, s:e])
            D_asii[a] = D
        ref = orbmag.calculate_orbmag_from_density(D_asii, [n for _, n in PAW_SETUPS], [l for l, _ in PAW_SETUPS]).sum(0)
        assert oam.data[0][ib, ib].real == pytest.approx(ref, abs=1e-12)


def test_oam_paw_overlap():
    """paw_overlap=True: with S = identity the cross terms vanish and every partial wave (bound or not) has weight 1,
    i.e. the plain l_list result; a non-trivial S changes the result (control)."""
    from wannierberri.w90files.oam import OAM
    P = _random_projections(seed=1)
    bs = _fake_bandstructure(P)
    eye = [(l, n, np.eye(len(l))) for l, n in PAW_SETUPS]
    with_S = OAM.from_bandstructure(bs, paw_setups=eye, paw_overlap=True).data[0]
    plain = OAM.from_bandstructure(bs, l_list=[l for l_j, _ in PAW_SETUPS for l in l_j]).data[0]
    assert with_S == pytest.approx(plain, abs=1e-12)
    rng = np.random.default_rng(2)
    full = [(l, n, (lambda A: A @ A.T)(rng.normal(size=(len(l), len(l))))) for l, n in PAW_SETUPS]
    other = OAM.from_bandstructure(bs, paw_setups=full, paw_overlap=True).data[0]
    assert np.abs(other - plain).max() > 1e-3
