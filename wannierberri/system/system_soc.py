import copy
from functools import cached_property
import os
import numpy as np

from ..symmetry.point_symmetry import PointGroup

from ..cached_einsum import cached_einsum
from ..fourier.rvectors import Rvectors
from ..w90files.soc import SOC
from ..factors import factor_spin

from .system_R import System_R
import logging
logger = logging.getLogger(__name__)


def get_torque_rotated(pauli_rotated):
    r"""
    Coefficients of the spin-orbit torque :math:`T = -i[S, H_{soc}]`, :math:`S = \sigma/2`,
    in the rotated spin basis of ``pauli_rotated`` (see :meth:`~wannierberri.w90files.soc.SOC.get_pauli_rotated`).
    With :math:`H_{soc} = \sum_c V_c \sigma_c` the torque is :math:`T_b = \sum_c V_c M_{cb}`,
    :math:`M_{cb} = -\frac{i}{2}[\sigma_b, \sigma_c]` (Cartesian components).
    :math:`-\langle T_b \rangle` is the derivative of the energy with respect to rotating the
    magnetization about the axis :math:`b`.

    Returns
    -------
    np.ndarray(shape=(2, 2, 3, 3), dtype=complex)
        indices [spin, spin, c, b]
    """
    sigma_bc = cached_einsum('ikb,kjc->ijcb', pauli_rotated, pauli_rotated)
    return -0.5j * (sigma_bc - sigma_bc.transpose(0, 1, 3, 2))


class SystemSOC(System_R):

    """
    A system that adds spin-orbit coupling (SOC) as a perturbation, based on the pure spin-up and spin-down systems.

    """

    half_wann_matrices = ['dV_soc', 'overlap_up_down']

    def __init__(self,
                 system_up,
                 system_down=None,
                 silent=True,
                 cell=None,
                 number_of_electrons=None,
                 ):
        self.needed_R_matrices = set()
        self.silent = silent
        assert isinstance(system_up, System_R), f"system_up must be an instance of System_R, got {type(system_up)}"
        self.system_up = system_up
        assert not system_up.is_phonon, "SystemSOC does not support phonons"
        if system_down is None:
            self.system_down = system_up
            self.nspin = 1
        else:
            assert isinstance(system_down, System_R), "system_down must be an instance of System_R"
            self.nspin = 2
            self.system_down = system_down
            assert system_up.num_wann == system_down.num_wann, \
                f"Number of Wannier functions must match for up and down systems ({system_up.num_wann} != {system_down.num_wann})"
            assert np.allclose(system_up.real_lattice, system_down.real_lattice), \
                f"Real lattices of up and down systems should match {system_up.real_lattice} != {system_down.real_lattice}"
            assert np.all(system_up.periodic == system_down.periodic), \
                f"Periodicities of up and down systems should match {system_up.periodic} != {system_down.periodic}"
            assert not system_up.is_phonon, "SystemSOC does not support phonons in down system"

        if number_of_electrons is None:
            if system_up.number_of_electrons is not None and system_down.number_of_electrons is not None:
                self.number_of_electrons = system_up.number_of_electrons + system_down.number_of_electrons
            else:
                self.number_of_electrons = None
        else:
            self.number_of_electrons = number_of_electrons


        self.is_phonon = False
        self.num_wann_scalar = system_up.num_wann
        self.num_wann = 2 * self.num_wann_scalar
        self.real_lattice = system_up.real_lattice
        self.periodic = system_up.periodic

        self.wannier_centers_cart = np.zeros((self.num_wann, 3), dtype=float)
        self.wannier_centers_cart[::2] = self.system_up.wannier_centers_cart
        self.wannier_centers_cart[1::2] = self.system_down.wannier_centers_cart

        self.pointgroup = PointGroup(real_lattice=self.real_lattice)
        self.force_internal_terms_only = any(
            [self.system_up.force_internal_terms_only, self.system_down.force_internal_terms_only])
        self.rvec = None
        self._XX_R = dict()
        if cell is not None:
            self.set_cell(**cell)
        else:
            self.cell = None
        self.Zeemann_B = None


    def swap_spin_channels(self):
        if self.nspin == 1:
            return self
        self.system_up, self.system_down = self.system_down, self.system_up
        self.wannier_centers_cart[::2], self.wannier_centers_cart[1::2] = self.wannier_centers_cart[1::2], self.wannier_centers_cart[::2].copy()
        if self.nspin == 2:
            self.rvec = self.rvec.get_reversed()
            for key in ["overlap_up_down", "dV_soc"]:
                if self.has_R_mat(key):
                    self.set_R_mat(key, self.get_R_mat(key).conj().swapaxes(1, 2), reset=True)



    def set_cell(self, positions, typat, magmoms_on_axis, **kwargs):
        self.cell = dict(positions=np.array(positions),
                         typat=np.array(typat),
                         magmoms_on_axis=np.array(magmoms_on_axis))
        return self



    def set_soc_axis(self, theta=0, phi=0, alpha_soc=1.0, units="radians"):
        units = units.lower()
        if units.startswith("r"):
            pass
        elif units.startswith("d"):
            theta = np.deg2rad(theta)
            phi = np.deg2rad(phi)
        else:
            raise ValueError(f"units must be 'radians' or 'degrees', got {units}, which is not recognized")
        assert self.has_soc, "SOC matrix must be set before setting the SOC axis"
        self.pauli_rotated = SOC.get_pauli_rotated(theta=theta, phi=phi)
        self.torque_rotated = get_torque_rotated(self.pauli_rotated)
        self.alpha_soc = alpha_soc

        if self.cell is not None:
            axis = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
            magmoms = self.cell["magmoms_on_axis"][:, None] * axis[None, :]
            logger.info(f"using magmoms \n {magmoms}")
            from irrep.spacegroup import SpaceGroup
            mag_group = SpaceGroup.from_cell(real_lattice=self.real_lattice,
                                    positions=self.cell["positions"],
                                    typat=self.cell["typat"],
                                    spinor=True,
                                    include_TR=True,
                                    magmom=magmoms)
            self.set_pointgroup(spacegroup=mag_group)

    @cached_property
    def essential_properties(self):
        return super().essential_properties + ['cell']

    def set_Zeeman_spin(self, B):
        "B is in Tesla"
        self.Zeemann_B = np.array(B) * factor_spin
        self.pointgroup = self.pointgroup.get_subgroup_preserving_mag_field(np.array(B))


    def to_npz(self, path, extra_properties=(), exclude_properties=(), R_matrices=None,
               overwrite=True, compressed=True):
        # if not self.silent:
        logger.info(f"Saving SystemSOC to {path}")
        super().to_npz(path, extra_properties=extra_properties, exclude_properties=exclude_properties, R_matrices=R_matrices,
                       overwrite=overwrite)
        if R_matrices is not None:
            R_matrices = set(R_matrices) - set(["overlap_up_down"])
        self.system_up.to_npz(path=os.path.join(path, "system_up"),
                              overwrite=overwrite, exclude_properties=exclude_properties,
                              R_matrices=R_matrices, compressed=compressed)
        if self.nspin == 2:
            self.system_down.to_npz(path=os.path.join(path, "system_down"),
                                    overwrite=overwrite, exclude_properties=exclude_properties,
                                    R_matrices=R_matrices, compressed=compressed)

    @property
    def has_soc(self):
        logger.debug("checking hassoc, nspin=%s, XXR keys : %s", self.nspin, list(self._XX_R.keys()))
        if self.nspin == 2:
            return (self.has_R_mat_all(['dV_soc', 'overlap_up_down']) and
                    self.system_up.has_R_mat('dV_soc') and
                    self.system_down.has_R_mat('dV_soc'))
        else:
            return self.system_up.has_R_mat('dV_soc')


    @classmethod
    def from_npz(cls, path, silent=True, exclude_properties=(), matrices=None):
        if not silent:
            logger.info(f"Loading SystemSOC from {path}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"directory {path} does not exist")
        system_up = System_R.from_npz(path=os.path.join(path, "system_up"), exclude_properties=exclude_properties, matrices=matrices)
        path_down = os.path.join(path, "system_down")
        if os.path.exists(path_down):
            system_down = System_R.from_npz(path=path_down, exclude_properties=exclude_properties, matrices=matrices)
        else:
            system_down = None
        system_soc = cls(system_up=system_up, system_down=system_down, silent=silent)
        system_soc.load_npz(path, exclude_properties=exclude_properties, matrices=matrices)
        return system_soc



    @classmethod
    def from_wannierdata(cls, wandata, symmetrize=True, ignore_soc=False,
                         theta=0, phi=0, alpha_soc=1.0, angle_units="radians",
                         **kwargs):
        # exit()
        if wandata.irreducible:
            symmetrize = True
        if wandata.has_file("soc"):
            soc = wandata.get_file("soc")
        else:
            if not ignore_soc:
                raise FileNotFoundError("SOC file not found in wandata, creating SystemSOC without SOC")
            soc = None

        system_up = System_R.from_wannierdata(wandata=wandata.data_up, symmetrize=symmetrize,
                                              soc=soc, soc_ispin=0, **kwargs)

        cell = wandata.cell
        if "altermagnetic_rotation_latt" in cell:
            altermag_rot = cell["altermagnetic_rotation_latt"]
            altermag_trans = cell["altermagnetic_translation_latt"]
            altermag_kmap = cell["altermagnetic_k_mapping"]
            altermag_kmap_isym = cell["altermagnetic_k_mapping_isym"]
            altermagnetic = True
            from irrep.symmetry_operation import SymmetryOperation
            symop = SymmetryOperation(rot=altermag_rot,
                                      trans=altermag_trans,
                                      Lattice=system_up.real_lattice,
                                      spinor=False, time_reversal=False)
        else:
            altermagnetic = False
            altermag_kmap = None
            altermag_kmap_isym = None

        if symmetrize:
            symmetrizer_up = wandata.data_up.symmetrizer

        if wandata.nspin == 2 and not altermagnetic:
            system_down = System_R.from_wannierdata(wandata=wandata.data_down, symmetrize=symmetrize,
                                                    soc=soc, soc_ispin=1, **kwargs)
        elif altermagnetic:
            system_down = copy.deepcopy(system_up)
            system_down.transform(symop)
        else:
            system_down = None
        system_soc = cls(system_up=system_up, system_down=system_down, cell=wandata.cell)

        kptirr, weights_k = wandata.data_up.kptirr_system


        if soc is not None and ((wandata.nspin == 2) or altermagnetic):
            chk_up = wandata.data_up.chk
            v_matrix_list_up = wandata.data_up.chk.v_matrix
            if altermagnetic:
                v_matrix_list_down = [symmetrizer_up.rotate_U(v_matrix_list_up[ik1],
                                                            ikirr=ik1,
                                                            isym=isym)
                                      for ik1, isym in zip(altermag_kmap, altermag_kmap_isym)]
                symmetrizer_down = symmetrizer_up.get_transformed_copy(symop)
            else:
                assert wandata.data_up.chk.num_kpts == wandata.data_down.chk.num_kpts, f"Number of k-points must match for up and down systems ({wandata.data_up.chk.num_kpts} != {wandata.data_down.chk.num_kpts})"
                assert np.all(wandata.data_up.chk.mp_grid == wandata.data_down.chk.mp_grid)
                assert np.allclose(wandata.data_up.chk.kpt_red, wandata.data_down.chk.kpt_red), f"k-point grids should match for up and down systems ({wandata.data_up.chk.kpt_red} != {wandata.data_down.chk.kpt_red})"
                v_matrix_list_down = wandata.data_down.chk.v_matrix
                if symmetrize:
                    symmetrizer_down = wandata.data_down.symmetrizer


            mp_grid = chk_up.mp_grid
            NK = chk_up.num_kpts

            ## up-down part
            rvec = Rvectors(lattice=system_up.real_lattice,
                            shifts_left_red=system_up.wannier_centers_red,
                            shifts_right_red=system_down.wannier_centers_red)
            rvec.set_Rvec(mp_grid=mp_grid, ws_tolerance=kwargs.get("ws_dist_tol", 1e-8))
            rvec.set_fft_q_to_R(kpt_red=chk_up.kpt_red, fftlib='fftw')

            overlap_q_H = soc.overlap
            dV_soc = soc.data
            overlap_ik = np.zeros((NK, system_up.num_wann, system_down.num_wann), dtype=complex)
            dV_soc_wann_ik = np.zeros((NK, system_up.num_wann, system_down.num_wann, 3), dtype=complex)
            for ik, w in zip(kptirr, weights_k):
                vt = v_matrix_list_up[ik].T.conj()
                v = v_matrix_list_down[ik]
                overlap_ik[ik] = w * (vt @ overlap_q_H[ik] @ v)
                dV_soc_wann_ik[ik] = w * cached_einsum("mi,cij,jn->mnc", vt, dV_soc[ik][0, 1][:, :, :][:, :, :], v)
            dV_soc_wann_R_01 = rvec.q_to_R(dV_soc_wann_ik)
            overlap_Rud = rvec.q_to_R(overlap_ik)
            system_soc.rvec = rvec
            system_soc.set_R_mat('dV_soc', dV_soc_wann_R_01)
            system_soc.set_R_mat('overlap_up_down', overlap_Rud)
            if symmetrize:
                from ..symmetry.sym_wann_2 import SymWann
                symm_wann_up_down = SymWann(
                    symmetrizer_left=symmetrizer_up,
                    symmetrizer_right=symmetrizer_down,
                    iRvec=system_soc.rvec.iRvec,
                    silent=True,
                )
                system_soc._XX_R, iRvec_new = symm_wann_up_down.symmetrize(XX_R=system_soc._XX_R)
                logger.debug("system_soc has matrices %s after symmetrization", list(system_soc._XX_R.keys()))
                rvec.iRvec = iRvec_new
                rvec.mp_grid = system_soc.rvec.mp_grid,
                rvec.clear_cached()
                system_soc.rvec = rvec
        system_soc.set_soc_axis(theta=theta, phi=phi, alpha_soc=alpha_soc, units=angle_units)
        return system_soc

    def get_energy_range(self):
        if self.system_down is None:
            return self.system_up.get_energy_range()
        else:
            E_min_up, E_max_up = self.system_up.get_energy_range()
            E_min_down, E_max_down = self.system_down.get_energy_range()
            return min(E_min_up, E_min_down), max(E_max_up, E_max_down)

    def get_system_R(self, SS=True, SOT=False):
        atoms_up = self.system_up.atom_centers_red
        atoms_down = self.system_down.atom_centers_red
        if atoms_up is not None and atoms_down is not None:
            from ..symmetry.unique_list import UniqueListMod1
            atoms_centers_red_merged = UniqueListMod1(atoms_up) + UniqueListMod1(atoms_down)
            print(f"atoms_centers_red_merged = {atoms_centers_red_merged}, len = {len(atoms_centers_red_merged)}")
            map_up_to_merged = []
            map_down_to_merged = []
            shifts_atom_up = []
            shifts_atom_down = []
            for atom in atoms_up:
                idx = atoms_centers_red_merged.index(atom)
                map_up_to_merged.append(idx)
                shifts_atom_up.append(atoms_centers_red_merged[idx] - atom)
            for atom in atoms_down:
                idx = atoms_centers_red_merged.index(atom)
                map_down_to_merged.append(idx)
                shifts_atom_down.append(atoms_centers_red_merged[idx] - atom)
            map_wan_to_atoms_merged = []
            shifts_wan_merged = []
            for i, (at_up, at_dw) in enumerate(zip(self.system_up.wannier_to_atom_map, self.system_down.wannier_to_atom_map)):
                map_wan_to_atoms_merged.append(map_up_to_merged[at_up])
                map_wan_to_atoms_merged.append(map_down_to_merged[at_dw])
                shifts_wan_merged.append(shifts_atom_up[at_up])
                shifts_wan_merged.append(shifts_atom_down[at_dw])
            map_wan_to_atoms_merged = np.array(map_wan_to_atoms_merged, dtype=int)
            shifts_wan_merged = np.round(shifts_wan_merged).astype(int)
        else:
            atoms_centers_red_merged = None
            map_wan_to_atoms_merged = None
            shifts_wan_merged = None


        from ..fourier.rvectors import merge_Rvectors
        rvectors_merged, rvectors_map_list = merge_Rvectors([self.system_up.rvec, self.system_down.rvec, self.rvec, self.rvec.get_reversed()])
        shifts_red = np.zeros((self.num_wann, 3))
        shifts_red[::2] = self.rvec.shifts_left_red
        shifts_red[1::2] = self.rvec.shifts_right_red
        rvectors_merged.shifts_left_red = shifts_red
        rvectors_merged.shifts_right_red = shifts_red


        wannames_up = self.system_up.wannier_names
        wannames_down = self.system_down.wannier_names
        if wannames_up is not None and wannames_down is not None:
            wannames_merged = []
            for n1, n2 in zip(wannames_up, wannames_down):
                wannames_merged.append(n1 + "_up")
                wannames_merged.append(n2 + "_down")
        else:
            wannames_merged = None
        system_R = System_R(
            wannier_names=wannames_merged,
            atom_centers=atoms_centers_red_merged,
            wannier_to_atom_map=map_wan_to_atoms_merged,
        )



        system_R.rvec = rvectors_merged
        system_R.is_phonon = self.is_phonon
        system_R.num_wann = self.num_wann
        system_R.real_lattice = self.real_lattice
        system_R.periodic = self.periodic.copy()
        system_R.wannier_centers_cart = self.wannier_centers_cart.copy()
        system_R.pointgroup = self.pointgroup
        system_R.force_internal_terms_only = self.force_internal_terms_only
        system_R.cell = self.cell.copy() if self.cell is not None else None

        dVsoc = np.zeros((rvectors_merged.nRvec, 2, 2, self.num_wann // 2, self.num_wann // 2, 3), dtype=complex)
        dVsoc[rvectors_map_list[0], 0, 0] = self.system_up.get_R_mat('dV_soc')
        dVsoc[rvectors_map_list[1], 1, 1] = self.system_down.get_R_mat('dV_soc')
        dVsoc[rvectors_map_list[2], 0, 1] = self.get_R_mat('dV_soc')
        dVsoc[rvectors_map_list[3], 1, 0] = self.get_R_mat('dV_soc').conj().swapaxes(1, 2)
        for key in list(self.system_up._XX_R.keys()) + (["SS"] if SS else []) + (["SOT"] of SOT else []):
            if key == "dV_soc":
                continue
            if key not in ["SS", "SOT"]:
                shape = self.system_up._XX_R[key].shape[3:]
                # shape = tuple()
            else:
                shape = (3,)
            logger.info(f"setting matrix {key} from system_up")
            matrix = np.zeros((rvectors_merged.nRvec, self.num_wann, self.num_wann) + shape, dtype=complex)
            if key == 'Ham':
                matrix[rvectors_map_list[0], ::2, ::2] = self.system_up.get_R_mat(key)
                matrix[rvectors_map_list[1], 1::2, 1::2] = self.system_down.get_R_mat(key)
                for i in range(2):
                    for j in range(2):
                        matrix[:, i::2, j::2] += cached_einsum("rmnc...,c->rmn...", dVsoc[:, i, j, :, :, :], self.pauli_rotated[i, j, :]) * self.alpha_soc
            elif key == 'SOT':
                for i in range(2):
                    for j in range(2):
                        matrix[:, i::2, j::2] = cached_einsum("rmnc,cb->rmnb", dVsoc[:, i, j], self.torque_rotated[i, j]) * self.alpha_soc
            elif key == 'SS':
                iR0 = rvectors_merged.iR0
                SSk = np.zeros((rvectors_merged.nRvec, self.num_wann, self.num_wann, 3), dtype=complex)
                rng = np.arange(0, self.num_wann, 2)
                SSk[iR0, rng, rng, :] = self.pauli_rotated[0, 0, None, None, :]
                SSk[iR0, rng + 1, rng + 1, :] = self.pauli_rotated[1, 1, None, None, :]
                if self.nspin == 2:
                    overlap = self.get_R_mat('overlap_up_down')[:, :, :, None]
                    SSk[rvectors_map_list[2], 0::2, 1::2, :] = overlap * self.pauli_rotated[None, 0, 1, None, None, :]
                    SSk[rvectors_map_list[3], 1::2, 0::2, :] = overlap.conj().swapaxes(1, 2) * self.pauli_rotated[None, 1, 0, None, None, :]
                else:
                    SSk[iR0, rng, rng + 1, :] = self.pauli_rotated[0, 1, None, None, :]
                    SSk[iR0, rng + 1, rng, :] = self.pauli_rotated[1, 0, None, None, :]
                matrix = SSk
            else:
                matrix[rvectors_map_list[0], ::2, ::2] += self.system_up.get_R_mat(key)
                matrix[rvectors_map_list[1], 1::2, 1::2] += self.system_down.get_R_mat(key)
            system_R.set_R_mat(key, matrix)
        if self.Zeemann_B is not None:
            system_R.set_R_mat('Ham', system_R.get_R_mat('SS') @ self.Zeemann_B, add=True)

        def interleave(a, b):
            res = []
            for i in range(max(len(a), len(b))):
                if i < len(a):
                    res.append(a[i])
                if i < len(b):
                    res.append(b[i])
            return np.array(res)

        if shifts_wan_merged is not None:
            system_R.shift_wannier_centers(shifts=shifts_wan_merged)
            map_up = map_wan_to_atoms_merged[::2]
            map_down = map_wan_to_atoms_merged[1::2]
            nat = len(atoms_centers_red_merged)
            new_wann_indices = []
            for i in range(nat):
                wann_up = np.where(map_up == i)[0] * 2
                wann_down = np.where(map_down == i)[0] * 2 + 1
                new_wann_indices.append(interleave(wann_up, wann_down))
            new_wann_indices = np.concatenate(new_wann_indices)
            system_R.reorder(new_wann_indices)
        return system_R
