from collections import defaultdict
from datetime import datetime
import functools
from itertools import islice
import multiprocessing
import numpy as np
from ..symmetry.projections import ProjectionsSet
from ..symmetry.unique_list import UniqueListMod1

from .w90file import W90_file, auto_kptirr, check_shape
import logging
logger = logging.getLogger(__name__)


class AMN(W90_file):
    """
    Class to store the projection of the wavefunctions on the initial Wannier functions
    AMN.data[ik][ib, iw] = <u_{ib,k}|w_{iw}>

    Parameters
    ----------
    data : dict(int, numpy.ndarray(shape=(NB, NW), dtype=complex))
        the projections, one array for each k-point (see Attributes)
    NK : int
        the total number of k-points (including those which are not stored)

    Attributes
    ----------
    NB : int
        number of bands
    NW : int
        number of Wannier functions
    NK : int
        number of k-points
    data : dict(int, numpy.ndarray(shape=(NB, NW), dtype=complex))
        the projections. The key is the index of the k-point.
        Each k-point has its own array, and only the selected k-points are present.
    """

    extension = "amn"
    npz_tags_optional = ["positions", "orbitals", "radial_nodes_list", "basis_list", "spread_list", "spinor", "wannier_names", "atom_centers_red", "wannier_to_atom_map"]

    def __init__(self,
                 data,
                 NK=None,
                 positions=None,
                 orbitals=None,
                 radial_nodes_list=None,
                 basis_list=None,
                 spread_list=None,
                 wannier_names=None,
                 atom_centers_red=None,
                 wannier_to_atom_map=None,
                 spinor=None):
        super().__init__(data=data, NK=NK)
        self.NB, self.NW = check_shape(self.data)
        self.positions = positions
        self.orbitals = orbitals
        self.radial_nodes_list = radial_nodes_list
        self.basis_list = basis_list
        self.spread_list = spread_list
        self.spinor = spinor
        self.wannier_names = wannier_names
        self.atom_centers_red = atom_centers_red
        self.wannier_to_atom_map = wannier_to_atom_map

    @property
    def num_wann(self):
        return self.NW


    @classmethod
    def from_w90_file(cls, seedname, npar=None):
        """
        Read the `.amn` file of wannier90.

        After two header lines, the file holds NK * NW * NB lines

            ib  iw  ik  Re(A)  Im(A)

        where the band index `ib` runs fastest, then the index of the Wannier
        function `iw`, and the k-point `ik` runs slowest. So, the lines of one
        k-point go together, and the file is read one k-point at a time.
        The text of different k-points is converted to numbers in parallel.

        Parameters
        ----------
        seedname : str
            the prefix of the file (including relative/absolute path, but not including the extension `.amn`)
        npar : int
            the number of parallel processes that convert the text to numbers.
            If 0, the conversion is done in the main process.
            If None, the number of CPUs is used

        Returns
        -------
        AMN
        """
        if npar is None:
            npar = multiprocessing.cpu_count()

        with open(seedname + ".amn", "r") as f_amn_in:
            comment = f_amn_in.readline().strip()
            logger.debug("reading %s.amn: %s", seedname, comment)
            NB, NK, NW = (int(x) for x in f_amn_in.readline().split())

            # a generator: the lines of a k-point are taken from the file only when they are needed
            lines = (list(islice(f_amn_in, NW * NB)) for ik in range(NK))
            convert_kpoint = functools.partial(np.loadtxt, usecols=(3, 4))

            if npar > 0:
                pool = multiprocessing.Pool(npar)
                converted = pool.imap(convert_kpoint, lines)
            else:
                converted = map(convert_kpoint, lines)

            data = {}
            for ik, real_imag in enumerate(converted):
                projections = real_imag.view(complex)
                data[ik] = np.ascontiguousarray(projections.reshape(NW, NB).T)

            if npar > 0:
                pool.close()
                pool.join()

        return AMN(data=data, NK=NK)

    def to_w90_file(self, seedname):
        f_amn_out = self.open_file(seedname, "w")
        f_amn_out.write(f"created by WannierBerri on {datetime.now()} \n")
        logger.debug("writing %s.amn: ", seedname)
        f_amn_out.write(f"  {self.NB:3d} {self.NK:3d} {self.NW:3d}  \n")
        for ik in range(self.NK):
            for iw in range(self.NW):
                for ib in range(self.NB):
                    f_amn_out.write(f"{ib + 1:4d} {iw + 1:4d} {ik + 1:4d} {self.data[ik][ib, iw].real:17.12f} {self.data[ik][ib, iw].imag:17.12f}\n")


    def spin_order_block_to_interlace(self):
        """
        If you are using an old VASP version, you should change the spin_ordering from block to interlace
        """
        data = np.zeros((self.NK, self.NB, self.NW), dtype=complex)
        data[:, :, 0::2] = self.data[:, :, :self.NW // 2]
        data[:, :, 1::2] = self.data[:, :, self.NW // 2:]
        self.data = data


    def spin_order_interlace_to_block(self):
        """ the reverse of spin_order_block_to_interlace"""
        data = np.zeros((self.NK, self.NB, self.NW), dtype=complex)
        data[:, :, :self.NW // 2] = self.data[:, :, 0::2]
        data[:, :, self.NW // 2:] = self.data[:, :, 1::2]
        self.data = data


    @classmethod
    def amn_pseudo_from_bandstructure(cls, kp, positions,
                                      orbitals, basis_list, radial_nodes_list, spread_list,
                                      normalize=True,
                                      bessel=None):
        from ..symmetry.orbitals import Bessel_j_radial_int, Projector

        if bessel is None:
            bessel = Bessel_j_radial_int()
        igk = kp.ig[:, :3] + kp.k[None, :]
        expgk = np.exp(-2j * np.pi * (positions @ igk.T))

        wf = kp.WF
        wf = wf.conj()
        if normalize:
            norms = np.linalg.norm(wf, axis=(1, 2))
            wf = wf / norms[:, None, None]
        if kp.spinor:
            wf_up = wf[:, :, 0]
            wf_down = wf[:, :, 1]

        gk = igk @ kp.RecLattice
        prj = []
        projector_dict = {}
        for orb, basis, radial_nodes, spread_factor in zip(orbitals, basis_list, radial_nodes_list, spread_list):
            if spread_factor not in projector_dict:
                projector_dict[spread_factor] = Projector(gk, bessel, spread_factor=spread_factor)
            projector = projector_dict[spread_factor]
            prj.append(projector(orb, basis, radial_nodes))
        proj_gk = np.array(prj) * expgk
        if kp.spinor:
            proj_up = wf_up @ proj_gk.T
            proj_down = wf_down @ proj_gk.T
            datak = []
            for u, d in zip(proj_up.T, proj_down.T):
                datak.append(u)
                datak.append(d)
            return np.array(datak).T
        else:
            return wf[:, :, 0] @ proj_gk.T



    @classmethod
    def from_bandstructure(cls, bandstructure, projections: ProjectionsSet,
                           normalize=True, verbose=False,
                           selected_kpoints=None,
                           kptirr=None,
                           NK=None):
        """
        Create an AMN object from a BandStructure object
        So far only delta-localised s-orbitals are implemented

        Parameters
        ----------
        bandstructure : BandStructure
            the band structure object
        projections : ProjectionsSet
            the projections set as an object
        normalize : bool
            if True, the palne wave of the wavefunctions are normalised. If None, then the wavefunctions are normalised only if paw projections are not used.
        """
        from ..symmetry.orbitals import Bessel_j_radial_int

        NK, selected_kpoints, kptirr = auto_kptirr(
            bandstructure, selected_kpoints=selected_kpoints, kptirr=kptirr, NK=NK)
        assert projections.spinor == bandstructure.spinor, "The spinor of the projections and the bandstructure must be the same : %s and %s" % (projections.spinor, bandstructure.spinor)

        data = defaultdict(lambda: np.zeros((bandstructure.num_bands, projections.num_wann), dtype=complex))


        use_pseudo_index = []
        positions = []
        orbitals = []
        radial_nodes_list = []
        basis_list = []
        spread_list = []
        logger.info("Creating amn. Using projections_set \n %s", projections)

        start = 0
        for proj in projections.projections:
            if proj.use_paw:
                data_loc = cls.from_bandstructure_paw(bandstructure, proj, selected_kpoints=selected_kpoints, kptirr=kptirr, NK=NK)
                print(f"proj {proj} data_loc keys = {list(data_loc.keys())}")
                print(f"setting projection {start} to {start + proj.num_wann} for from paw")
                for ik, dat in data_loc.items():
                    print(f"ik = {ik} data_loc shape = {dat.shape}, max = {np.max(np.abs(dat))}, min = {np.min(np.abs(dat))}")
                    data[ik][:, start:start + proj.num_wann] += dat
            else:
                use_pseudo_index += list(range(start, start + proj.num_wann))
                pos, orb = proj.get_positions_and_orbitals()
                positions += pos
                orbitals += orb
                radial_nodes_list += [proj.radial_nodes] * proj.num_wann_scalar
                spread_list += [proj.spread_factor] * proj.num_wann_scalar
                basis_list += [bas  for bas in proj.basis_list for _ in range(proj.num_wann_per_site_scalar)]
                if verbose:
                    logger.info(f"proj {proj} pos {pos} orb {orb} basis_list {basis_list}")
            start += proj.num_wann
        positions = np.array(positions)
        orbitals = np.array(orbitals)
        radial_nodes_list = np.array(radial_nodes_list)
        basis_list = np.array(basis_list)

        if verbose:
            logger.info(f"Creating amn. Positions = {positions} \n orbitals = {orbitals} \n basis_list = \n{basis_list}")
        unit_cell_volume = np.linalg.det(bandstructure.spacegroup.lattice)
        bessel = Bessel_j_radial_int()

        if len(use_pseudo_index) > 0:
            for ikirr in kptirr:
                data[ikirr][:, use_pseudo_index] += cls.amn_pseudo_from_bandstructure(bandstructure.kpoints[ikirr],
                                                                positions, orbitals, basis_list, radial_nodes_list, spread_list,
                                                                bessel=bessel, normalize=normalize) / np.sqrt(unit_cell_volume)



        return AMN(data=data, NK=NK, positions=positions, orbitals=orbitals, radial_nodes_list=radial_nodes_list, basis_list=basis_list,
                   spread_list=spread_list, spinor=bandstructure.spinor,
                   wannier_names=projections.get_wannier_names(),
                   atom_centers_red=projections.atom_centers_red,
                   wannier_to_atom_map=projections.wannier_to_atom_map
        )

    @classmethod
    def from_bandstructure_paw(cls, bandstructure, projection,
                           selected_kpoints=None,
                           kptirr=None,
                           NK=None):
        """
        Create an AMN object from a bandstructure with PAW projections.
        """
        from ..symmetry.orbitals import ProjectorPaw, orbitals_sets_dic
        NK, selected_kpoints, kptirr = auto_kptirr(
            bandstructure, selected_kpoints=selected_kpoints, kptirr=kptirr, NK=NK)

        if bandstructure.spinor:
            raise NotImplementedError("PAW projections are not implemented yet for spinor wavefunctions. They ware only for GPAW in collinear spin mode so far")
        atoms_list_all = UniqueListMod1(bandstructure.spacegroup.positions, tol=1e-4)

        atoms_list_selected = []


        for proj_pos in projection.positions:
            atoms_list_selected.append(atoms_list_all.index(proj_pos))

        data = {}
        for ikirr in kptirr:
            projector = ProjectorPaw(kpoint_paw=bandstructure.kpoints_paw[selected_kpoints[ikirr]],
                                     atoms_list=atoms_list_selected,
                                     basis_list=projection.basis_list,
                                     overlap_paw=bandstructure.overlap_paw)
            print(f"orbitals = {projection.orbitals},")
            data[ikirr] = np.array([projector(orb) for orbital in projection.orbitals for orb in orbitals_sets_dic[orbital]]).T
        return data


    def equals(self, other, tolerance=1e-8):
        iseq, message = super().equals(other, tolerance)
        if not iseq:
            return iseq, message
        if self.NW != other.NW:
            return False, f"the number of Wannier functions is not equal: {self.NW} and {other.NW} correspondingly"
        return True, ""

    def get_high_projectability(self, threshold=0.5, select_WF=None):
        """
        Get the maximum projection value over all k-points and bands
        """
        if select_WF is None:
            select_WF = range(self.NW)
        result = {}
        for ik, data in self.data.items():
            proj = (np.abs(data[:, select_WF])**2).sum(axis=1)
            logger.info(f"ik={ik} proj = {proj}")
            result[ik] = (proj >= threshold)
        return result
