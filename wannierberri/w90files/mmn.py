from collections import defaultdict
import functools
from itertools import islice
import multiprocessing
import numpy as np

from .w90file import W90_file, auto_kptirr, check_shape
from .io import sparselist_to_dict
from ..utility import cached_einsum
import logging
logger = logging.getLogger(__name__)


class MMN(W90_file):
    """
    class to store overlaps between Bloch functions at neighbouring k-points
    the MMN file of wannier90

    MMN.data[ik][ib, m, n] = <u_{m,k}|u_{n,k+b}>

    Parameters
    ----------
    data : dict(int, np.ndarray(shape=(NNB, NB, NB), dtype=complex))
        the overlap matrix elements, one array for each k-point (see Attributes)
    bk_reorder : dict(int, list of int)
        the order in which the neighbours were stored in the file (see Attributes)
    NK : int
        the total number of k-points (including those which are not stored)

    Attributes
    ----------
    data : dict(int, np.ndarray(shape=(NNB, NB, NB), dtype=complex))
        the overlap matrix elements between the Wavefunctions at neighbouring k-points.
        The key is the index of the k-point. Each k-point has its own array,
        and only the selected k-points are present.
        The neighbours `ib` are ordered as in the `BKVectors` object.
    bk_reorder : dict(int, list of int)
        for each k-point, `bk_reorder[ik][ib]` is the position in the file
        of the neighbour that is stored here as number `ib`.
        (the same order should be applied to the other files, e.g. `.uHu`)
    NK, NNB, NB : int
        the number of k-points, of neighbours of each k-point, and of bands
    """

    npz_tags = ["NK"]
    npz_keys_dict_int = ["data", "bk_reorder"]
    extension = "mmn"

    def __init__(self, data, bk_reorder=None, NK=None):
        super().__init__(data=data, NK=NK)
        shape = check_shape(self.data)
        assert len(shape) == 3, f"MMN data of one k-point should have 3 dimensions (NNB, NB, NB), got {len(shape)}"
        assert shape[1] == shape[2], f"MMN data should have NB x NB shape, got {shape[1]} x {shape[2]}"
        self.NNB = shape[0]
        self.NB = shape[1]

        if bk_reorder is None:
            bk_reorder = {ik: np.arange(self.NNB) for ik in self.data.keys()}
        self.bk_reorder = sparselist_to_dict(bk_reorder)

    @classmethod
    def from_w90_file(cls, seedname, bkvec, npar=None, selected_kpoints=None):
        """
        Read the `.mmn` file of wannier90.

        After two header lines, the file holds NK * NNB blocks, one for each
        pair of a k-point and its neighbour. The NNB blocks of one k-point go
        together. Each block is a header line

            ik  ik2  G1  G2  G3

        (k-point, its neighbour, and the reciprocal lattice vector G; the
        k-points are counted from 1), followed by NB * NB lines

            Re(M_mn)  Im(M_mn)

        where the first band index `m` runs faster than the second index `n`.
        The file is read one k-point at a time, and the text of the NNB blocks
        of a k-point is converted to numbers in parallel.

        The whole file is always converted to numbers. If `selected_kpoints`
        is given, the other k-points are dropped after reading.

        Parameters
        ----------
        seedname : str
            the prefix of the file (including relative/absolute path, but not including the extension `.mmn`)
        bkvec : `~wannierberri.w90files.BKVectors`
            the b-vectors, used to bring the neighbours of each k-point to the same order
        npar : int
            the number of parallel processes that convert the text to numbers.
            If 0, the conversion is done in the main process.
            If None, the number of CPUs is used
        selected_kpoints : list of int
            the k-points to keep. If None, all k-points are kept

        Returns
        -------
        MMN
        """
        if npar is None:
            npar = multiprocessing.cpu_count()

        with open(seedname + ".mmn", "r") as f_mmn_in:
            f_mmn_in.readline()  # the comment line
            NB, NK, NNB = (int(x) for x in f_mmn_in.readline().split())

            if npar > 0:
                pool = multiprocessing.Pool(npar)
                convert_blocks = pool.map
            else:
                convert_blocks = map

            data = {}
            neighbours = {}
            G = {}
            for ik in range(NK):
                data[ik] = np.zeros((NNB, NB, NB), dtype=complex)
                neighbours[ik] = np.zeros(NNB, dtype=int)
                G[ik] = np.zeros((NNB, 3), dtype=int)

                lines = []
                for ib in range(NNB):
                    header = np.array(f_mmn_in.readline().split(), dtype=int)
                    assert header.shape == (5,), f"wrong header of a block for k-point {ik} : {header}"
                    assert header[0] == ik + 1, f"expected a block of k-point {ik + 1}, found k-point {header[0]}"
                    neighbours[ik][ib] = header[1] - 1
                    G[ik][ib] = header[2:]
                    lines.append(list(islice(f_mmn_in, NB * NB)))

                for ib, real_imag in enumerate(convert_blocks(np.loadtxt, lines)):
                    overlaps = real_imag.view(complex)
                    data[ik][ib] = overlaps.reshape(NB, NB).T

            if npar > 0:
                pool.close()
                pool.join()

        # TODO : do text conversion only for selected kpoints
        if selected_kpoints is not None:
            data = {ik: data[ik] for ik in selected_kpoints}

        bk_reorder = {}
        for ik in data:
            bk_reorder[ik] = bkvec.reorder_bk_vectors(ik, neighbours[ik], G[ik], data[ik])

        return MMN(data=data,
                   bk_reorder=bk_reorder,
                   NK=NK)

    def to_w90_file(self, seedname, bkvec):
        """write the overlaps in Wannier90 `.mmn` format

        Parameters
        ----------
        seedname : str
            the prefix of the file (without the `.mmn` extension)
        bkvec : :class:`~wannierberri.w90files.bkvectors.BKVectors`
            the b-vectors; `data[ik][ib]` is stored in the order of `bkvec.neighbours[ik]` and `bkvec.G[ik]`
        """
        f_mmn_out = open(seedname + ".mmn", "w")
        f_mmn_out.write("MMN file\n")
        f_mmn_out.write(f"{self.NB} {self.NK} {self.NNB}\n")
        for ik in range(self.NK):
            for ib in range(self.NNB):
                f_mmn_out.write(f"{ik + 1} {bkvec.neighbours[ik][ib] + 1} {' '.join(map(str, bkvec.G[ik][ib]))}\n")
                for m in range(self.NB):
                    for n in range(self.NB):
                        f_mmn_out.write(f"{self.data[ik][ib, n, m].real} {self.data[ik][ib, n, m].imag}\n")
        f_mmn_out.close()

    def select_bands(self, selected_bands, var_select=False):
        return super().select_bands(selected_bands, dimensions=(1, 2), var_select=var_select)

    def write_epw(self, filename):
        io = open(filename, "w")

        for ik in range(self.NK):
            for ib in range(self.NNB):
                for n in range(self.NB):
                    for m in range(self.NB):
                        o = self.data[ik][ib, m, n]
                        io.write(f"( {o.real:16.12f},  {o.imag:16.12f} )\n")
        io.close()



    def equals(self, other, tolerance=1e-8, check_reorder=True):
        iseq, message = super().equals(other, tolerance)
        if not iseq:
            return iseq, message
        if self.NNB != other.NNB:
            return False, f"the number of neighbouring bands is not equal: {self.NNB} and {other.NNB} correspondingly"
        if check_reorder:
            for ik in self.bk_reorder.keys():
                if not np.all(self.bk_reorder[ik] == other.bk_reorder[ik]):
                    return False, f"the bk_reorder vectors are not equal for k-point {ik}: {self.bk_reorder[ik]} and {other.bk_reorder[ik]} correspondingly"
        return True, ""


    @classmethod
    def from_bandstructure(cls,
                           bandstructure,
                           bkvec,
                           bandstructure_left=None,
                           normalize=False,
                           verbose=False,
                           selected_kpoints=None,
                           kptirr=None,
                           NK=None,
                           symmetrizer=None,
                           symmetrizer_left=None,
                           irreducible=False,
                           irred_bk_only=True,
                           include_paw=True,
                           include_pseudo=True,
                           use_disk=False
                           ):
        """
        Create an AMN object from a BandStructure object
        So far only delta-localised s-orbitals are implemented

        Parameters
        ----------
        bandstructure : BandStructure
            the band structure object
        normalize : bool
            if True, the wavefunctions are normalised
        param_search_bk : dict
            additional parameters for `:func:find_bk_vectors`
        use_disk : bool
            use disk space, instead of RAM to store transformed wavefunctions. This is useful for large systems with dense grids.

        Returns
        -------
        MMN 
        """
        if irreducible:
            assert symmetrizer is not None, "Symmetrizer should be provided if irreducible is True"
            if symmetrizer_left is None:
                symmetrizer_left = symmetrizer
            if kptirr is None:
                kptirr = symmetrizer.kptirr
            kpt2kptirr = symmetrizer.kpt2kptirr
            kpt_from_kptirr_isym = symmetrizer.kpt_from_kptirr_isym
            kpt_grid = symmetrizer.kpoints_all
        else:
            kpt_grid = np.array([kp.k for kp in bandstructure.kpoints])

        NK, selected_kpoints, kptirr = auto_kptirr(
            bandstructure, selected_kpoints=selected_kpoints, kptirr=kptirr, NK=NK)
        logger.info(f"NK= {NK}, selected_kpoints = {selected_kpoints}, kptirr = {kptirr}")

        identity_operation = bandstructure.spacegroup.get_identity_operation()

        spinor = bandstructure.spinor
        nspinor = 2 if spinor else 1

        if verbose:
            logger.info("Creating mmn. ")

        if selected_kpoints is None:
            selected_kpoints = np.arange(NK)



        NB = bandstructure.num_bands
        NNB = bkvec.NNB


        # now get the neighbour kpoint' wavefunctions, if those points do not belong to the irreducible k-points
        if hasattr(bandstructure, "kpoints_paw") and bandstructure.kpoints_paw is not None:
            use_paw = True
            kpoints_in = bandstructure.kpoints_paw
            logger.info(f"Using PAW kpoints for MMN: {[kp.k for kp in kpoints_in]}")
        else:
            use_paw = False
            kpoints_in = bandstructure.kpoints
            logger.info(f"Using non-PAW kpoints for MMN: {[kp.k for kp in kpoints_in]}")
        kpoints_sel = [kpoints_in[ik] for ik in selected_kpoints]
        kpoints_dict_all = {ik: kpoints_sel[ik] for ik in kptirr}  # a dictionary to store kpoints that are not in the original bandstructure

        if symmetrizer is not None and irred_bk_only:
            bkirr, bk2bkirr, bk_from_bk_irr_isym, bk_map = symmetrizer.get_bk_mapping(bkvec.bk_grid, bkvec.neighbours)
        else:
            bkirr = [np.arange(NNB) for _ in kptirr]
            bk2bkirr = np.array([np.arange(NNB) for _ in kptirr])
            bk_from_bk_irr_isym = np.zeros((len(kptirr), NNB), dtype=int)
            bk_map = None

        kpoints_dict_keys = set(kptirr)
        num_times_needed = {ik: 0 for ik in kptirr}
        for ikirr, kirr in enumerate(kptirr):
            for ib, ik2 in enumerate(bkvec.neighbours[kirr]):
                if ib in bkirr[ikirr]:
                    ik2 = int(ik2)
                    if ik2 not in kpoints_dict_all:
                        kpoints_dict_keys.add(ik2)
                        num_times_needed[ik2] = num_times_needed.get(ik2, 0) + 1
        n_needed_kpoints = len(kpoints_dict_keys)
        logger.debug("Total number of k-points used for mmn calculation: %s out of total %s %s k-points in the grid (%s irreducible k-points)", n_needed_kpoints, NK, len(kpt_grid), len(kptirr))
        for i in range(max(num_times_needed.values(), default=0)):
            logger.debug("Number of k-points needed %s times: %s", i, [ik for ik, n in num_times_needed.items() if ((n == i) and (ik not in kptirr))])
        logger.debug("excluding irreducible k-points")

        if use_disk:
            store_kwargs = {"store": True}
        else:
            store_kwargs = {}


        for ikirr, kirr in enumerate(kptirr):
            for ib, ik2 in enumerate(bkvec.neighbours[kirr]):
                if ib in bkirr[ikirr]:
                    ik2 = int(ik2)
                    if ik2 not in kpoints_dict_all:
                        # if use_paw:
                        #     raise RuntimeError("PAW k-points should be provided for all k-points in the Monkhorst-Pack grid")``
                        isym = kpt_from_kptirr_isym[ik2]
                        # logger.info(f"isym = {isym}, ik2={ik2}, {kpt_from_kptirr_isym=}")
                        ik_origin = kpt2kptirr[ik2]
                        kp_origin = kpoints_sel[ik_origin]
                        symop = bandstructure.spacegroup.symmetries[isym]
                        kp2 = kp_origin.get_transformed_copy(symmetry_operation=symop,
                                                        k_new=kpt_grid[ik2], **store_kwargs)
                        kpoints_dict_all[ik2] = kp2
                        logger.debug("adding k-point %s  (in kpoints_dict_all = %s); the length is now %s", ik2, ik2 in kpoints_dict_all, len(kpoints_dict_all))



        data = defaultdict(lambda: np.zeros((NNB, NB, NB), dtype=complex))
        if use_paw:
            wavefunc_all = Grid_PAW_all(kpoints_dict_all=kpoints_dict_all,
                                        product=functools.partial(bandstructure.overlap_paw.product, include_paw=include_paw, include_pseudo=include_pseudo),
                                        identity_operation=identity_operation)
        else:
            wavefunc_all = Grid_ig_all(kpoints_dict_all, bkvec.G, NB, nspinor, normalize=normalize)

        if bandstructure_left is not None:
            if use_paw:
                kpoints_in_left = bandstructure_left.kpoints_paw
            else:
                kpoints_in_left = bandstructure_left.kpoints
            kpoints_sel_left = [kpoints_in_left[ik] for ik in selected_kpoints]
            kpoints_dict_all_left = {ik: kpoints_sel_left[ik] for ik in kptirr}
            if use_paw:
                wavefunc_all_left = Grid_PAW_all(kpoints_dict_all=kpoints_dict_all_left,
                                                product=functools.partial(bandstructure.overlap_paw.product, include_paw=include_paw, include_pseudo=include_pseudo),
                                                identity_operation=identity_operation)
            else:
                wavefunc_all_left = Grid_ig_all(kpoints_dict_all_left, bkvec.G, NB, nspinor, normalize=normalize)
        else:
            wavefunc_all_left = wavefunc_all

        # but are needed for the finite-difference scheme (obtained by symmetry)
        for ikirr, kirr in enumerate(kptirr):
            bra = wavefunc_all_left.get_WF(kirr, G=0)
            ib_is_set = np.zeros(NNB, dtype=bool)
            for ib in bkirr[ikirr]:  # only calculate for irreducible bk points
                assert not ib_is_set[ib], f"bk index {ib} for k-point {kirr} is already set."
                ik2 = int(bkvec.neighbours[kirr][ib])
                ket = wavefunc_all.get_WF(ik2, G=bkvec.G[kirr][ib])
                data[kirr][ib, :, :] = wavefunc_all.product(bra, ket, bk=bkvec.bk_red[ib])
                ib_is_set[ib] = True

            for ib, ik2 in enumerate(bkvec.neighbours[kirr]):
                if ib not in bkirr[ikirr]:
                    assert not ib_is_set[ib], f"bk index {ib} for k-point {kirr} is already set."
                    ib_origin = bk2bkirr[ikirr][ib]
                    ikb_origin = int(bkvec.neighbours[kirr][ib_origin])
                    isym = bk_from_bk_irr_isym[ikirr][ib]
                    assert symmetrizer.kptirr2kpt[ikirr, isym] == kirr
                    data[kirr][ib, :, :] = symmetrizer.transform_Mmn_kb(M=data[kirr][ib_origin],
                                                                        isym=isym, ikirr=ikirr, ib=ib_origin,
                                                                        ikb=ikb_origin,
                                                                        bk_grid_map=bk_map, bk_cart=bkvec.bk_cart,
                                                                        symmetrizer_left=symmetrizer_left)
                    ib_is_set[ib] = True
        return MMN(
            data=data,
            NK=NK,
            bk_reorder=None
        )


class Grid_PAW_all:

    def __init__(self, kpoints_dict_all, identity_operation, product):
        self.kpoints_dict_all = kpoints_dict_all
        self.identity_operation = identity_operation
        self.product = product

    def get_WF(self, ik, G=0):
        kp = self.kpoints_dict_all[ik]
        if np.all(G == 0):
            return kp
        else:
            logger.debug("Transforming k-point with G = ", G)
            return kp.get_transformed_copy(symmetry_operation=self.identity_operation, k_new=kp.k + G)



class Grid_ig_all:

    def __init__(self, kpoints_dict_all, G, NB, nspinor, normalize=False):
        self.kpoints_dict_all = kpoints_dict_all
        ig_list = [kp.ig for kp in kpoints_dict_all.values()]

        igmin_k = np.array([ig[:, :3].min(axis=0) for ig in ig_list])
        igmax_k = np.array([ig[:, :3].max(axis=0) for ig in ig_list])

        del ig_list
        self.NB = NB
        self.nspinor = nspinor

        Gloc = np.array([g for g in G.values()])

        self.igmin_glob = igmin_k.min(axis=0) - Gloc.max(axis=(0, 1))
        self.igmax_glob = igmax_k.max(axis=0) - Gloc.min(axis=(0, 1))

        self.ig_grid = self.igmax_glob - self.igmin_glob + 1
        # logger.info(f"ig_grid = {ig_grid}, igmin_glob = {igmin_glob}, igmax_glob = {igmax_glob}")
        self.normalize = normalize
        if normalize:
            self.norm = {ik2: np.linalg.norm(kp.WF.reshape(NB, -1), axis=1)
                         for ik2, kp in kpoints_dict_all.items()}

    def get_WF(self, ik, G=0):
        kp1 = self.kpoints_dict_all[ik]
        bra = np.zeros((self.NB, self.nspinor) + tuple(self.ig_grid), dtype=complex)
        for ig, g in enumerate(kp1.ig):
            _g = g[:3] - self.igmin_glob - G
            assert np.all(_g >= 0) and np.all(_g < self.ig_grid), \
                f"g {_g} out of bounds for ig_grid {self.ig_grid} at ik1={ik}, ig={ig}"
            for ispinor in range(self.nspinor):
                bra[:, ispinor, _g[0], _g[1], _g[2]] = kp1.WF[:, ig, ispinor]
        if self.normalize:
            bra[:] = bra / self.norm[ik][:, None, None, None, None]
        return bra

    def product(self, bra, ket, bk=None):
        """
        Calculate the product <bra|ket> 
        bk is not used for the grid representation, but is kept for compatibility with the PAW representation
        """
        return cached_einsum('asijk,bsijk->ab', bra.conj(), ket)
