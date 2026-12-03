from .io import SavableNPZ
from ..utility import alpha_A, beta_A
from .utility import readstr
import numpy as np
from functools import cached_property
from time import time
import logging
logger = logging.getLogger(__name__)
logger = logging.getLogger(__name__)


class CheckPoint(SavableNPZ):
    """
    A class to store the data about wannierisation, written by Wannier90

    Parameters
    ----------
    seedname : str
        the prefix of the file (including relative/absolute path, but not including the extension `.chk`)
    kmesh_tol : float
        tolerance to distinguish different/same k-points
    bk_complete_tol : float
        tolerance for the completeness relation for finite-difference scheme
    """

    npz_tags = ["mp_grid", "real_lattice", "num_wann", "num_bands", "num_kpts", "kpt_red"]
    npz_tags_optional = ["wannier_centers_cart", "wannier_spreads", "selected_bands", "wannier_names", "atom_centers_red", "wannier_to_atom_map", "lwindow"]
    # npz_keys_dict_int = ["v_matrix"]
    npz_keys_dict_int_optional = ["v_matrix"]
    extension = "chk"



    def __init__(self,
                real_lattice=None,
                num_wann=None,
                num_bands=None,
                num_kpts=None,
                wannier_centers_cart=None,
                wannier_spreads=None,
                v_matrix=None,
                kpt_red=None,
                selected_bands=None,
                mp_grid=None,
                kmesh_tol=1e-7,
                wannier_names=None,
                atom_centers_red=None,
                wannier_to_atom_map=None,
                bk_complete_tol=1e-5,
                frozen_bands=None,
                lwindow=None
    ):
        self.lwindow = lwindow
        if real_lattice is not None:
            real_lattice = np.array(real_lattice, dtype=float)
            assert real_lattice.shape == (3, 3), f"real_lattice should be of shape (3, 3), but got {real_lattice.shape}"
            self.recip_lattice = 2 * np.pi * np.linalg.inv(real_lattice).T
            self.real_lattice = real_lattice
        else:
            self.recip_lattice = None
            self.real_lattice = None

        if wannier_centers_cart is not None:
            wannier_centers_cart = np.array(wannier_centers_cart, dtype=float)
            if num_wann is None:
                num_wann = wannier_centers_cart.shape[0]
            else:
                assert wannier_centers_cart.shape == (num_wann, 3), f"wannier_centers should be of shape ({num_wann}, 3), but got {wannier_centers_cart.shape}"
        self.wannier_centers_cart = wannier_centers_cart

        if wannier_spreads is not None:
            if num_wann is None:
                num_wann = wannier_spreads.shape[0]
            else:
                assert len(wannier_spreads) == num_wann, f"wannier_spreads should be of shape ({num_wann},), but got {len(wannier_spreads)}"
        self.wannier_spreads = wannier_spreads

        if kpt_red is not None:
            kpt_red = np.array(kpt_red, dtype=float)
            if num_kpts is None:
                num_kpts = kpt_red.shape[0]
            assert kpt_red.shape == (num_kpts, 3), f"kpt_red should be of shape ({num_kpts}, 3), but got {kpt_red.shape}"
        self.kpt_red = kpt_red

        if mp_grid is not None:
            mp_grid = np.array(mp_grid, dtype=int)
            assert mp_grid.shape == (3,), f"mp_grid should be of shape (3,), but got {mp_grid.shape}"
        self.mp_grid = mp_grid


        self.kmesh_tol = kmesh_tol
        self.bk_complete_tol = bk_complete_tol


        if selected_bands is not None:
            self.selected_bands = selected_bands

        self.wannier_names = wannier_names
        self.atom_centers_red = atom_centers_red
        self.wannier_to_atom_map = wannier_to_atom_map

        if v_matrix is not None:
            if isinstance(v_matrix, list) or isinstance(v_matrix, np.ndarray):
                v_matrix = {ik: np.array(v, dtype=complex) for ik, v in enumerate(v_matrix) if v is not None}
            assert isinstance(v_matrix, dict), f"v_matrix should be a dictionary with keys as integers and values as np.arrays, but got {type(v_matrix)}"
            self.v_matrix = v_matrix
            nkey_provided = len(v_matrix)
            if nkey_provided == 0:
                logger.warning("v_matrix is empty, no matrix elements provided")
            else:
                V0 = list(v_matrix.values())[0]
            if num_bands is None:
                num_bands = V0.shape[0]
            else:
                assert V0.shape[0] == num_bands, f"v_matrix[ik] should be of shape ( **{num_bands}**, num_wann), but got {V0.shape}"
            if num_wann is None:
                num_wann = V0.shape[1]
            else:
                assert V0.shape[1] == num_wann, f"v_matrix[ik] should be of shape (num_bands, {num_wann}), but got {V0.shape}"

        self.num_wann = num_wann
        self.num_bands = num_bands
        self.num_kpts = num_kpts

        if frozen_bands is not None:
            self.frozen_bands = frozen_bands
        else:
            self.frozen_bands = {ik: np.zeros((self.num_bands,), dtype=bool) for ik in range(self.num_kpts)}


    def get_selected_bands(self):
        if hasattr(self, "selected_bands") and self.selected_bands is not None:
            return self.selected_bands
        else:
            return np.arange(self.num_bands)


    @property
    def NK(self):
        return self.num_kpts

    @classmethod
    def from_w90_file(cls, seedname, kmesh_tol=1e-7, bk_complete_tol=1e-5):

        kmesh_tol = kmesh_tol  # will be used in set_bk
        bk_complete_tol = bk_complete_tol  # will be used in set_bk
        t0 = time()
        seedname = seedname.strip()
        from .fortio import FortranFileR
        FIN = FortranFileR(seedname + '.chk')
        readint = lambda: FIN.read_record('i4')
        readfloat = lambda: FIN.read_record('f8')

        def readcomplex():
            a = readfloat()
            return a[::2] + 1j * a[1::2]

        logger.info('Reading restart information from file ' + seedname + '.chk :')
        readstr(FIN)  # comment line
        num_bands = readint()[0]
        num_exclude_bands = readint()[0]
        exclude_bands = readint()
        assert len(exclude_bands) == num_exclude_bands, f"read exclude_bands are {exclude_bands}, length={len(exclude_bands)} while num_exclude_bands={num_exclude_bands}"
        real_lattice = readfloat().reshape((3, 3), order='F')
        recip_lattice = readfloat().reshape((3, 3), order='F')
        assert np.linalg.norm(real_lattice.dot(recip_lattice.T) / (2 * np.pi) - np.eye(3)) < 1e-14, f"the read real and reciprocal lattices are not consistent {real_lattice.dot(recip_lattice.T) / (2 * np.pi)}!=identiy"
        num_kpts = readint()[0]
        mp_grid = readint()
        assert len(mp_grid) == 3
        assert num_kpts == np.prod(mp_grid), f"the number of k-points is not consistent with the mesh {num_kpts}!={np.prod(mp_grid)}"
        kpt_red = readfloat().reshape((num_kpts, 3))
        _ = readint()[0]  # nntot
        num_wann = readint()[0]
        readstr(FIN)  # checkpoint string
        have_disentangled = bool(readint()[0])
        # logger.info(f"have_disentangled={have_disentangled}")
        if have_disentangled:
            _ = readfloat()[0]  # omega_invariant
            lwindow = np.array(readint().reshape((num_kpts, num_bands)), dtype=bool)
            ndimwin = readint()
            # logger.info(f"ndimwin={ndimwin}")
            u_matrix_opt = readcomplex().reshape((num_kpts, num_wann, num_bands)).swapaxes(1, 2)
            win_min = np.array([np.where(lwin)[0].min() for lwin in lwindow])
            win_max = np.array([np.where(lwin)[0].max() for lwin in lwindow])
            for ik in range(num_kpts):
                assert win_max[ik] - win_min[ik] + 1 == ndimwin[ik], f"win_max={win_max}, win_min={win_min}, ndimwin={ndimwin} - inconsistent"
                assert np.sum(lwindow[ik]) == ndimwin[ik], f"lwindow={lwindow}, ndimwin={ndimwin} - inconsistent"
                assert np.all(lwindow[ik, win_min[ik]:win_max[ik] + 1])
                if win_min[ik] > 0:
                    assert np.all(np.logical_not(lwindow[ik, :win_min[ik]]))
                if win_max[ik] < num_bands - 1:
                    assert np.all(np.logical_not(lwindow[ik, win_max[ik] + 1:]))
        else:
            lwindow = np.ones((num_kpts, num_bands), dtype=bool)
        u_matrix = readcomplex().reshape((num_kpts, num_wann, num_wann)).swapaxes(1, 2)
        FIN.skip_record()  # skip m_matrix
        if have_disentangled:
            v_matrix = np.zeros((num_kpts, num_bands, num_wann), dtype=complex)
            for ik in range(num_kpts):
                u = u_matrix[ik]
                u_opt = u_matrix_opt[ik]
                nd = ndimwin[ik]
                assert np.linalg.norm(u_opt[nd:]) < 1e-12, f"u_opt[nd:]={u_opt[nd:]} - not zero"
                v_matrix[ik, lwindow[ik], :] = u_opt[:nd, :].dot(u)
        else:
            v_matrix = u_matrix
        wannier_centers_cart = readfloat().reshape((num_wann, 3))
        wannier_spreads = readfloat().reshape((num_wann))
        logger.info(f"Time to read .chk : {time() - t0}")
        return cls(real_lattice=real_lattice,
                   v_matrix=v_matrix,
                   wannier_centers_cart=wannier_centers_cart, wannier_spreads=wannier_spreads,
                   kmesh_tol=kmesh_tol, bk_complete_tol=bk_complete_tol,
                   kpt_red=kpt_red, mp_grid=mp_grid,
                   lwindow=lwindow
        )


    # def to_w90_file(self, seedname):
    #     seedname = seedname.strip()
    #     from .fortio import FortranFileW
    #     FOUT = FortranFileW(seedname + '.chk')
    #     print('Writing restart information to file ' + seedname + '.chk :')
    #     def writeint(arr):
    #         FOUT.write_record('i4', np.array(arr, dtype=int))
    #     def writefloat(arr):
    #         FOUT.write_record('f8', np.array(arr, dtype=float))
    #     def writestr(s):
    #         FOUT.write_record('a', s)
    #     def writecomplex(arr):
    #         arr = np.array(arr, dtype=complex)
    #         arr = np.column_stack((arr.real, arr.imag)).flatten()
    #         FOUT.write_record('f8', arr)
    #     writestr("Written by wannierberri on " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    #     writeint([self.num_bands])
    #     writeint([0])  # num_exclude_bands
    #     writeint([])  # exclude_bands
    #     writefloat(self.real_lattice.flatten(order='F'))
    #     writefloat(self.recip_lattice.flatten(order='F'))
    #     writeint([self.num_kpts])
    #     writeint(self.mp_grid)
    #     writefloat(self.kpt_red.flatten())
    #     writeint([0])  # nntot
    #     writeint([self.num_wann])
    #     writestr("Written by wannierberri on " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    #     writeint([0])  # have_disentangled
    #     # print(f"have_disentangled={have_disentangled}")
    #     have_disentangled = True
    #     if have_disentangled:
    #         writefloat([555.555])  # omega_invariant
    #         writeint(self.lwindow.flatten())
    #         writeint([self.num_bands]*self.num_kpts)  # ndimwin
    #         writecomplex(self.u_matrix_opt.swapaxes(1, 2).flatten())
    #     writecomplex( [np.eye(self.num_wann, dtype=complex)] * self.num_kpts)
    #     writecomplex([]) # skip m_matrix

    #     # write
    #     wannier_centers_cart = readfloat().reshape((num_wann, 3))
    #     wannier_spreads = readfloat().reshape((num_wann))
    #     print(f"Time to read .chk : {time() - t0}")
    #     return cls(real_lattice=real_lattice,
    #                v_matrix=v_matrix,
    #                wannier_centers_cart=wannier_centers_cart, wannier_spreads=wannier_spreads,
    #                kmesh_tol=kmesh_tol, bk_complete_tol=bk_complete_tol,
    #                kpt_red=kpt_red, mp_grid=mp_grid,
    #     )


    @property
    def wannierised(self):
        if not hasattr(self, "v_matrix"):
            return False
        elif self.v_matrix is None:
            return False
        else:
            return True

    def spin_order_block_to_interlace(self):
        """
        If the chk was obtain from a block ordering (like in old VASP versions), the ordering should be changed to interlace
        """
        v_matrix = np.zeros((self.num_kpts, self.num_bands, self.num_wann), dtype=complex)
        v_matrix[:, :, 0::2] = self.v_matrix[:, :, :self.num_wann // 2]
        v_matrix[:, :, 1::2] = self.v_matrix[:, :, self.num_wann // 2:]
        self.v_matrix = v_matrix

    def spin_order_interlace_to_block(self):
        """
        If the chk was obtain from an interlace ordering, one may want to change the ordering to block
        """
        v_matrix = np.zeros((self.num_kpts, self.num_bands, self.num_wann), dtype=complex)
        v_matrix[:, :, :self.num_wann // 2] = self.v_matrix[:, :, 0::2]
        v_matrix[:, :, self.num_wann // 2:] = self.v_matrix[:, :, 1::2]
        self.v_matrix = v_matrix

    @cached_property
    def kpt_grid(self):
        """
        Returns the k-points in the lattice basis
        """
        return np.array(np.round(self.kpt_red * self.mp_grid[None, :]), dtype=int)


    def wannier_gauge(self, mat, ik1, ik2):
        """
        Returns the matrix elements in the Wannier gauge

        Parameters
        ----------
        mat : np.ndarray
            the matrix elements in the Hamiltonian gauge
        ik1, ik2 : int
            the indices of the k-points

        Returns
        -------
        np.ndarray
            the matrix elements in the Wannier gauge
        """
        # data should be of form NBxNBx ...   - any form later
        if len(mat.shape) == 1:
            mat = np.diag(mat)
        assert mat.shape[:2] == (self.num_bands,) * 2, f"mat.shape={mat.shape}, num_bands={self.num_bands}"
        v1 = self.v_matrix[ik1].conj().T
        v2 = self.v_matrix[ik2]
        return np.tensordot(np.tensordot(v1, mat, axes=(1, 0)), v2, axes=(1, 0)).transpose(
            (0, -1) + tuple(range(1, mat.ndim - 1)))

    def get_HH_q(self, eig,
                 kptirr,
                 weights_k,
                 ):
        """
        Returns the Hamiltonian matrix in the Wannier gauge

        Parameters
        ----------
        eig : `~wannierberri.w90files.EIG`
            the eigenvalues of the Hamiltonian

        Returns
        -------
        np.ndarray
            the Hamiltonian matrix in the Wannier gauge
        """
        assert (eig.NK, eig.NB) == (self.num_kpts, self.num_bands), f"eig file has NK={eig.NK}, NB={eig.NB}, while the checkpoint has NK={self.num_kpts}, NB={self.num_bands}"
        HH_q = np.zeros((self.num_kpts, self.num_wann, self.num_wann), dtype=complex)
        for ik, w in zip(kptirr, weights_k):
            HH_q[ik] = self.wannier_gauge(eig.data[ik], ik, ik) * w  # Hamiltonian gauge
        # HH_q = np.array([self.wannier_gauge(eig.data[ik], ik, ik) for ik in range(self.num_kpts)])
        return 0.5 * (HH_q + HH_q.transpose(0, 2, 1).conj())

    def get_SS_q(self, spn,
                 kptirr,
                 weights_k,
                 ):
        """
        Returns the spin matrix in the Wannier gauge

        Parameters
        ----------
        spn : `~wannierberri.w90files.SPN`
            the spin matrix  

        Returns
        -------
        np.ndarray
            the spin matrix in the Wannier gauge
        """

        assert (spn.NK, spn.NB) == (self.num_kpts, self.num_bands), f"spn file has NK={spn.NK}, NB={spn.NB}, while the checkpoint has NK={self.num_kpts}, NB={self.num_bands}"
        SS_q = np.zeros((self.num_kpts, self.num_wann, self.num_wann, 3), dtype=complex)
        for ik, w in zip(kptirr, weights_k):
            SS_q[ik] = self.wannier_gauge(spn.data[ik], ik, ik) * w
        return 0.5 * (SS_q + SS_q.transpose(0, 2, 1, 3).conj())

    #########
    # Oscar #
    ###########################################################################

    # Depart from the original matrix elements in the ab initio mesh
    # (Hamiltonian gauge) to obtain the corresponding matrix elements in the
    # Wannier gauge. The last constitute the basis to construct the real-space
    # matrix elements for Wannier interpolation, independently of the
    # finite-difference scheme used.

    def get_AABB_q_ib(self, bkvec, mmn, kptirr, weights_k, ib,
                    transl_inv=False, eig=None, phase=None):
        """
        Returns the matrix elements AA or BB(if eig is not Flase) in the Wannier gauge

        Parameters
        ----------
        mmn : `~wannierberri.w90files.MMN`
            the overlap matrix elements between the Wavefunctions at neighbouring k-points
        transl_inv : bool
            if True, the band-diagonal matrix elements are calculated using the Marzari & Vanderbilt 
            translational invariant formula
        eig : `~wannierberri.w90files.EIG`
            the eigenvalues of the Hamiltonian, needed to calculate BB (if None, the matrix elements are AA)
        phase : np.ndarray(shape=(n_wann, n_wann, nnb), dtype=complex)
            the phase factors to be applied to the matrix elements (if None, no phase factors are applied)
        sum_b : bool
            if True, the matrix elements are summed over the neighbouring k-points. Otherwise, the matrix elements are stored in a 5D array of shape (num_kpts, num_wann, num_wann, nnb, 3)

        Returns
        -------
        np.ndarray(shape=(num_kpts, n_wann, n_wann, nnb, 3), dtype=complex) (if sum_b=False)
        or np.ndarray(shape=(num_kpts, n_wann, n_wann, nnb, 3), dtype=complex) (if sum_b=True)
            the q-resolved matrix elements AA or BB in the Wannier gauge
        """
        assert (not transl_inv) or eig is None, "transl_inv cannot be used for BB matrix elements"
        AA_qb = np.zeros((self.num_kpts, self.num_wann, self.num_wann, 3), dtype=complex)
        for ik, w in zip(kptirr, weights_k):
            iknb = bkvec.neighbours[ik][ib]
            # Matrix < u_k | u_k+b > (mmn)
            data = mmn.data[ik][ib]                   # Hamiltonian gauge
            if eig is not None:
                data = data * eig.data[ik][:, None]  # Hamiltonian gauge (add energies)
            AAW = self.wannier_gauge(data, ik, iknb)  # Wannier gauge
            # Matrix for finite-difference schemes
            AA_qb[ik] = 1.j * AAW[:, :, None] * bkvec.wk[ib] * bkvec.bk_cart[ib, None, None, :] * w
            # Marzari & Vanderbilt formula for band-diagonal matrix elements
            if transl_inv:
                AA_qb[ik][range(self.num_wann), range(self.num_wann)] = -np.log(
                    AAW.diagonal()).imag[:, None] * bkvec.wk[ib] * bkvec.bk_cart[ib, None, :]
            if phase is not None:
                AA_qb[ik] *= phase[:, :, ib, None]
        return AA_qb


    # --- A_a(q,b) matrix --- #


    def get_AA_q(self, bkvec, mmn, kptirr, weights_k,):
        """	
         A wrapper for get_AABB_qb with eig=None
         see :meth:`~wannierberri.w90files.CheckPoint.get_AABB_qb` for more details  
         """
        return sum(self.get_AABB_q_ib(bkvec, mmn, kptirr=kptirr, weights_k=weights_k, ib=ib, transl_inv=True, eig=None, phase=None)
                   for ib in range(bkvec.NNB))


    def get_wannier_centers(self, bkvec, mmn, spreads=False, wcc_old=None):
        """
        calculate wannier centers  with the Marzarri-Vanderbilt translational invariant formula
        and optionally the spreads

        Parameters
        ----------
        mmn : :class:`~wannierberri.w90files.MMN`
            the overlap matrix elements between the Wavefunctions at neighbouring k-points
        spreads : bool
            if True, the spreads are calculated

        Returns
        -------
        np.ndarray(shape=(n_wann, 3), dtype=float)
            the wannier centers
        np.ndarray(shape=(n_wann,), dtype=float)
            the wannier spreads (in Angstrom^2) (if spreads=True)
        """
        dwcc = np.zeros((self.num_wann, 3), dtype=float)

        if wcc_old is None:
            wcc_old = self.wannier_centers_cart

        wcc_bk_phase = np.exp(1j * wcc_old.dot(bkvec.bk_cart.T))

        if spreads:
            r2 = np.zeros(self.num_wann, dtype=float)
        for ik in range(mmn.NK):
            for ib in range(bkvec.NNB):
                iknb = bkvec.neighbours[ik][ib]
                mmn_loc = self.wannier_gauge(mmn.data[ik][ib], ik, iknb)
                mmn_loc = mmn_loc.diagonal() * wcc_bk_phase[:, ib]
                log_loc = np.angle(mmn_loc)
                dwcc += -log_loc[:, None] * bkvec.wk[ib] * bkvec.bk_cart[ib][None, :]
                if spreads:
                    r2 += (1 - np.abs(mmn_loc) ** 2 + log_loc ** 2) * bkvec.wk[ib]
        dwcc /= mmn.NK
        if spreads:
            return dwcc + wcc_old, r2 / mmn.NK - np.sum(dwcc**2, axis=1)
        else:
            return dwcc + wcc_old


    def get_CCOOGG_ib(self, bkvec, uhu, kptirr, weights_k, ib1, ib2, antisym=True):
        """
        Returns the matrix elements CC, OO or GG in the Wannier gauge

        Parameters
        ----------
        mmn : :class:`~wannierberri.w90files.MMN`
            the overlap matrix elements between the Wavefunctions at neighbouring k-points
        uhu : :class:`~wannierberri.w90files.UHU` or :class:`~wannierberri.w90files.UIU`
            the matrix elements uhu or uiu produced by pw2wannier90
        antisym : bool
            if True, the antisymmetric piece of the matrix elements is calculated. Otherwise, the full matrix is calculated
        phase : np.ndarray(shape=(n_wann, n_wann, nnb), dtype=complex)
            the phase factors to be applied to the matrix elements (if None, no phase factors are applied)
        sum_b : bool
            if True, the matrix elements are summed over the neighbouring k-points. Otherwise, the matrix elements are stored in a 6D array of shape (num_kpts, num_wann, num_wann, nnb, nnb, 3)

        Returns
        -------
        np.ndarray(shape=(num_kpts, num_wann, num_wann, nnb, nnb, 3), dtype=complex) (if sum_b=False)
        or np.ndarray(shape=(num_kpts, num_wann, num_wann, nnb, nnb, 3), dtype=complex) (if sum_b=True)
            the q-resolved matrix elements CC, OO or GG in the Wannier gauge
        """
        nd_cart = 1 if antisym else 2
        shape = (self.num_kpts, self.num_wann, self.num_wann) + (3,) * nd_cart
        CC_qb = np.zeros(shape, dtype=complex)
        for ik, weight in zip(kptirr, weights_k):
            iknb1 = bkvec.neighbours[ik][ib1]
            iknb2 = bkvec.neighbours[ik][ib2]
            # Matrix < u_k+b1 | H_k | u_k+b2 > (uHu)
            data = uhu.data[ik][ib1, ib2]                 # Hamiltonian gauge
            CCW = self.wannier_gauge(data, iknb1, iknb2)  # Wannier gauge

            if antisym:
                # Matrix for finite-difference schemes (takes antisymmetric piece only)
                CC_q_ik_ib = 1.j * CCW[:, :, None] * (
                    bkvec.wk[ib1] * bkvec.wk[ib2] * (
                        bkvec.bk_cart[ib1, alpha_A] * bkvec.bk_cart[ib2, beta_A] -
                        bkvec.bk_cart[ib1, beta_A] * bkvec.bk_cart[ib2, alpha_A]))[None, None, :]
            else:
                # Matrix for finite-difference schemes (takes symmetric piece only)
                CC_q_ik_ib = CCW[:, :, None, None] * (
                    bkvec.wk[ib1] * bkvec.wk[ib2] * (
                        bkvec.bk_cart[ib1, :, None] *
                        bkvec.bk_cart[ib2, None, :]))[None, None, :, :]
            CC_qb[ik] = CC_q_ik_ib * weight
        return CC_qb

    ###########################################################################



    def get_SH_q(self, spn, eig, kptirr, weights_k):
        SH_q = np.zeros((self.num_kpts, self.num_wann, self.num_wann, 3), dtype=complex)
        assert (spn.NK, spn.NB) == (self.num_kpts, self.num_bands), \
            f"spn file has NK={spn.NK}, NB={spn.NB}, while the checkpoint has NK={self.num_kpts}, NB={self.num_bands}"
        assert (eig.NK, eig.NB) == (self.num_kpts, self.num_bands), \
            f"eig file has NK={eig.NK}, NB={eig.NB}, while the checkpoint has NK={self.num_kpts}, NB={self.num_bands}"
        for ik, weight in zip(kptirr, weights_k):
            SH_q[ik, :, :, :] = self.wannier_gauge(spn.data[ik][:, :, :] * eig.data[ik][None, :, None], ik, ik) * weight
        return SH_q

    def get_SHA_q(self, bkvec, shu, kptirr, weights_k, ib):
        """
        SHA or SA (if siu is used instead of shu)
        """
        SHA_qb = np.zeros((self.num_kpts, self.num_wann, self.num_wann, 3, 3), dtype=complex)
        assert shu.NNB == bkvec.NNB, f"shu.NNB={shu.NNB}, mmn.NNB={bkvec.NNB} - mismatch"
        for ik, weight in zip(kptirr, weights_k):
            iknb = bkvec.neighbours[ik][ib]
            SHAW = self.wannier_gauge(shu.data[ik][ib], ik, iknb)
            SHA_qb[ik] = 1.j * SHAW[:, :, None, :] * bkvec.wk[ib] * bkvec.bk_cart[ib, None, None, :, None] * weight
        return SHA_qb



    def get_SHR_q(self, bkvec, spn, mmn, kptirr, weights_k,
                  eig=None, phase=None):
        """
        SHR or SR(if eig is None)
        """
        SHR_q = np.zeros((self.num_kpts, self.num_wann, self.num_wann, 3, 3), dtype=complex)
        assert (spn.NK, spn.NB) == (self.num_kpts, self.num_bands), f"spn file has NK={spn.NK}, NB={spn.NB}, while the checkpoint has NK={self.num_kpts}, NB={self.num_bands}"
        assert (mmn.NK, mmn.NB) == (self.num_kpts, self.num_bands), f"mmn file has NK={mmn.NK}, NB={mmn.NB}, while the checkpoint has NK={self.num_kpts}, NB={self.num_bands}"
        for ik, weight in zip(kptirr, weights_k):
            SH = spn.data[ik][:, :, :]
            if eig is not None:
                SH = SH * eig.data[ik][None, :, None]
            SHW = self.wannier_gauge(SH, ik, ik)
            for ib in range(bkvec.NNB):
                iknb = bkvec.neighbours[ik][ib]
                SHM = np.tensordot(SH, mmn.data[ik][ib], axes=((1,), (0,))).swapaxes(-1, -2)
                SHRW = self.wannier_gauge(SHM, ik, iknb)
                if phase is not None:
                    SHRW = SHRW * phase[:, :, ib, None]
                SHRW = SHRW - SHW
                SHR_q[ik, :, :, :, :] += 1.j * SHRW[:, :, None] * bkvec.wk[ib] * bkvec.bk_cart[ib, None, None, :, None] * weight
        return SHR_q



    @classmethod
    def from_win(cls, win):
        logger.info("creating empty CheckPoint from Win file")
        mp_grid = np.array(win.data["mp_grid"])
        kpt_red = win.get_kpoints()
        real_lattice = win.get_unit_cell_cart_ang()
        try:
            num_wann = win["num_wann"]
        except KeyError:
            num_wann = None
        try:
            num_bands = win["num_bands"]
        except KeyError:
            num_bands = None
        return cls(real_lattice=real_lattice,
                   num_wann=num_wann,
                   num_bands=num_bands,
                   kpt_red=kpt_red,
                   mp_grid=mp_grid,)

    def select_bands(self, selected_bands):
        if selected_bands is not None:
            assert not self.wannierised, "v_matrix already set, cannot select bands"
            selected_bands_bool = np.zeros(self.num_bands, dtype=bool)
            selected_bands_bool[selected_bands] = True
            assert np.any(selected_bands_bool), "No bands selected"
            self.num_bands = sum(selected_bands_bool)
            self.selected_bands = selected_bands
        return self

    def set_frozen(self, frozen, kpt2kptirr):
        frozen_nbands = np.zeros((self.num_kpts, self.num_bands), dtype=bool)
        for ik, ikirr in enumerate(kpt2kptirr):
            frozen_nbands[ik] = frozen[ikirr]
        self.frozen_bands = frozen_nbands

    def write_epw_ukk(self, *args, **kwargs):
        """
        Returns the string of the EPW `.ukk` file
        """
        logger.warning("DeprecationWarning: write_epw_ukk is deprecated, use write_epw instead")
        return self.write_epw(*args, **kwargs)

    def write_epw(self, file, alat_angstrom, excluded_bands_list=[], nbndskip_occ=None):
        """
        Write EPW format: 

        Parameters
        ----------
        file : str or file-like
            The file to write to. If a string is provided, it will be opened for writing.
        alat_angstrom: float
            QE lattice parameter alat in Angstrom, used to express the Wannier centres in units of alat.
        excluded_bands_list: list
            Excluded original QE band indices, using 0-based numbering
        nbndskip_occ: int
            Number of excluded occupied bands, written as the second integer in the UKK header. It is not necessarily the total number of excluded bands. 
            EPW uses it to adjust the electron count when determining the Fermi level from the Wannier-interpolated bands.
            If None, it will be automatically determined as the first continuous block of excluded bands starting from the lowest band, or 0 if there is no such block.


        nbndep/nbndskip, kept bands, U, windows, exclusions, centres.
        nbndskip counts excluded occupied bands; alat_angstrom is QE alat in Angstrom.
        Only full k-point grids in EPW order are supported; no unfolding is performed.
        exclude_bands uses original QE 1-based indices, e.g. '1-3,18-20' or ''.
        The remaining bands must match the checkpoint rows in ascending order.
        """


        num_bands_original = self.num_bands + len(excluded_bands_list)
        if nbndskip_occ is None:
            nbndskip_occ = get_nbndskip_occ_from_exclude_bands(num_bands_original, excluded_bands_list)
        selected_bands = [ib for ib in range(num_bands_original) if ib not in excluded_bands_list]
        lwindow = self.lwindow
        if lwindow is None:
            raise ValueError("No saved outer window: rerun wannierise with the updated code (full k grid).")
        if len(selected_bands) != self.num_bands or lwindow.shape != (self.num_kpts, self.num_bands):
            raise ValueError("The excluded bands or saved outer window do not match the checkpoint.")
        if isinstance(file, str):
            io = open(file, 'w')
        else:
            io = file

        io.write(f"{self.num_bands} {nbndskip_occ}\n")
        for ib in selected_bands:
            io.write(f"{ib + 1}\n")

        # the unitary matrices
        for ik in range(self.num_kpts):
            v = self.v_matrix[ik]
            u_epw = np.zeros_like(v)
            u_epw[:np.sum(lwindow[ik])] = v[lwindow[ik]]
            for ib in range(self.num_bands):
                for iw in range(self.num_wann):
                    u = u_epw[ib, iw]
                    io.write("(%25.18E,%25.18E)\n" % (u.real, u.imag))

        # needs also lwindow when disentanglement is used
        for ik in range(self.num_kpts):
            for ib in range(self.num_bands):
                if lwindow[ik, ib]:
                    io.write("T\n")
                else:
                    io.write("F\n")


        #  Write T for excluded bands, F for included bands
        for ib in range(num_bands_original):
            if ib not in selected_bands:
                io.write("T\n")
            else:
                io.write("F\n")

        # now write the Wannier centers to files
        for iw in range(self.num_wann):
            io.write("%22.12E  %22.12E  %22.12E\n" % tuple(self.wannier_centers_cart[iw] / alat_angstrom))

        if isinstance(file, str):
            io.close()




def get_nbndskip_occ_from_exclude_bands(num_bands_original, exclude_bands):
    """
    Determine the number of excluded occupied bands (nbndskip_occ) from the list of excluded bands.
    determined as the first continuous block of excluded bands starting from the lowest band, or 0 if there is no such block.
    only works if there are at most two continuous blocks of excluded bands, and each of them either starts from 0 or ends at num_bands_original - 1.
    Otherwise, it raises a ValueError and asks the user to provide nbndskip_occ explicitly.
    """
    if len(exclude_bands) == 0:
        return 0
    exclude_sorted = np.sort(exclude_bands)
    gaps = np.where(np.diff(exclude_sorted) > 1)[0]
    if len(gaps) > 1:
        raise ValueError(f"exclude_bands = {exclude_bands} has more than two continuous blocks, cannot determine nbndskip_occ automatically. Please provide it as an argument to write_epw()")
    if exclude_sorted[0] == 0:
        if len(gaps) == 0:
            return len(exclude_sorted)
        if exclude_sorted[-1] != num_bands_original - 1:
            raise ValueError(f"exclude_bands = {exclude_bands} has a gap, but does not end at the last band, cannot determine nbndskip_occ automatically. Please provide it as an argument to write_epw()")
        return gaps[0] + 1
    if len(gaps) > 0:
        raise ValueError(f"exclude_bands = {exclude_bands} has a gap, but does not start from 0, cannot determine nbndskip_occ automatically. Please provide it as an argument to write_epw()")
    if exclude_sorted[-1] != num_bands_original - 1:
        raise ValueError(f"exclude_bands = {exclude_bands} has no gap, but does not end at the last band and does not start from 0, cannot determine nbndskip_occ automatically. Please provide it as an argument to write_epw()")
    return 0
