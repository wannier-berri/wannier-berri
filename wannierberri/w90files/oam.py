import numpy as np
from .w90file import W90_file, auto_kptirr, check_shape
from ..utility import cached_einsum
import logging
logger = logging.getLogger(__name__)


class OAM(W90_file):
    """
    SPN.data[ik, m, n, ipol] = <u_{m,k}|S_ipol|u_{n,k}>
    """

    extension = "spn"

    def __init__(self, data, NK=None):
        super().__init__(data=data, NK=NK)
        shape = check_shape(self.data)
        self.NB = shape[0]
        assert shape == (self.NB, self.NB, 3), f"SPN data must have shape (NB, NB, 3), got {shape}"



    @classmethod
    def from_bandstructure(cls, bandstructure,
                           l_list=None,
                           paw_setups=None,
                           paw_overlap=False,
                           verbose=False,
                           selected_kpoints=None,
                           kptirr=None,
                           NK=None
                           ):
        """
        Create an SPN object from a BandStructure object
        So far only delta-localised s-orbitals are implemented

        Parameters
        ----------
        bandstructure : BandStructure
            the band structure object
        l_list : list of int
            the angular momentum quantum numbers of all projector channels, all atoms in one list (every channel
            weighted 1). Ignored if `paw_setups` is given.
        paw_setups : list of tuple (l_j, n_j, S_jj)
            per atom: the l and the principal quantum number n of each partial wave (n < 0: unbound) and the radial
            overlap S_jj' = int_0^rc phi_j phi_j' r^2 dr (may be None if paw_overlap is False).
        paw_overlap : bool
            False (default): GPAW's orbmag convention (gpaw/new/orbmag.py): bound partial waves only, each weighted 1,
            no terms between different partial waves. True: the full one-centre matrix element,
            sum_{j,j' with l_j = l_j'} S_jj' P*_(j m) <Y_m|L|Y_m'> P_(j' m').
        normalize : bool
            if True, the wavefunctions are normalised
        """
        assert not bandstructure.spinor, "BandStructure must be scalar for OAM calculation"
        NK, selected_kpoints, kptirr = auto_kptirr(
            bandstructure, selected_kpoints=selected_kpoints, kptirr=kptirr, NK=NK)
        from ..symmetry.angular_momentum import get_L_shell_gpaw

        # terms (start1, start2, l, weight): P[:, start1:start1+2l+1]^* L_l P[:, start2:start2+2l+1] * weight
        terms = []
        if paw_setups is None:
            start = 0
            for l in l_list:
                terms.append((start, start, l, 1.0))
                start += 2 * l + 1
        else:
            offset = 0
            for l_j, n_j, S_jj in paw_setups:
                starts = list(offset + np.cumsum([0] + [2 * l + 1 for l in l_j[:-1]]))
                for j1, l1 in enumerate(l_j):
                    for j2, l2 in enumerate(l_j):
                        if l1 != l2 or l1 == 0:
                            continue
                        if paw_overlap:
                            terms.append((starts[j1], starts[j2], l1, S_jj[j1][j2]))
                        elif j1 == j2 and n_j[j1] >= 0:
                            terms.append((starts[j1], starts[j1], l1, 1.0))
                offset += sum(2 * l + 1 for l in l_j)
        L_matrices = {l: get_L_shell_gpaw(l).transpose(1, 2, 0) for l in set(t[2] for t in terms)}  # (n_orb, n_orb, 3)

        if verbose:
            logger.info(f"Creating OAM from bandstructure with {bandstructure.num_bands} bands and {len(bandstructure.kpoints)} k-points")
        data = {}
        for ikirr in kptirr:
            P = bandstructure.kpoints_paw[selected_kpoints[ikirr]].proj
            data[ikirr] = sum([w * cached_einsum('mi,nj,ija->mna', P[:, s1:s1 + 2 * l + 1].conj(), P[:, s2:s2 + 2 * l + 1], L_matrices[l])
                               for s1, s2, l, w in terms])
        return OAM(data=data, NK=NK)

    def select_bands(self, selected_bands):
        return super().select_bands(selected_bands, dimensions=(0, 1))
