import numpy as np
from .formula import Formula
from ..symmetry.point_symmetry import transform_ident, transform_trans, transform_odd, transform_odd_trans_021
from ..formula.covariant import SpinVelocity
from ..utility import cached_einsum
from operator import index


class Formula_dyn_ident(Formula):

    def __init__(self, data_K):
        super().__init__(data_K)
        self.transformTR = transform_ident
        self.transformInv = transform_ident
        self.ndim = 0

    def trace_ln(self, ik, inn1, inn2):
        return len(inn1) * len(inn2)


class Formula_OptCond(Formula):

    def __init__(self, data_K, **parameters):
        super().__init__(data_K, **parameters)
        A = data_K.get_A_H(external_terms=self.external_terms)
        self.AA = 1j * A[:, :, :, :, None] * A.swapaxes(1, 2)[:, :, :, None, :]
        self.ndim = 2
        self.transformTR = transform_trans
        self.transformInv = transform_ident

    def trace_ln(self, ik, inn1, inn2):
        return self.AA[ik, inn1].sum(axis=0)[inn2].sum(axis=0)


class Formula_OptCond_dH(Formula):

    def __init__(self, data_K, transformTR, transformInv, key="pertHam", **parameters):
        super().__init__(data_K, **parameters)
        A = data_K.get_A_H(external_terms=self.external_terms)
        self.AA = 1j * A[:, :, :, :, None] * A.swapaxes(1, 2)[:, :, :, None, :]
        self.dH = data_K.covariant(key)
        self.ndim = 2
        self.transformTR = transformTR
        self.transformInv = transformInv

    def trace_ln(self, ik, inn1, inn2):
        AA = self.AA[ik, inn1, :][:, inn2]
        dH1 = self.dH.matrix[ik, inn1, :][:, inn1]
        dH2 = self.dH.matrix[ik, inn2, :][:, inn2]
        return cached_einsum("mnab,lm->ab", AA, dH1) - cached_einsum("mnab,nl->ab", AA, dH2)


class Formula_OptCond_dHleft(Formula_OptCond_dH):

    def trace_ln(self, ik, inn1, inn2):
        AA = self.AA[ik, inn1, :][:, inn2]
        dH1 = self.dH.matrix[ik, inn1, :][:, inn1]
        return cached_einsum("mnab,lm->ab", AA, dH1)


class Formula_OptCond_dHright(Formula_OptCond_dH):

    def trace_ln(self, ik, inn1, inn2):
        AA = self.AA[ik, inn1, :][:, inn2]
        dH2 = self.dH.matrix[ik, inn2, :][:, inn2]
        return cached_einsum("mnab,nl->ab", AA, dH2)



class Formula_OptCondPert(Formula_OptCond):

    def __init__(self, data_K, transformTR, transformInv, key="pertHam", **parameters):
        super().__init__(data_K, **parameters)
        A = data_K.get_A_H(external_terms=self.external_terms)
        dA = data_K.get_pert_A_H(external_terms=self.external_terms, key=key)
        self.AA = 1j * A[:, :, :, :, None] * dA.swapaxes(1, 2)[:, :, :, None, :]
        self.AA += 1j * dA[:, :, :, :, None] * A.swapaxes(1, 2)[:, :, :, None, :]
        self.ndim = 2
        self.transformTR = transformTR
        self.transformInv = transformInv

    def trace_ln(self, ik, inn1, inn2):
        return self.AA[ik, inn1].sum(axis=0)[inn2].sum(axis=0)


_SHC_AXIS_MAP = {"x": 0, "y": 1, "z": 2}


def _parse_shc_component(component):
    message = (
        "component must be a 3-character string of 'x', 'y', 'z' or "
        f"three 0-based integer indices in {{0, 1, 2}}; got {component!r}"
    )
    if isinstance(component, str):
        lower = component.lower()
        if len(lower) == 3 and all(ch in _SHC_AXIS_MAP for ch in lower):
            return tuple(_SHC_AXIS_MAP[ch] for ch in lower)
        raise ValueError(message)
    try:
        items = tuple(component)
        if any(isinstance(i, (bool, np.bool_)) for i in items):
            raise TypeError(message)
        indices = tuple(index(i) for i in items)
    except TypeError as exc:
        raise ValueError(message) from exc
    if len(indices) != 3 or any(i not in (0, 1, 2) for i in indices):
        raise ValueError(message)
    return indices


class Formula_SHC(Formula):

    def __init__(self, data_K, SHC_type='ryoo', component=None, shc_abc=None, **parameters):
        if shc_abc is not None:
            raise ValueError(
                "shc_abc has been removed because it used 1-based indexing; "
                "use 0-based component=... (e.g. 'xyz' or (0, 1, 2)) instead; "
                f"got shc_abc={shc_abc!r}"
            )
        super().__init__(data_K, **parameters)
        A = SpinVelocity(data_K, SHC_type, external_terms=self.external_terms).matrix
        B = -1j * data_K.get_A_H(external_terms=self.external_terms)
        self.imAB = np.imag(A[:, :, :, :, None, :] * B.swapaxes(1, 2)[:, :, :, None, :, None])
        self.ndim = 3
        if component is not None:
            a, b, c = _parse_shc_component(component)
            self.imAB = self.imAB[:, :, :, a, b, c]
            self.ndim = 0
        self.transformTR = transform_ident
        self.transformInv = transform_ident

    def trace_ln(self, ik, inn1, inn2):
        return self.imAB[ik, inn1].sum(axis=0)[inn2].sum(axis=0)


class ShiftCurrentFormula(Formula):

    def __init__(self, data_K, sc_eta, **parameters):
        super().__init__(data_K, **parameters)
        D_H = data_K.D_H
        V_H = data_K.Xbar('Ham', 1)
        del2E_H = data_K.Xbar('Ham', 2)
        dEig_inv = data_K.dEig_inv.swapaxes(2, 1)

        # define D using broadening parameter
        E_K = data_K.E_K
        dEig = E_K[:, :, None] - E_K[:, None, :]
        dEig_inv_Pval = dEig / (dEig ** 2 + sc_eta ** 2)
        D_H_Pval = -V_H * dEig_inv_Pval[:, :, :, None]

        # commutators
        # ** the spatial index of D_H_Pval corresponds to generalized derivative direction
        # ** --> stored in the fourth column of output variables
        sum_HD = (cached_einsum('knlc,klma->knmca', V_H, D_H_Pval) -
                  cached_einsum('knnc,knma->knmca', V_H, D_H_Pval) -
                  cached_einsum('knla,klmc->knmca', D_H_Pval, V_H) +
                  cached_einsum('knma,kmmc->knmca', D_H_Pval, V_H))

        # ** this one is invariant under a<-->c
        DV_bit = (cached_einsum('knmc,knna->knmca', D_H, V_H) -
                  cached_einsum('knmc,kmma->knmca', D_H, V_H) +
                  cached_einsum('knma,knnc->knmca', D_H, V_H) -
                  cached_einsum('knma,kmmc->knmca', D_H, V_H))

        # generalized derivative
        A_gen_der = (+ 1j * (del2E_H + sum_HD + DV_bit) * dEig_inv[:, :, :, np.newaxis, np.newaxis])
        if self.external_terms:
            # ** the spatial index of A_Hbar with diagonal terms corresponds to generalized derivative direction
            # ** --> stored in the fourth column of output variables
            A_Hbar = data_K.Xbar('AA')
            A_Hbar_der = data_K.Xbar('AA', 1)
            sum_AD = (cached_einsum('knlc,klma->knmca', A_Hbar, D_H_Pval) -
                      cached_einsum('knnc,knma->knmca', A_Hbar, D_H_Pval) -
                      cached_einsum('knla,klmc->knmca', D_H_Pval, A_Hbar) +
                      cached_einsum('knma,kmmc->knmca', D_H_Pval, A_Hbar))
            AD_bit = (cached_einsum('knnc,knma->knmac', A_Hbar, D_H) -
                      cached_einsum('kmmc,knma->knmac', A_Hbar, D_H) +
                      cached_einsum('knna,knmc->knmac', A_Hbar, D_H) -
                      cached_einsum('kmma,knmc->knmac', A_Hbar, D_H))
            AA_bit = (cached_einsum('knnb,knma->knmab', A_Hbar, A_Hbar) -
                      cached_einsum('kmmb,knma->knmab', A_Hbar, A_Hbar))

            A_gen_der += A_Hbar_der + AD_bit - 1j * AA_bit + sum_AD

        # generalized derivative is fourth index of A, we put it into third index of Imn
        A_H = data_K.get_A_H(external_terms=self.external_terms)
        # here we take the -real part to eliminate the 1j factor in the final factor
        Imn = - cached_einsum('knmca,kmnb->knmabc', A_gen_der, A_H).imag
        Imn += Imn.swapaxes(4, 5)  # symmetrize b and c

        self.Imn = Imn
        self.ndim = 3
        self.transformTR = transform_ident
        self.transformInv = transform_odd

    def trace_ln(self, ik, inn1, inn2):
        return self.Imn[ik, inn1].sum(axis=0)[inn2].sum(axis=0)


class InjectionCurrentFormula(Formula):
    """
    Eq. (10) of Lihm and Park, PRB 105, 045201 (2022)
    Use v_mn = i * r_mn * (e_m - e_n) / hbar to replace v with r.
    """

    def __init__(self, data_K, **parameters):
        super().__init__(data_K, **parameters)
        A_H = data_K.get_A_H(external_terms=self.external_terms)
        Vn = data_K.delE_K
        # compute delta_V[k, m, n, a] = V_H[k, m, m, a] - V_H[k, n, n, a]
        delta_V = Vn[:, :, None, :] - Vn[:, None, :, :]  # (k, m, n, a)

        Imn = cached_einsum('kmna,kmnb,knmc->kmnabc', delta_V, A_H, A_H)

        self.Imn = Imn
        self.ndim = 3
        self.transformTR = transform_odd_trans_021
        self.transformInv = transform_odd


    def trace_ln(self, ik, inn1, inn2):
        return self.Imn[ik, inn1].sum(axis=0)[inn2].sum(axis=0)
