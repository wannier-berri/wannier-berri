"""some basic classes to construct formulae for evaluation"""

from functools import lru_cache

import numpy as np
import abc
from ..utility import hermitize
from ..cached_einsum import cached_einsum
from ..symmetry.point_symmetry import TransformProduct
from collections.abc import Iterable

import logging
logger = logging.getLogger(__name__)


class Formula(abc.ABC):
    @abc.abstractmethod
    def __init__(self, data_K=None, internal_terms=True, cross_terms=True, external_terms=True,
                 transformTR=None, transformInv=None, ndim=0, OO_uIu=False,
                 FF_rotAA=False,
                 CCab_antisym=False,
                 project_on_WF=None,
                 project_on_atoms=None,
                 component=None,
                 symmetrize_as_scalar=False,
                 ):
        self.internal_terms = internal_terms
        self.external_terms = external_terms
        self.cross_terms = cross_terms
        self.key_OO = 'OO' if OO_uIu else 'rotAA'
        self.key_FF = 'rotAAab' if FF_rotAA else 'FF'
        self.key_CCab = 'CCab_antisym' if CCab_antisym else 'CCab'
        if data_K is not None:
            if data_K.force_internal_terms_only:
                self.external_terms = False
                self.cross_terms = False
        self.ndim = ndim
        self.transformTR = transformTR
        self.transformInv = transformInv
        self.project_WF = project_on_WF
        self.project_atoms = project_on_atoms
        self.component = parse_component(component)
        self.symmetrize_as_scalar = symmetrize_as_scalar
        if self.symmetrize_as_scalar:
            if self.get_component_ndim(self.ndim) != 0:
                raise ValueError(
                    "symmetrize_as_scalar=True is only one component is selected (e.g. component='x' or component=(0,))"
                )
            logger.warning(
                "symmetrize_as_scalar=True treats the selected component as a scalar "
                "during symmetrization and is only valid if that component is invariant under "
                "the crystal point group; in general, compute the full tensor and slice afterward."
                "USE WITH CAUTION ON YOUR OWN RISK!"
            )


    def get_component(self, data):
        if self.component is None:
            return data
        else:
            return data[..., *self.component]

    def get_component_ndim(self, default):
        if self.component is None:
            return default
        return get_comp_ndim(self.component)


class Formula_ln(Formula):

    """
    A "Formula" is a ground concept of our calculation. Assume that we have divided
    all our Wannierised states into two subspaces, called "inn" and "out".
    We call a matrix "covariant" if it is covariant under gauge transformations
    inside the "inn" or "out" subspaces but do not intermix them.
    A `Formula_ln` object has methods that returns submatrices of the covariant matrix.
    """

    @abc.abstractmethod
    def __init__(self, data_K=None, **parameters):
        super().__init__(data_K, **parameters)

    @abc.abstractmethod
    def ln(self, ik, inn, out):
        r"""Returns the submatrix :math:`X_{ln}` at point `ik`, where
        :math:`l \in \mathrm{out}` and :math:`n \in \mathrm{inn}`
        """

    @abc.abstractmethod
    def nn(self, ik, inn, out):
        r"""Returns the submatrix :math:`X_{nn'}` at point `ik`, where
        :math:`n, n' \in \mathrm{inn}`
        """

    def nl(self, ik, inn, out):
        r"""Returns the submatrix :math:`X_{nl}` at point `ik`, where
        :math:`l \in \mathrm{out}` and :math:`n \in \mathrm{inn}`
        """
        return self.ln(ik, out, inn)

    def ll(self, ik, inn, out):
        r"""Returns the submatrix :math:`X_{ll'}` at point `ik`, whee
        :math:`l, l' \in \mathrm{out}`
        """
        return self.nn(ik, out, inn)

    @property
    def additive(self):
        """ if Trace_A+Trace_B = Trace_{A+B} holds.
        needs override for quantities that do not obey this rule (e.g. Orbital magnetization)
        """
        return True

    def trace(self, ik, inn, out):
        "Returns a trace over the `inn` states"
        return cached_einsum("nn...->...", self.nn(ik, inn, out)).real


class Matrix_ln(Formula_ln):
    "anything that can be called just as elements of a matrix"

    def __init__(self, matrix, **kwargs):
        super().__init__(ndim=matrix.ndim - 3, **kwargs)
        self.matrix = matrix

    def ln(self, ik, inn, out):
        return self.get_component(self.matrix[ik][out][:, inn])

    def nn(self, ik, inn, out):
        return self.get_component(self.matrix[ik][inn][:, inn])


class Matrix_GenDer_ln(Formula_ln):
    "generalized erivative of Matrix_ln"

    def __init__(self, matrix, matrix_comader, D, transformTR=None, transformInv=None, component=None):
        self.A = matrix
        self.dA = matrix_comader
        self.D = D
        self.ndim = matrix.ndim + 1
        if transformTR is not None:
            self.transformTR = transformTR
        if transformInv is not None:
            self.transformInv = transformInv
        self.component = parse_component(component)

    def nn(self, ik, inn, out):
        summ = self.dA.nn(ik, inn, out)
        summ -= cached_einsum("mld,lnb...->mnb...d", self.D.nl(ik, inn, out), self.A.ln(ik, inn, out))
        summ += cached_einsum("mlb...,lnd->mnb...d", self.A.nl(ik, inn, out), self.D.ln(ik, inn, out))
        return self.get_component(summ)

    def ln(self, ik, inn, out):
        summ = self.dA.ln(ik, inn, out)
        summ -= cached_einsum("mld,lnb...->mnb...d", self.D.ln(ik, inn, out), self.A.nn(ik, inn, out))
        summ += cached_einsum("mlb...,lnd->mnb...d", self.A.ll(ik, inn, out), self.D.ln(ik, inn, out))
        return self.get_component(summ)


class FormulaProduct(Formula_ln):
    """a class to store a product of several formulae"""

    def __init__(self, formula_list, name="unknown", hermitian=False):
        if type(formula_list) not in (list, tuple):
            formula_list = [formula_list]
        comp_list = [f.component for f in formula_list]
        if any(comp is None for comp in comp_list):
            assert all(comp is None for comp in comp_list), "all formulae must have component=None or all must have component specified"
            self.component = None
        else:
            self.component = sum(comp_list, start=())
        self.transformTR = TransformProduct(f.transformTR for f in formula_list)
        self.transformInv = TransformProduct(f.transformInv for f in formula_list)
        self.name = name
        self.formulae = formula_list
        self.hermitian = hermitian
        ndim_list = [f.ndim for f in formula_list]
        self.ndim = sum(ndim_list)
        self.einsumlines = []
        letters = "abcdefghijklmnopqrstuvw"
        dim = ndim_list[0]
        for d in ndim_list[1:]:
            self.einsumlines.append("LM" + letters[:dim] + ",MN" + letters[dim:dim + d] + "->LN" + letters[:dim + d])
            dim += d

    def nn(self, ik, inn, out):
        matrices = [frml.nn(ik, inn, out) for frml in self.formulae]
        res = matrices[0]
        for mat, line in zip(matrices[1:], self.einsumlines):
            res = cached_einsum(line, res, mat)
        if self.hermitian:
            res = hermitize(res, 0, 1)
        return self.get_component(np.array(res, dtype=complex))

    def ln(self, ik, inn, out):
        raise NotImplementedError()



class FormulaSum(Formula_ln):
    """a class to store a sum of several formulae
    Parameters
    ----------
    formula_list: list
        list of formulas
    index_list: list of string
        Index of formulas.
        All formulas will transpose to index of first formula in the list before sum together.

    return an array with same index with first formula.
    """

    def __init__(self, formula_list, sign, index_list, name="unknown"):
        if type(formula_list) not in (list, tuple):
            formula_list = [formula_list]
        comp_list = [f.component for f in formula_list]
        assert all(comp == comp_list[0] for comp in comp_list), "all formulae must have same component"
        self.component = comp_list[0]
        assert len(formula_list) > 0, 'formula_list is empty'
        TRodd_list = [f.transformTR.factor for f in formula_list]
        Iodd_list = [f.transformInv.factor for f in formula_list]
        # assert only works for same transform_ident or transform_odd
        assert len(set(TRodd_list)) == 1, 'formula in formula_list have different TRodd'
        assert len(set(Iodd_list)) == 1, 'formula in formula_list have different Iodd'
        self.transformTR = formula_list[0].transformTR
        self.transformInv = formula_list[0].transformInv
        self.name = name
        self.formulae = formula_list
        self.index = index_list
        self.sign = sign
        self.ndim = formula_list[0].ndim
        self._additive = np.all([f.additive for f in formula_list])

    def nn(self, ik, inn, out):
        matrices = [frml.nn(ik, inn, out) for frml in self.formulae]
        res = self.sign[0] * matrices[0]
        for mat, sign, index in zip(matrices[1:], self.sign[1:], self.index[1:]):
            res += sign * cached_einsum('MN' + index + '->MN' + self.index[0], mat)
        return self.get_component(np.array(res, dtype=complex))

    def ln(self, ik, inn, out):
        raise NotImplementedError()

    @property
    def additive(self):
        return self._additive


class DeltaProduct(Formula_ln):
    """a class to store a product of formulae and delta function"""

    def __init__(self, delta_f, formula, einsumstr):
        self.formula = formula
        self.component = formula.component
        self.delta_f = delta_f
        self.transformTR = self.formula.transformTR
        self.transformInv = self.formula.transformInv
        self.ndim = len(einsumstr.split('->')[1]) - 2
        self.einsumstr = einsumstr

    def nn(self, ik, inn, out):
        matrix = self.formula.nn(ik, inn, out)
        res = cached_einsum(self.einsumstr, self.delta_f, matrix)
        return self.get_component(np.array(res, dtype=complex))

    def ln(self, ik, inn, out):
        raise NotImplementedError()



_AXIS_MAP = {"x": 0, "y": 1, "z": 2, ":": slice(None)}


def get_comp_ndim(slice_tuple):
    ndim = 0
    if slice_tuple is None:
        return None
    for i in slice_tuple:
        if isinstance(i, int):
            continue
        elif isinstance(i, slice):
            ndim += 1
        else:
            raise ValueError(f"slice_tuple must be a tuple of int or slice; got {slice_tuple!r}")
    return ndim


def unparse_component(component):
    if component is None:
        return None
    res = ""
    for i in component:
        if isinstance(i, int):
            res += "xyz"[i]
        elif isinstance(i, slice):
            res += ":"
        else:
            raise ValueError(f"component must be a tuple of int or slice; got {component!r}")
    return res


@lru_cache(maxsize=None)
def parse_component(component):
    if component is None:
        return None
    message = (
        "component must be a 3-character string of 'x', 'y', 'z' or "
        f"three 0-based integer indices in {{0, 1, 2}}; got {component!r}"
    )
    if isinstance(component, str):
        try:
            return tuple(_AXIS_MAP[ch] for ch in component.lower())
        except KeyError:
            raise ValueError(message)
    if not isinstance(component, Iterable):
        raise ValueError(message)

    def check_index(i):
        if type(i) is int:
            if i not in (0, 1, 2):
                raise ValueError(message)
        elif type(i) is slice:
            if i.start not in (None, 0, 1, 2) or i.stop not in (None, 0, 1, 2) or i.step not in (None, 1):
                raise ValueError(message)
            return i
        else:
            raise ValueError(message)
    for i in component:
        check_index(i)
    return tuple(component)
