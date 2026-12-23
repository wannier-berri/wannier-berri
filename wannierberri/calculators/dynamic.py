import numpy as np
import abc
import functools
import warnings

from ..utility import Gaussian, Lorentzian, FermiDirac
from ..cached_einsum import cached_einsum
from ..grid.simplex import omega_intervals
from ..result import EnergyResult
from .calculator import Calculator, MultitermCalculator
from ..formula.formula import parse_component
from copy import copy
from scipy.constants import elementary_charge, hbar, electron_mass, physical_constants, angstrom
from .. import factors as factors
from ..symmetry.point_symmetry import transform_ident, transform_trans


bohr_magneton = elementary_charge * hbar / (2 * electron_mass)
bohr = physical_constants['Bohr radius'][0] / angstrom
eV_au = physical_constants['electron volt-hartree relationship'][0]


#######################################
#                                     #
#      integration (Efermi-omega)     #
#                                     #
#######################################


class DynamicCalculator(Calculator, abc.ABC):
    """
    Base class for calculators, which depend on Fermi level and frequency (omega). 

    Parameters
    ----------
    Efermi : array_like
        Fermi level(s) in eV.
    omega : array_like
        Frequencies in eV.
    kBT : float
        Temperature in eV.
    smr_fixed_width : float
        Fixed smearing width in eV.
    smr_type : str
        Type of smearing function. Can be 'Lorentzian' or 'Gaussian'.
    max_smear_arg : float
        For efficiency, when the argument of the smearing function is larger than max_smear_arg * smr_fixed_width, 
        the corresponding pairs of bands are ignored. If None, it is set to 100 for Lorentzian and 5 for Gaussian.
    tetra_delta : bool
        Evaluate the delta functions delta(E_n - E_m -/+ omega) by the linear tetrahedron method instead of the
        smearing, for the calculators that allow it (`JDOS`, `OpticalConductivity`, `SHC`, `ShiftCurrent`,
        `InjectionCurrent`). Only the delta functions: the principal-value (real) part of `OpticalConductivity` and
        `SHC` still uses the Lorentzian of width ``smr_fixed_width``, as with ``smr_type='Gaussian'``. The band
        energies are interpolated linearly between the corners of the parallelepiped (or tetrahedron) around each
        k-point, while the matrix elements and the occupation factors are taken at the k-point itself. ``omega``
        must be finite and increasing. Requires a grid (not a path). For a band pair whose energy difference is
        constant within a tetrahedron (to 1e-3 of the spacing of ``omega``), the delta function cannot be sampled
        at the frequencies, and its weight is put into the interval around the nearest frequency, as with
        ``tetra_delta_average=True``. As for the static calculators with the tetrahedron method, the cells are not
        symmetric under the point group, so the results with ``use_irred_kpt=True`` or ``symmetrize=True`` differ
        from those on the full grid without symmetrization, by the error of the discretization.
    tetra_delta_average : bool
        With ``tetra_delta=True``, give at each frequency the average of the delta function over the interval
        between the midpoints to the neighbouring frequencies (``omega`` then needs at least two values), instead of
        its value at that frequency. The integral of the delta function over these intervals is then kept, also for
        features narrower than the intervals (e.g. band gaps that are nearly constant within a cell), but the
        result depends on the frequency grid.
    tetra_occupation : bool
        With ``tetra_delta=True`` and ``kBT=0``, take the occupation factors f(E_m) - f(E_n) also inside the
        tetrahedra (cut by the Fermi surface of each band), together with the delta functions (and with the
        principal-value part if ``tetra_reactive=True``; otherwise the Lorentzian of the principal-value part keeps
        the occupations at the k-point). The matrix elements are still taken at the k-point. As without the
        tetrahedron method, the pairs of bands within one group of degenerate bands at the k-point are not included,
        also where they split within the cell: their matrix elements depend on the choice of the states within the
        group (except for `JDOS`, which has no matrix elements). Not switched on by ``tetra=True``.
    kwargs_formula : dict
        Additional keyword arguments for the formula class.
    """

    # if True, only the pair of each band group with itself is taken (terms with a single band index)
    self_pairs_only = False

    use_tetra_delta_12 = False  # if True, factor_omega uses delta(E1 - E2 - omega) from the tetrahedron method (tetra_delta=True)
    use_tetra_delta_21 = False  # if True, factor_omega uses delta(E2 - E1 - omega) from the tetrahedron method (tetra_delta=True)
    use_tetra_reactive_12 = False  # if True, factor_omega uses the principal-value part of 1/(E1 - E2 - omega) from the tetrahedron method (tetra_delta=True)
    use_tetra_reactive_21 = False  # if True, factor_omega uses the principal-value part of 1/(E2 - E1 - omega) from the tetrahedron method (tetra_delta=True)
    use_tetra_occupation = False  # if True, factor_omega uses the occupation factors also inside the tetrahedra (tetra_delta=True and kBT=0)

    def __init__(self, Efermi=None, omega=None, kBT=0, smr_fixed_width=0.1,
                 max_smear_arg=None, smr_type='Lorentzian',
                 kwargs_formula=None, dtype=complex,
                 tetra=False,
                 tetra_delta=False, tetra_delta_average=False,
                 tetra_reactive=False, tetra_occupation=False, **kwargs):

        if tetra:
            if self.allow_tetra_delta:
                tetra_delta = True
            if self.allow_tetra_reactive:
                tetra_reactive = True

        if kwargs_formula is None:
            kwargs_formula = {}
        super().__init__(**kwargs)
        self.Efermi = np.array(Efermi).reshape(-1)
        self.omega = omega
        self.kBT = kBT
        self.smr_fixed_width = smr_fixed_width
        self.smr_type = smr_type
        if tetra_delta and not self.allow_tetra_delta:
            raise ValueError(f"the tetrahedron method (tetra_delta=True) is not implemented for {type(self).__name__}")
        if tetra_reactive and not self.allow_tetra_reactive:
            raise ValueError(f"the tetrahedron method for the principal-value part (tetra_reactive=True) is not implemented for {type(self).__name__}")
        self.tetra_delta = tetra_delta
        self.tetra_reactive = tetra_reactive
        self.omega_edges = None
        if tetra_delta:
            w = np.asarray(omega, dtype=float).reshape(-1)
            nmin = 2 if tetra_delta_average else 1
            if len(w) < nmin or not np.all(np.isfinite(w)) or np.any(np.diff(w) <= 0):
                raise ValueError("with the tetrahedron method (tetra_delta=True), omega must be finite and increasing" +
                                 (", with at least two values for tetra_delta_average=True" if tetra_delta_average
                                  else "") + f"; got {omega}")
            if tetra_delta_average:
                # the edges of the intervals around the frequencies, at the midpoints between them
                self.omega_edges = omega_intervals(w)
        elif tetra_delta_average:
            raise ValueError("tetra_delta_average=True requires tetra_delta=True")
        if tetra_occupation and not tetra_delta:
            raise ValueError("tetra_occupation=True requires tetra_delta=True")
        if tetra_occupation and kBT != 0:
            raise ValueError(f"tetra_occupation=True requires kBT=0, got {kBT}")
        if tetra_occupation and self.self_pairs_only:
            raise ValueError(f"tetra_occupation=True is not implemented for {type(self).__name__}")
        if tetra_occupation and self.allow_tetra_reactive and not tetra_reactive:
            warnings.warn("with tetra_occupation=True but tetra_reactive=False, the principal-value part keeps the "
                          "occupations at the k-points, while the delta functions take them within the tetrahedra; "
                          "use tetra_reactive=True for consistent real and imaginary parts")
        self.tetra_occupation = tetra_occupation
        self.kwargs_formula = copy(kwargs_formula)
        self.Formula = None
        self.constant_factor = 1.
        self.dtype = dtype
        self.EFmin = self.Efermi.min()
        self.EFmax = self.Efermi.max()
        self.omegamin = self.omega.min()
        self.omegamax = self.omega.max()
        self.eocc1max = self.EFmin - 30 * self.kBT
        self.eocc0min = self.EFmax + 30 * self.kBT

        if self.smr_type == 'Lorentzian':
            self.smear = functools.partial(Lorentzian, width=self.smr_fixed_width)
            if max_smear_arg is None:
                max_smear_arg = 100
        elif self.smr_type == 'Gaussian':
            self.smear = functools.partial(Gaussian, width=self.smr_fixed_width, adpt_smr=False)
            if max_smear_arg is None:
                max_smear_arg = 5
        else:
            raise ValueError("Invalid smearing type {self.smr_type}")
        self.max_smear_width = max_smear_arg * self.smr_fixed_width
        self.FermiDirac = functools.partial(FermiDirac, mu=self.Efermi, kBT=self.kBT)

    # with tetra_occupation=True, whether the pairs of bands within one group of degenerate bands are included (only
    # without matrix elements, which would depend on the choice of the states within the group)
    tetra_occupation_same_group = False

    @property
    def allow_tetra_delta(self):
        return self.use_tetra_delta_12 or self.use_tetra_delta_21

    @property
    def allow_tetra_reactive(self):
        return self.use_tetra_reactive_12 or self.use_tetra_reactive_21

    @abc.abstractmethod
    def factor_omega(self, E1, E2):
        """determines a frequency-dependent factor for bands with energies E1 and E2

        Calculators with ``allow_tetra == True`` take additional arguments ``tetra_delta_12`` and ``tetra_delta_21``: with tetra_delta=True, the pair
        of arrays (delta(E1 - E2 - omega), delta(E2 - E1 - omega)) from the tetrahedron method (None for the one
        not used), otherwise None. Those with ``allow_tetra_reactive == True`` take also ``tetra_reactive_12`` and
        ``tetra_reactive_21``, the same for P 1/(E1 - E2 - omega) and P 1/(E2 - E1 - omega), with tetra_reactive=True.
        With tetra_occupation=True, all of these are arrays [Efermi, omega] that include the occupation factors,
        ``occupation`` gives the occupation factors at the k-point [Efermi] (for the parts not from the tetrahedron
        method), and the result is [Efermi, omega]."""

    def factor_Efermi(self, E1, E2):
        return self.FermiDirac(E2) - self.FermiDirac(E1)

    def nonzero(self, E1, E2):
        if (E1 < self.eocc1max and E2 < self.eocc1max) or (E1 > self.eocc0min and E2 > self.eocc0min):
            return False
        else:
            return True

    @property
    def tetra_any(self):
        return self.tetra_delta or self.tetra_reactive or self.tetra_occupation

    def __call__(self, data_K):
        formula = self.Formula(data_K=data_K, **self.kwargs_formula)
        restot_shape = (len(self.omega), len(self.Efermi)) + (3,) * formula.ndim
        restot_shape_tmp = (
            len(self.omega), len(self.Efermi) * 3 ** formula.ndim)  # we will first get it in this shape, then transpose

        restot = np.zeros(restot_shape_tmp, self.dtype)

        for ik in range(data_K.nk):
            degen_groups = data_K.get_bands_in_range_groups_ik(
                ik, -np.inf, np.inf, degen_thresh=self.degen_thresh, degen_Kramers=self.degen_Kramers)
            # now find needed pairs:
            # as a dictionary {((ibm1,ibm2),(ibn1,ibn2)):(Em,En)}
            if self.tetra_occupation:
                # the band energies vary within the cells: the pairs where one of the bands may be occupied and the
                # other empty somewhere (the pairs of a group with itself do not contribute, as without the cells)
                Emin, Emax = data_K.simplexWeights.Emin[ik], data_K.simplexWeights.Emax[ik]
                ranges = {g: (Emin[g[0]:g[1]].min(), Emax[g[0]:g[1]].max()) for g in degen_groups}
                degen_group_pairs = [
                    (ibm, ibn, Em, En) for ibm, Em in degen_groups.items() for ibn, En in degen_groups.items()
                    if (ibm != ibn or self.tetra_occupation_same_group) and not self.self_pairs_only and
                    max(ranges[ibm][1], ranges[ibn][1]) >= self.EFmin and
                    min(ranges[ibm][0], ranges[ibn][0]) <= self.EFmax]
            elif self.self_pairs_only:
                degen_group_pairs = [
                    (ibm, ibm, Em, Em) for ibm, Em in degen_groups.items()
                    if self.nonzero(Em, Em)]
            else:
                degen_group_pairs = [
                    (ibm, ibn, Em, En) for ibm, Em in degen_groups.items() for ibn, En in degen_groups.items()
                    if self.nonzero(Em, En)]
            npair = len(degen_group_pairs)
            if npair == 0:
                continue

            matrix_elements = np.array(
                [formula.trace_ln(ik, np.arange(*pair[0]), np.arange(*pair[1])) for pair in degen_group_pairs])
            factor_Efermi = np.array([self.factor_Efermi(pair[2], pair[3]) for pair in degen_group_pairs])
            delta12 = None
            delta21 = None
            react12 = None
            react21 = None
            if self.tetra_occupation:
                # the weights include the occupation factors within the cells: [pair, Efermi, omega]
                group_pairs = [(pair[0], pair[1]) for pair in degen_group_pairs]
                weights = functools.partial(data_K.simplexWeights.dynamic_weights,
                                            ik=ik, pairs=group_pairs, omega=self.omega, efermi=self.Efermi)
            elif self.tetra_delta or self.tetra_reactive:
                # pairs with no occupation factor (e.g. a group with itself) do not contribute
                group_pairs = [(pair[0], pair[1]) if np.any(fE != 0) else ((0, 0), (0, 0))
                               for pair, fE in zip(degen_group_pairs, factor_Efermi)]
                weights = functools.partial(data_K.simplexWeights.dynamic_weights,
                                            ik=ik, pairs=group_pairs, omega=self.omega, efermi=None)
            if self.tetra_any:
                if self.use_tetra_delta_12:
                    delta12 = weights(type="delta", edges=self.omega_edges)
                if self.use_tetra_delta_21:
                    delta21 = weights(type="delta", edges=self.omega_edges, reverse=True)
                if self.tetra_reactive and self.use_tetra_reactive_12:
                    react12 = weights(type="reactive")
                if self.tetra_reactive and self.use_tetra_reactive_21:
                    react21 = weights(type="reactive", reverse=True)
            kwargs_list = []
            for ipair, pair in enumerate(degen_group_pairs):
                kwargs = dict(E1=pair[2], E2=pair[3])
                if delta12 is not None:
                    kwargs['tetra_delta_12'] = delta12[ipair]
                if delta21 is not None:
                    kwargs['tetra_delta_21'] = delta21[ipair]
                if react12 is not None:
                    kwargs['tetra_reactive_12'] = react12[ipair]
                if react21 is not None:
                    kwargs['tetra_reactive_21'] = react21[ipair]
                if self.tetra_occupation and self.use_tetra_occupation and not self.tetra_occupation_same_group:
                    kwargs['occupation'] = factor_Efermi[ipair]
                kwargs_list.append(kwargs)
            if self.tetra_occupation:
                # the factors include the occupations: [pair, Efermi, omega]
                factor_omega = np.array([self.factor_omega(**kwargs) for kwargs in kwargs_list])
                restot += cached_einsum("pfw,pc->wfc", factor_omega, matrix_elements.reshape(npair, -1)).reshape(
                    restot.shape)
            else:
                factor_omega = np.array([self.factor_omega(**kwargs) for kwargs in kwargs_list]).T  #
                restot += factor_omega @ (factor_Efermi[:, :, None] *
                                        matrix_elements.reshape(npair, -1)[:, None, :]).reshape(npair, -1)
        restot = restot.reshape(restot_shape).swapaxes(0, 1)  # swap the axes to get EF,omega,a,b,...
        restot *= self.constant_factor / (data_K.nk * data_K.cell_volume)
        try:
            transformTR = self.transformTR
        except AttributeError:
            transformTR = formula.transformTR
        try:
            transformInv = self.transformInv
        except AttributeError:
            transformInv = formula.transformInv

        try:
            component = self.component
        except AttributeError:
            component = formula.component if hasattr(formula, 'component') else None

        return EnergyResult(
            [self.Efermi, self.omega], restot,
            transformTR=transformTR, transformInv=transformInv,
            component=component,
            save_mode=self.save_mode
        )


###############################################
###############################################
###############################################
###############################################
####                                     ######
####        Implemented calculators      ######
####                                     ######
###############################################
###############################################
###############################################
###############################################


###############################
#              JDOS           #
###############################


class JDOS(DynamicCalculator):
    r"""Joint Density of States

    :math:`\rho(\omega) = \sum_{\mathbf{k}} \sum_{m,n} \delta(E_{m\mathbf{k}} - E_{n\mathbf{k}} - \omega) \times \left(f(E_{n\mathbf{k}}) - f(E_{m\mathbf{k}})\right)` 	
    """

    def __init__(self, **kwargs):
        from ..formula.dynamic import Formula_dyn_ident
        super().__init__(**kwargs)
        self.sigma = self.smr_fixed_width
        self.Formula = Formula_dyn_ident
        self.dtype = float

    use_tetra_delta_12 = True
    tetra_occupation_same_group = True  # no matrix elements

    def factor_omega(self, E1, E2, tetra_delta_12=None):
        if tetra_delta_12 is not None:
            return tetra_delta_12
        return self.smear(E1 - E2 - self.omega)

    def nonzero(self, E1, E2):
        if not super().nonzero(E1, E2):
            return False
        if self.tetra_delta:  # the energies at the corners may differ from E1, E2
            return True
        return self.omega.min() - self.max_smear_width < E1 - E2 < self.omega.max() + self.max_smear_width


################################
#    Optical Conductivity      #
################################


class OpticalConductivity(DynamicCalculator):

    use_tetra_delta_21 = True
    use_tetra_reactive_21 = True
    use_tetra_occupation = True  # the occupations are needed for the principal-value part, too

    def __init__(self, **kwargs):
        from ..formula.dynamic import Formula_OptCond
        super().__init__(**kwargs)
        self.Formula = Formula_OptCond
        self.constant_factor = factors.factor_opt

    def factor_omega(self, E1, E2,
                     tetra_delta_21=None,
                     tetra_reactive_21=None, occupation=None):
        delta_arg_12 = E2 - E1 - self.omega  # argument of delta function [iw, n, m]
        cfac = 1. / (delta_arg_12 - 1j * self.smr_fixed_width)
        if occupation is not None:  # with tetra_occupation, the parts from the tetrahedra include the occupations
            cfac = occupation[:, None] * cfac
        if tetra_delta_21 is not None:
            cfac.imag = np.pi * tetra_delta_21
        elif self.smr_type != 'Lorentzian':
            cfac.imag = np.pi * self.smear(delta_arg_12)
        if tetra_reactive_21 is not None:
            cfac.real = tetra_reactive_21
        return (E2 - E1) * cfac


class _PertOpticalConductivity(OpticalConductivity):

    def __init__(self,
                 component_pert=None,
                 transformTR=None,
                 transformInv=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.transformTR = transform_trans if transformTR is None else transformTR
        self.transformInv = transform_ident if transformInv is None else transformInv
        self.component_pert = parse_component(component_pert)

    def __call__(self, data_K):
        res = super().__call__(data_K)
        if self.component_pert is not None:
            res.component = (slice(None), slice(None), *self.component_pert)
        res.transformTR = self.transformTR
        res.transformInv = self.transformInv
        return res


class PertOpticalConductivity_fsea_A(_PertOpticalConductivity):
    ""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from ..formula.dynamic import Formula_OptCondPert
        self.Formula = Formula_OptCondPert



class PertOpticalConductivity_fsea_E(_PertOpticalConductivity):
    ""

    use_tetra_delta_12 = False
    use_tetra_reactive_12 = False
    use_tetra_occupation = False  # the occupations are needed for the principal-value part, too


    def __init__(self, **kwargs):
        from ..formula.dynamic import Formula_OptCond_dH
        super().__init__(**kwargs)
        self.Formula = Formula_OptCond_dH
        self.constant_factor = factors.factor_opt

    def factor_omega(self, E1, E2):
        delta_arg_12 = E2 - E1 - self.omega  # argument of delta function [iw, n, m]
        cfac = 1. / (delta_arg_12 - 1j * self.smr_fixed_width)
        return -cfac * (1 - cfac * (E2 - E1))



class PertOpticalConductivity_fsurf1(_PertOpticalConductivity):

    use_tetra_delta_12 = False
    use_tetra_reactive_12 = False
    use_tetra_occupation = False  # the occupations are needed for the principal-value part, too

    def __init__(self, **kwargs):
        from ..formula.dynamic import Formula_OptCond_dHleft
        super().__init__(**kwargs)
        self.Formula = Formula_OptCond_dHleft
        self.constant_factor = factors.factor_opt

    def factor_Efermi(self, E1, E2):
        # df/dE at E1, written so that it does not overflow far from the Fermi level
        f = self.FermiDirac(E1)
        return f * (1 - f) / self.kBT

    def nonzero(self, E1, E2):
        return self.eocc1max <= E1 <= self.eocc0min



class PertOpticalConductivity_fsurf2(PertOpticalConductivity_fsurf1):

    def __init__(self, **kwargs):
        from ..formula.dynamic import Formula_OptCond_dHright
        super().__init__(**kwargs)
        self.Formula = Formula_OptCond_dHright

    def factor_Efermi(self, E1, E2):
        return -super().factor_Efermi(E2, E1)  # the derivative at E2, with a minus sign

    def nonzero(self, E1, E2):
        return self.eocc1max <= E2 <= self.eocc0min


class PertOpticalConductivity_fsurf(MultitermCalculator):
    ""

    def __init__(self,
                 component_pert=None,
                 transformTR=None,
                 transformInv=None,
                 **kwargs):
        super().__init__(**kwargs)
        kwargs1 = dict(component_pert=component_pert, transformTR=transformTR, transformInv=transformInv, **kwargs)
        self.terms = [PertOpticalConductivity_fsurf1(**kwargs1),
                      PertOpticalConductivity_fsurf2(**kwargs1)]


class PertOpticalConductivity(MultitermCalculator):
    """Perturbed optical conductivity, with the perturbation in the Fermi sea (A and E terms) and at the Fermi surface (fsurf term)."""

    def __init__(self,
                 component_pert=None,
                 transformTR=None,
                 transformInv=None,
                 **kwargs):
        super().__init__(**kwargs)
        kwargs1 = dict(component_pert=component_pert, transformTR=transformTR, transformInv=transformInv, **kwargs)
        self.terms = [PertOpticalConductivity_fsea_A(**kwargs1),
                      PertOpticalConductivity_fsea_E(**kwargs1),
                      PertOpticalConductivity_fsurf(**kwargs1)]

###############################
#          SHC                #
###############################



class SHC(DynamicCalculator):
    r"""Spin Hall conductivity at finite frequency (:math:`S/m`), from the interband terms of the spin current and
    the Berry connection. It is symmetrized as a quantity even under time reversal.

    Without time-reversal symmetry, the intraband (relaxation-time) term is not included. Its static limit is given
    by :class:`~wannierberri.calculators.static.SpinOhmic_FermiSurf`.

    ``component`` optionally selects a single Cartesian component (current, electric field, spin) as a 3-letter
    string (e.g. ``"xyz"``) or three 0-based integers in ``{0, 1, 2}``. By default, component selection requires
    ``use_irred_kpt=False`` and ``symmetrize=False``; for a symmetrized component in general, compute the full
    tensor and slice it afterward. Pass ``symmetrize_as_scalar=True`` to override this guard explicitly
    (with a warning) when you know the selected component is invariant under the crystal point group.
    """

    use_tetra_delta_12 = True
    use_tetra_reactive_12 = True
    use_tetra_occupation = True  # the occupations are needed for the principal-value part, too

    def __init__(self, SHC_type="ryoo",
                 shc_abc=None, **kwargs):
        from ..formula.dynamic import Formula_SHC
        if shc_abc is not None:
            raise ValueError(
                "shc_abc has been removed because it used 1-based indexing; "
                "use 0-based component=... (e.g. 'xyz' or (0, 1, 2)) instead; "
                f"got shc_abc={shc_abc!r}"
            )
        super().__init__(**kwargs)
        self.kwargs_formula.update(dict(SHC_type=SHC_type))
        self.Formula = Formula_SHC
        self.constant_factor = factors.factor_shc

    def factor_omega(self, E1, E2, tetra_delta_12=None,
                     tetra_reactive_12=None, occupation=None):
        delta_arg_12 = E1 - E2 - self.omega  # argument of delta function [iw, n, m]
        cfac = 1. / (delta_arg_12 - 1j * self.smr_fixed_width)
        if occupation is not None:  # with tetra_occupation, the parts from the tetrahedra include the occupations
            cfac = occupation[:, None] * cfac
        if tetra_delta_12 is not None:
            cfac.imag = np.pi * tetra_delta_12
        elif self.smr_type != 'Lorentzian':
            cfac.imag = np.pi * self.smear(delta_arg_12)
        if tetra_reactive_12 is not None:
            cfac.real = tetra_reactive_12
        return cfac / 2


# ===============
#  Shift current
# ===============


class ShiftCurrent(DynamicCalculator):

    use_tetra_delta_12 = True
    use_tetra_delta_21 = True

    def __init__(self, sc_eta, **kwargs):
        super().__init__(dtype=float, **kwargs)
        self.kwargs_formula.update(dict(sc_eta=sc_eta))
        from ..formula.dynamic import ShiftCurrentFormula
        self.Formula = ShiftCurrentFormula
        self.constant_factor = factors.factor_shift_current

    def factor_omega(self, E1, E2, tetra_delta_12=None, tetra_delta_21=None):
        if tetra_delta_12 is not None and tetra_delta_21 is not None:
            return tetra_delta_12 + tetra_delta_21
        delta_arg_12 = E1 - E2 - self.omega  # argument of delta function [iw, n, m]
        delta_arg_21 = E2 - E1 - self.omega
        return self.smear(delta_arg_12) + self.smear(delta_arg_21)


# ===================
#  Injection current
# ===================


class InjectionCurrent(DynamicCalculator):

    use_tetra_delta_12 = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from ..formula.dynamic import InjectionCurrentFormula
        self.Formula = InjectionCurrentFormula
        self.constant_factor = factors.factor_injection_current

    def factor_omega(self, E1, E2, tetra_delta_12=None):
        if tetra_delta_12 is not None:
            return tetra_delta_12
        delta_arg_12 = E1 - E2 - self.omega  # argument of delta function [iw, n, m]
        return self.smear(delta_arg_12)
