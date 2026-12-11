
import opt_einsum as oe
import numba
import datetime
from collections.abc import Iterable
import os
from functools import lru_cache
import shutil
import numpy as np
import logging
logger = logging.getLogger(__name__)



# Global cache to store einsum paths
# EINSUM_PATH_CACHE = {}



NUMBA_CACHE = True   # flip to False in one place


def njit(*args, **kwargs):
    kwargs.setdefault("cache", NUMBA_CACHE)
    if len(args) == 1 and callable(args[0]):  # bare @njit
        return numba.njit(**kwargs)(args[0])
    return numba.njit(*args, **kwargs)        # @njit(...) or @njit("sig", ...)



EINSUM_CACHE = {}
NAIVE_COST_THRESHOLD = 1e5   # tune on your machine


def cached_einsum(subscripts, *operands, optimize='greedy', **kwargs):
    shapes = tuple(op.shape for op in operands)
    key = (subscripts, shapes, optimize)
    fn = EINSUM_CACHE.get(key)
    if fn is None:
        _, info = oe.contract_path(subscripts, *shapes, shapes=True, optimize=optimize)
        if info.naive_cost < NAIVE_COST_THRESHOLD:
            logger.debug("Using np.einsum for %s with shapes %s (naive cost %s)", subscripts, shapes, info.naive_cost)
            fn = lambda *ops, **kw: np.einsum(subscripts, *ops, **kw)
        else:
            logger.debug("Using opt_einsum for %s with shapes %s (naive cost %s)", subscripts, shapes, info.naive_cost)
            fn = oe.contract_expression(subscripts, *shapes, optimize=optimize)
        EINSUM_CACHE[key] = fn
    return fn(*operands, **kwargs)


def time_now_iso():
    return datetime.datetime.now().isoformat()


pauli_x = [[0, 1], [1, 0]]
pauli_y = [[0, -1j], [1j, 0]]
pauli_z = [[1, 0], [0, -1]]
pauli_xyz = np.array([pauli_x, pauli_y, pauli_z]).transpose((1, 2, 0))


alpha_A = np.array([1, 2, 0])
beta_A = np.array([2, 0, 1])
delta_f = np.eye(3)


def conjugate_basis(basis):
    return 2 * np.pi * np.linalg.inv(basis).T


def real_recip_lattice(real_lattice=None, recip_lattice=None):
    if recip_lattice is None:
        if real_lattice is None:
            logger.warning("usually need to provide either with real or reciprocal lattice."
                          "If you only want to generate a random symmetric tensor - that it fine")
            return None, None
        else:
            recip_lattice = conjugate_basis(real_lattice)
    else:
        if real_lattice is not None:
            assert np.linalg.norm(
                np.array(real_lattice).dot(recip_lattice.T) / (2 * np.pi) -
                np.eye(3)) <= 1e-8, "real and reciprocal lattice do not match"
        else:
            real_lattice = conjugate_basis(recip_lattice)
    return np.array(real_lattice), np.array(recip_lattice)


def clear_cached(obj, properties=None):
    if properties is None:
        properties = []
    elif isinstance(properties, str):
        properties = [properties, ]
    assert type(properties) in (list, tuple), f"properties should be list or tuple, got {type(properties)}"
    for attr in properties:
        if attr in obj.__dict__:
            del obj.__dict__[attr]


def str2bool(v):
    v1 = v.strip().lower()
    if v1 in ("f", "false", ".false."):
        return False
    elif v1 in ("t", "true", ".true."):
        return True
    else:
        raise ValueError(f"unrecognized value of bool parameter :`{v}`")




@lru_cache()
def get_head(n):
    if n <= 0:
        return ['  ']
    else:
        return [a + b for a in 'xyz' for b in get_head(n - 1)]


def iterate_nd(size, pm=False, start=None):
    a = -size[0] if pm else (0 if start is None else start[0])
    b = size[0] + 1 if pm else (size[0] if start is None else start[0] + size[0])
    if len(size) == 1:
        return np.array([(i,) for i in range(a, b)])
    else:
        return np.array([(i,) + tuple(j) for i in range(a, b) for j in iterate_nd(size[1:], pm=pm, start=(start[1:]  if start is not None else None))])



def iterate3dpm(size):
    assert len(size) == 3
    return iterate_nd(size, pm=True)



def find_degen(arr, degen_thresh):
    """ finds shells of 'almost same' values in array arr, and returns a list o[(b1,b2),...]"""
    A = np.where(arr[1:] - arr[:-1] > degen_thresh)[0] + 1
    A = [0, ] + list(A) + [len(arr)]
    return [(ib1, ib2) for ib1, ib2 in zip(A, A[1:])]


# def get_angle(sina, cosa):
#     """Get angle in radian from sin and cos."""
#     if abs(cosa) > 1.0:
#         cosa = np.round(cosa, decimals=1)
#     alpha = np.arccos(cosa)
#     if sina < 0.0:
#         alpha = 2.0 * np.pi - alpha
#     return alpha


def angle_vectors(vec1, vec2):
    cos = np.dot(vec1, vec2) / np.linalg.norm(vec1) / np.linalg.norm(vec2)
    return np.arccos(cos)


def angle_vectors_deg(vec1, vec2):
    angle = angle_vectors(vec1, vec2)
    return int(round(angle / np.pi * 180))


# smearing functions
def Lorentzian(x, width):
    return 1.0 / (np.pi * width) * width ** 2 / (x ** 2 + width ** 2)


def Gaussian(x, width, adpt_smr):
    """
    Compute 1 / (np.sqrt(pi) * width) * exp(-(x / width) ** 2)
    If the exponent is less than -200, return 0.
    An unoptimized version is the following.
        def Gaussian(x, width, adpt_smr):
            return 1 / (np.sqrt(pi) * width) * np.exp(-np.minimum(200.0, (x / width) ** 2))
    """
    inds = abs(x) < width * np.sqrt(200.0)
    output = np.zeros(x.shape, dtype=float)
    if adpt_smr:
        # width is array
        width_tile = np.tile(width, (x.shape[0], 1, 1))
        output[inds] = 1.0 / (np.sqrt(np.pi) * width_tile[inds]) * np.exp(-(x[inds] / width_tile[inds]) ** 2)
    else:
        # width is number
        output[inds] = 1.0 / (np.sqrt(np.pi) * width) * np.exp(-(x[inds] / width) ** 2)
    return output


# auxillary function"
def FermiDirac(E, mu, kBT):
    """here E is a number, mu is an array"""
    if kBT == 0:
        return 1.0 * (E <= mu)
    else:
        res = np.zeros(mu.shape, dtype=float)
        res[mu > E + 30 * kBT] = 1.0
        res[mu < E - 30 * kBT] = 0.0
        sel = abs(mu - E) <= 30 * kBT
        res[sel] = 1.0 / (np.exp((E - mu[sel]) / kBT) + 1)
        return res


def one2three(nk):
    if nk is None:
        return None
    elif isinstance(nk, Iterable):
        assert len(nk) == 3
    else:
        nk = (nk,) * 3
    assert np.all([isinstance(n, (int, np.integer)) and n > 0 for n in nk])
    return np.array(nk)


def remove_file(filename):
    if filename is not None and os.path.exists(filename):
        os.remove(filename)


def remove_dir(dirname):
    if os.path.isdir(dirname):
        shutil.rmtree(dirname)


def vectorize(func, *args, kwargs={}, sum=False, to_array=False):
    """decorator to vectorize the function over the positional arguments

    TODO : make parallel

    Parameters
    ----------
    func : function
        the function to vectorize over all the arguments
    args : list
        list of arguments
    kwargs : dict
        keyword arguments
    to_array : bool
        if True, return the result as numpy array, otherwise as list
    sum : bool
        if True, sum the results (after transforming to numpy array, if to_array is True)

    Returns
    -------
    list or np.array
        list of results of the function applied to all the arguments
    """
    l = [len(a) for a in args]
    assert all([_ == l[0] for _ in l]), f"length of all arguments should be the same, got {l}"
    lst = [func(*a, **kwargs) for a in zip(*args)]
    if to_array:
        lst = np.array(lst)
    if sum:
        lst = sum(lst)
    return lst


def get_max_eig(matrix, nvec):
    """ return the nvec column-eigenvectors of matrix with maximal eigenvalues.

    Parameters
    ----------
    matrix : numpy.ndarray(n,n)
        list of matrices
    nvec : int
        number of eigenvectors to return
    nBfree : int
        number of free bands

    Returns
    -------
    numpy.ndarray(n,nvec)
        eigenvectors
    """
    if nvec == 0:
        return np.zeros((matrix.shape[0], 0), dtype=complex)
    # assert matrix.shape[0] == matrix.shape[1]
    # assert matrix.shape[0] >= nvec, f"nvec={nvec}, matrix.shape={matrix.shape}"
    e, v = np.linalg.eigh(matrix)
    # n = matrix.shape[0]
    return v[:, -nvec:]
    # return v[:, np.argsort(e)[nBfree - nvec:nBfree]]


def orthogonalize(u):
    """
    Orthogonalizes the matrix u using Singular Value Decomposition (SVD).

    Parameters
    ----------
    u : np.ndarray(dtype=complex, shape = (nBfree,nWfree,))
        The input matrix to be orthogonalized.

    Returns
    -------
    u : np.ndarray(dtype=complex, shape = (nBfree,nWfree,))
        The orthogonalized matrix.
    """
    try:
        U, _, VT = np.linalg.svd(u, full_matrices=False)
        return U @ VT
    except np.linalg.LinAlgError as e:
        logger.warning("SVD failed with error '%s', using non-orthogonalized matrix", e)
        return u


def select_window_degen(E, thresh=1e-2, win_min=np.inf, win_max=-np.inf,
                        include_degen=False,
                        return_indices=False):
    """define the indices of the bands inside the window, making sure that degenerate bands were not split


    Parameters
    ----------
    E : numpy.ndarray(nb, dtype=float)
        the energies of the bands (sorted ascending)
    thresh : float
        the threshold for the degeneracy
    include_degen : bool
        if True, the degenerate bands are included in the window

    Returns
    -------
    numpy.ndarray(bool)
        the boolean array of the frozen bands  (True for frozen)
    """
    NB = len(E)
    inside = (E <= win_max) & (E >= win_min)
    ind = list(np.where(inside)[0])
    if len(ind) == 0:
        if return_indices:
            return []
        else:
            return np.zeros(E.shape, dtype=bool)

    # The upper bound
    for i in range(ind[-1], NB - 1):
        if E[i + 1] - E[i] < thresh:
            if include_degen:
                inside[i + 1] = True
            else:
                inside[i] = False
                break
        else:
            break

    # The lower bound
    for i in range(ind[0], 0, -1):
        if E[i] - E[i - 1] < thresh:
            if include_degen:
                inside[i - 1] = True
            else:
                inside[i] = False
                break
        else:
            break
    if return_indices:
        return list(np.where(inside)[0])
    else:
        return inside


def arr_to_string(arr, fmt="{:+9.6f}"):
    string = ""
    if "{" not in fmt and "}" not in fmt:
        fmt = "{:" + fmt + "}"
    for i, line in enumerate(arr):
        for a in line:
            if isinstance(a, complex):
                string += fmt.format(a.real) + fmt.format(a.imag) + "j "
            else:
                string += fmt.format(a)
            string += " "
        if i < len(arr) - 1:
            string += "\n"
    return string


def group_numbers(lst, precision):
    """
    Group numbers that are equal up to a given precision.

    Parameters
    ----------
    lst : list of float
        List of numbers to group.
    precision : float
        Precision for grouping.

    Returns
    -------
    list of float
        numbers that are set to an average value within each group.
    """
    lst = np.array(lst)
    srt = np.argsort(lst)
    lst_sorted = lst[srt]
    groups = []
    groups_ind = []
    current_group = [lst_sorted[0]]
    current_group_ind = [srt[0]]
    for ind, num in zip(srt[1:], lst_sorted[1:]):
        if abs(num - current_group[-1]) < precision:
            current_group.append(num)
            current_group_ind.append(ind)
        else:
            groups.append(current_group)
            groups_ind.append(current_group_ind)
            current_group = [num]
            current_group_ind = [ind]
    groups.append(current_group)
    groups_ind.append(current_group_ind)

    lst_out = np.zeros(len(lst), dtype=float)
    for group_ind, group_num in zip(groups_ind, groups):
        avg_num = np.mean(group_num)
        lst_out[group_ind] = avg_num
    return lst_out


def weight_select_bands(ib1, ib2, select_bands=None):
    """return the weight of the bands in the range [ib1, ib2)"""
    if select_bands is None:
        return 1.0
    else:
        return np.sum((select_bands >= ib1) * (select_bands < ib2)) / (ib2 - ib1)


def normalize_type(obj, recursive=True):
    """convert a scalar-like object with np.ndarray type (typically from a file created with np.savez) to a Python scalar"""
    if isinstance(obj, np.ndarray) and obj.ndim == 0:
        return obj.item()
    if recursive and isinstance(obj, dict):
        return {k: normalize_type(v, recursive=True) for k, v in obj.items()}
    return obj


def get_alat_espresso(seedname_pw):
    """
    get the lattice parameter in angstrom from the pwscf input file

    Parameters
    ----------
    seedname_pw : str
        the seedname of the pwscf input file (including relative/absolute path, but not including the extension)

    Returns
    -------
    alat_angstrom : float
        the lattice parameter in angstrom
    """
    from irrep.parsers.espresso import ParserEspresso
    parser = ParserEspresso(prefix=seedname_pw)
    from scipy import constants
    bohr_angstrom = constants.physical_constants['Bohr radius'][0] / constants.angstrom
    _Lattice, _positions, _typat, alat_bohr = parser.parse_lattice()
    alat_angstrom = alat_bohr * bohr_angstrom
    return alat_angstrom


def savez(file, *val, compressed=True, **arrays):
    return (np.savez_compressed if compressed else np.savez)(file, *val, **arrays)


@njit
def hermitize(M, axis1=-2, axis2=-1):
    return (M + np.swapaxes(M, axis1, axis2).conj()) * 0.5


def hermitize1032(M):
    return (M + np.swapaxes(np.swapaxes(M.conj(), 0, 1), 3, 2)) * 0.5



def get_fermi_level(Efermi, cumdos, number_of_electrons):
    if np.all(cumdos > number_of_electrons):
        raise ValueError("The whole Fermi level range is above the number of electrons. Please, calculate a larger energy range.")
    if np.all(cumdos < number_of_electrons):
        raise ValueError("The whole Fermi level range is below the number of electrons. Please, calculate a larger energy range.")
    fermi_level = np.interp(number_of_electrons, cumdos, Efermi)
    return fermi_level


def get_total_energy(Efermi, cumdos, total_energy_ef, number_of_electrons):
    fermi_level = get_fermi_level(Efermi, cumdos, number_of_electrons)
    return np.interp(fermi_level, Efermi, total_energy_ef)
