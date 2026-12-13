"""test auxilary functions"""

import numpy as np
from pytest import approx
import pytest
from wannierberri.formula.covariant import _spin_velocity_einsum_opt
from wannierberri.utility import vectorize, arr_to_string, normalize_type
from wannierberri.cached_einsum import cached_einsum, optimized_einsum_dict
from wannierberri.symmetry.sawf import SymmetrizerSAWF
from .common import ROOT_DIR
import os



def test_spin_velocity_einsum_opt():

    nw = 5
    nk = 6
    for i in range(10):
        A = np.random.random((nk, nw, nw, 3))
        B = np.random.random((nk, nw, nw, 3))
        C = np.random.random((nk, nw, nw, 3, 3))
        C1 = np.copy(C)
        _spin_velocity_einsum_opt(C, A, B)
        # Optimized version of C += np.einsum('knls,klma->knmas', A, B). Used in shc_B_H.
        C1 += cached_einsum('knls,klma->knmas', A, B)
        assert C1 == approx(C)


def test_vectorized_eigh():
    nw = 5
    nk = 6
    for i in range(10):
        H = np.random.random((nk, nw, nw)) + 1j * np.random.random((nk, nw, nw))
        H = H + H.transpose(0, 2, 1).conj()
        EV = vectorize(np.linalg.eigh, H)
        for h, ev in zip(H, EV):
            e1, v1 = ev
            e2, v2 = np.linalg.eigh(h)
            assert e1 == approx(e2)


def test_vectorized_matrix_prod():
    nw = 5
    nk = 6
    for i in range(10):
        A = np.random.random((nk, nw, nw)) + 1j * np.random.random((nk, nw, nw))
        B = np.random.random((nk, nw, nw)) + 1j * np.random.random((nk, nw, nw))
        C = vectorize(np.dot, A, B)
        for a, b, c in zip(A, B, C):
            c1 = np.dot(a, b)
            assert c == approx(c1)


@pytest.mark.parametrize("fmt", ["{:8.4f}", "8.4f"])
def test_arr_to_string(fmt):
    a = np.array([[1.123456789, 2.123456789], [3.123456789, 4.123456789]])
    s = arr_to_string(a, fmt=fmt)
    expected = "  1.1235   2.1235 \n  3.1235   4.1235 "
    assert s == expected, f"Got: \n{s}, expected: \n{expected}"


def test_normalize_type():
    for val, ref in (
        (np.array(5), 5),
        (np.array(5.0), 5.0),
        (np.array("test"), "test"),
        ({"a": np.array(1), "b": np.array(2)}, {"a": 1, "b": 2}),
        ({"a": np.array(1), "b": {"c": np.array(2)}}, {"a": 1, "b": {"c": 2}}),
    ):
        normalized = normalize_type(val)
        assert normalized == ref
        assert type(normalized) == type(ref)
        if isinstance(normalized, dict):
            for k in normalized:
                assert type(normalized[k]) == type(ref[k])
    sawf_path = os.path.join(ROOT_DIR, "data", "diamond", "diamond.sawf.npz")
    symm = SymmetrizerSAWF.from_npz(sawf_path)
    assert isinstance(symm.spacegroup.number, int)
    assert isinstance(symm.spacegroup.number_str, str)


@pytest.mark.parametrize("use_dot", [True, False])
@pytest.mark.parametrize("subscripts", optimized_einsum_dict.keys())
def test_cached_einsum(use_dot, subscripts):

    nw = 10
    nk = 10
    subs = subscripts.split("->")[0].split(",")
    key_to_dim = lambda c: nw if c in "nlmij" else nk if c == "k" else 3
    dims = [[key_to_dim(c) for c in s] for s in subs]
    for _ in range(4):
        Arrays = [np.random.random(d) for d in dims]
        C1 = cached_einsum(subscripts, *Arrays, use_dot=use_dot)
        C2 = np.einsum(subscripts, *Arrays)
        assert C1 == approx(C2)
