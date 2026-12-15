import os
import subprocess
import sys
import numpy as np
import wannierberri as wberri


_BLOCK_NUMBA_PRELUDE = """
import sys

class _BlockNumba:
    def find_spec(self, fullname, path, target=None):
        if fullname == "numba" or fullname.startswith("numba."):
            raise ModuleNotFoundError("numba blocked for test", name="numba")

sys.meta_path.insert(0, _BlockNumba())
"""


def _run_without_numba(code, tmp_path):
    env = os.environ.copy()
    repo_root = os.path.dirname(os.path.dirname(wberri.__file__))
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", _BLOCK_NUMBA_PRELUDE + "\n" + code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return proc


def test_import_and_hermitize_without_numba(tmp_path):
    code = """
import numpy as np
import wannierberri as wb
from wannierberri.utility import hermitize, njit, numba

assert numba is None

@njit
def f_bare(x):
    return x + 1

@njit()
def f_empty(x):
    return x + 2

@njit(cache=False)
def f_kwargs(x):
    return x + 3

@njit("float64(float64)")
def f_sig(x):
    return x + 4

assert f_bare(1) == 2
assert f_empty(1) == 3
assert f_kwargs(1) == 4
assert f_sig(1) == 5

rng = np.random.default_rng(0)
M = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
H = hermitize(M, 1, 2)
expected = 0.5 * (M + np.swapaxes(M, 1, 2).conj())
assert np.allclose(H, expected)
"""
    _run_without_numba(code, tmp_path)


def test_simplex_fallback_without_numba(tmp_path):
    from wannierberri.grid.simplex import weights_simplex_unsorted

    e = np.array([0.0, 1.0, 2.0, 3.0])
    ef = np.linspace(-0.5, 3.5, 17)
    ref = weights_simplex_unsorted(ef, e, 0)

    code = f"""
import logging
import numpy as np

records = []
class _Capture(logging.Handler):
    def emit(self, record):
        records.append(record.getMessage())

logging.getLogger("wannierberri.grid.simplex").addHandler(_Capture())

from wannierberri.grid.simplex import weights_simplex_unsorted

assert any("numba is not installed" in msg for msg in records), records

e = np.array([0.0, 1.0, 2.0, 3.0])
ef = np.linspace(-0.5, 3.5, 17)
got = weights_simplex_unsorted(ef, e, 0)
ref = np.array({ref.tolist()!r})
assert np.allclose(got, ref, atol=1e-14, rtol=0)
"""
    _run_without_numba(code, tmp_path)
