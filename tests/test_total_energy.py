import contextlib
import io
import os
import copy
import numpy as np


from .common_systems import Efermi_Haldane
import tempfile
from wannierberri import run, Grid
from wannierberri.calculators.static import TotalEnergy, CumDOS
from wannierberri.utility import get_total_energy


def test_total_energy(system_Haldane_PythTB):
    system = system_Haldane_PythTB
    Efermi = Efermi_Haldane
    calculators = {"total_energy": TotalEnergy(Efermi=Efermi), "cumdos": CumDOS(Efermi=Efermi)}
    grid = Grid(system=system, NK=(12, 12, 1), NKFFT=(12, 12, 1))
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        result = run(system, grid=grid, calculators=calculators, fout_name=os.path.join(tmp, "x"))
    system2 = copy.deepcopy(system)
    U = Efermi[2] - Efermi[0]
    system2.set_R_mat("Ham", np.eye(system.num_wann, dtype=complex) * U, R=(0, 0, 0), add=True)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        result2 = run(system2, grid=grid, calculators=calculators, fout_name=os.path.join(tmp, "x"))
    for nelec in 0.7, 1, 1.3:
        E1 = get_total_energy(Efermi, cumdos=result.results["cumdos"].data,
                              total_energy_ef=result.results["total_energy"].data, number_of_electrons=nelec)
        E2 = get_total_energy(Efermi, cumdos=result2.results["cumdos"].data,
                              total_energy_ef=result2.results["total_energy"].data, number_of_electrons=nelec)

        assert np.isclose(E1 + U * nelec, E2, rtol=1e-5, atol=1e-5), f"Total energy mismatch: {E1 + U * nelec} vs {E2} for nelec={nelec}, difference={E1 + U * nelec - E2} (E1={E1}, E2={E2}, U={U})"
