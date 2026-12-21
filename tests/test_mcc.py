"""Tests of the PIC-MCC (electrostatic_mcc) solver.  Run with pytest or `python tests/test_mcc.py`."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from picstudio import constants as C  # noqa: E402
from picstudio.core.simulation import Simulation  # noqa: E402
from picstudio.mcc import BUILTIN_GASES, GasData, gas_dir  # noqa: E402
from picstudio.model import model as M  # noqa: E402
from picstudio.model.model import new_model  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..", "examples")


def _box(geom, solver="electrostatic_mcc"):
    m = new_model(geom, solver, "mcc test")
    m["domain"].update(z_min="0", z_max="1e-2", nz="8")
    if geom != "1D-Z":
        m["domain"].update(y_min="0", y_max="1e-2", ny="8")
    for s in ("z_min", "z_max", "y_min", "y_max"):
        m["boundaries"][s].update(field="conductor", voltage="0", particles="reflect")
    if geom == "2D-RZ":
        m["boundaries"]["y_min"].update(field="axis")
    m["objects"] = [{"name": "gas", "shape": "rectangle", "material": "vacuum", "z0": "0", "z1": "1e-2",
                     "y0": "0", "y1": "1e-2"}]
    m["species"] = [{"name": "electrons", "preset": "electron"}, {"name": "Ar+", "preset": "Ar+"}]
    m["simulation"].update(relativistic=False, dt="1e-11", n_steps="20", mcc_gas="Ar", mcc_pressure="1",
                           mcc_pressure_unit="Torr", mcc_electron_species="electrons", mcc_ion_species="Ar+")
    m["diagnostics"].update(history_every="1000", field_every="1000000", particle_every="1000000")
    v0 = np.sqrt(2 * 100.0 * C.e / C.me)
    m["loaders"] = [dict(name="e", species="electrons", z0="0", z1="1e-2", y0="0", y1="1e-2", density="1e6",
                         ppc="50", temperature="0", drift=[str(v0), "0", "0"])]
    return m


def test_gas_tables():
    for g in BUILTIN_GASES:
        d = GasData(gas_dir(g))
        assert d.E_iz > 10 and d.M > 3 * C.amu
        assert np.all(d.ela >= 0) and np.all(d.iz >= 0) and d.has_ions
        assert d.sigma("ionization", 0.5 * d.E_iz) == 0.0
        assert d.sigma("ionization", 100.0) > 1e-21
        assert d.sigma("elastic", 10.0) > 1e-21


def test_gas_library_discovery():
    import shutil
    import tempfile
    from picstudio.mcc import available_gases, check_gas_folder
    from picstudio.mcc import gas as G
    assert list(available_gases())[:4] == list(BUILTIN_GASES)
    lib = tempfile.mkdtemp()
    old = os.environ.get(G.GAS_PATH_ENV)
    try:
        shutil.copytree(gas_dir("Ar"), os.path.join(lib, "MyGas"))
        shutil.copytree(gas_dir("He"), os.path.join(lib, "Ar"))      # cannot shadow a built-in gas
        os.makedirs(os.path.join(lib, "broken"))
        shutil.copy(os.path.join(gas_dir("Ar"), "gas.json"), os.path.join(lib, "broken"))
        os.environ[G.GAS_PATH_ENV] = lib
        gases = available_gases()
        assert gases["MyGas"] == os.path.join(os.path.abspath(lib), "MyGas")
        assert gases["Ar"] == os.path.join(G.GAS_ROOT, "Ar")
        assert "broken" not in gases
        assert gas_dir("MyGas") == gases["MyGas"] and check_gas_folder(gases["MyGas"]) == []
        assert any("electron_scattering.dat" in p for p in check_gas_folder(os.path.join(lib, "broken")))
    finally:
        if old is None:
            os.environ.pop(G.GAS_PATH_ENV, None)
        else:
            os.environ[G.GAS_PATH_ENV] = old
        shutil.rmtree(lib)


def test_solver_choice_and_validation():
    from picstudio.model import schema as S
    assert S.SOLVERS == ("electrostatic", "electrostatic_mcc", "electromagnetic")
    m = _box("1D-Z")
    assert not [x for lvl, x in M.validate(m) if lvl == "error"]
    m["simulation"]["mcc_ion_species"] = "nope"
    assert any("nope" in x for lvl, x in M.validate(m) if lvl == "error")


def test_collisions_all_geometries():
    for geom in ("1D-Z", "2D-ZY", "2D-RZ"):
        sim = Simulation(_box(geom), write_output=False, log=lambda s: None)
        e, ion = sim.sp_by_name["electrons"], sim.sp_by_name["Ar+"]
        n0 = e.n
        for _ in range(20):
            sim.step()
        s = sim.mcc.summary()["macro_events"]
        assert s["elastic"] > 0 and s["excitation"] > 0 and s["ionization"] > 0
        assert e.n - n0 == ion.n == s["ionization"]
        assert np.all(np.isfinite(e.u0)) and np.all(np.isfinite(ion.u0))


def test_es_unchanged_without_colliders():
    """electrostatic_mcc with no colliding species reproduces electrostatic bit for bit."""
    out = []
    for solver in ("electrostatic", "electrostatic_mcc"):
        m = _box("2D-ZY", solver)
        m["simulation"].update(mcc_electron_species="", mcc_ion_species="")
        m["boundaries"]["z_max"]["voltage"] = "50"
        m["loaders"][0]["density"] = "1e12"
        sim = Simulation(m, write_output=False, log=lambda s: None)
        for _ in range(20):
            sim.step()
        sp = sim.sp_by_name["electrons"]
        out.append(np.concatenate([sp.z, sp.y, sp.u0, sp.u1, sp.u2, sim.phi.ravel()]))
    assert np.array_equal(out[0], out[1])


def test_examples_validate():
    for f in ("gas_diode_mcc_1d", "crossed_field_gas_diode_mcc_1d", "crossed_field_gas_diode_mcc_zy", "gas_diode_mcc_zy", "gas_diode_mcc_rz",
              "ccp_helium_turner_1d"):
        m = M.load(os.path.join(EXAMPLES, f + ".pic.json"))
        assert not [x for lvl, x in M.validate(m) if lvl == "error"], f


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
