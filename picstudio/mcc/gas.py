"""Background-gas cross sections for the Monte Carlo collision (MCC) module.

Every gas lives in a folder with WarpX-style two-column tables (energy in eV, cross section in m^2)
and a ``gas.json`` that gives the neutral mass, the ionization threshold and the excitation channels
with their energy losses:

    electron_scattering.dat   electron-neutral elastic momentum transfer (isotropic scattering)
    excitation_<k>.dat        excitation channels; the energy loss of each is listed in gas.json
    ionization.dat            total ionization (energy loss = E_iz)
    ion_scattering.dat        ion-neutral isotropic scattering, centre-of-mass energy
    ion_back_scatter.dat      ion-neutral backscattering (charge exchange), centre-of-mass energy

Ar and He are from github.com/BLAST-WarpX/warpx-data (MCC_cross_sections/Ar, /He).  Ne and N2 were converted
from LXCat (Biagi-v7.1 and IST-Lisbon) and from the ion-neutral data of Piscitelli et al. (2003)
and Phelps (1991) with the scripts in ``gases/tools``.  See ``gases/README.md``.

The tables are resampled on a logarithmic energy grid so that look-ups inside the Numba kernels
are O(1) and accurate both near thresholds (~0.01 eV spacing at 15 eV) and in the keV range.
"""
from __future__ import annotations

import json
import os

import numpy as np

AMU = 1.66053906660e-27
GAS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gases")
BUILTIN_GASES = ("Ar", "He", "Ne", "N2")
# Extra gas libraries, searched after the built-in folder: every sub-folder that holds a gas.json
# appears in the background-gas list under its folder name.
USER_GAS_ROOT = os.path.join(os.path.expanduser("~"), ".vexpace", "gases")
GAS_PATH_ENV = "VEXPACE_GAS_PATH"          # more libraries, separated by os.pathsep
REQUIRED_FILES = ("gas.json", "electron_scattering.dat", "ionization.dat")
ION_FILES = ("ion_scattering.dat", "ion_back_scatter.dat")

# log-energy grid of the look-up tables
E_MIN = 1.0e-4          # eV; below: first value
E_MAX = 1.0e5           # eV; above: last value
N_GRID = 24001
E_TAIL_MAX = 2.0e4      # eV, end of the Bethe-like tail added to electron tables (as in xsec.py)


def gas_roots():
    """Folders searched for gases: the built-in library, $VEXPACE_GAS_PATH, then ~/.vexpace/gases."""
    roots = [GAS_ROOT]
    roots += [os.path.expanduser(r) for r in os.environ.get(GAS_PATH_ENV, "").split(os.pathsep) if r.strip()]
    roots.append(USER_GAS_ROOT)
    out = []
    for r in roots:
        r = os.path.abspath(r)
        if r not in out and os.path.isdir(r):
            out.append(r)
    return out


def _gas_folders():
    """(name, folder) of every sub-folder of the gas libraries that holds a gas.json, first library first."""
    for root in gas_roots():
        for name in sorted(os.listdir(root)):
            folder = os.path.join(root, name)
            if name != "custom" and os.path.isfile(os.path.join(folder, "gas.json")):
                yield name, folder


def available_gases():
    """{name: folder} of every installed gas: a sub-folder of a gas library with gas.json,
    electron_scattering.dat and ionization.dat (``python -m picstudio.mcc`` reports incomplete ones).

    Built-in gases come first, in BUILTIN_GASES order; the others follow in alphabetical order. A name
    found in more than one library is taken from the first library (built-in gases are never shadowed)."""
    found = {}
    for name, folder in _gas_folders():
        if name not in found and all(os.path.isfile(os.path.join(folder, f)) for f in REQUIRED_FILES):
            found[name] = folder
    order = [g for g in BUILTIN_GASES if g in found] + sorted(g for g in found if g not in BUILTIN_GASES)
    return {g: found[g] for g in order}


def check_gas_folder(folder: str):
    """Problems that stop ``folder`` from being used as a gas (empty list: usable)."""
    probs = []
    for f in REQUIRED_FILES:
        if not os.path.isfile(os.path.join(folder, f)):
            probs.append(f"missing {f}")
    if probs:
        return probs
    try:
        with open(os.path.join(folder, "gas.json")) as fh:
            info = json.load(fh)
    except ValueError as e:
        return [f"gas.json is not valid JSON ({e})"]
    for k in ("M_amu", "E_iz"):
        if k not in info:
            probs.append(f"gas.json has no {k}")
    for c in info.get("excitations", []):
        if "file" not in c or "E" not in c:
            probs.append(f"excitation entry {c} needs 'file' and 'E'")
        elif not os.path.isfile(os.path.join(folder, c["file"])):
            probs.append(f"missing {c['file']} (listed in gas.json)")
    if sum(os.path.isfile(os.path.join(folder, f)) for f in ION_FILES) == 1:
        probs.append("give both ion_scattering.dat and ion_back_scatter.dat, or neither")
    if not probs:
        try:
            GasData(folder)
        except Exception as e:  # noqa: BLE001 - report any table that does not load
            probs.append(f"tables do not load: {e}")
    return probs


def gas_dir(gas: str, custom_dir: str = "", base_dir: str = "") -> str:
    """Folder holding the tables of ``gas`` (an installed gas name, or 'custom' with ``custom_dir``)."""
    if gas != "custom":
        gases = available_gases()
        if gas not in gases:
            raise ValueError(f"Unknown gas {gas!r}; installed gases are {', '.join(gases)} "
                             f"(libraries: {', '.join(gas_roots())})")
        return gases[gas]
    d = os.path.expanduser(str(custom_dir or ""))
    if not d:
        raise ValueError("Gas 'custom' needs a cross-section folder")
    if not os.path.isabs(d) and base_dir:
        d = os.path.join(base_dir, d)
    return os.path.abspath(d)


def _read(path):
    d = np.loadtxt(path, ndmin=2)
    e, s = d[:, 0].astype(float), d[:, 1].astype(float)
    order = np.argsort(e, kind="stable")
    return e[order], np.maximum(s[order], 0.0)


def _bethe_tail(e, s, e_iz):
    """Extend a table beyond its last point with sigma ~ ln(E/E0)/E (continuous)."""
    if e[-1] >= E_TAIL_MAX or s[-1] <= 0.0:
        return e, s
    e0 = 0.5 * e_iz
    if e[-1] <= e0 * 1.0001:
        return e, s
    et = np.geomspace(e[-1] * 1.01, E_TAIL_MAX, 60)
    st = s[-1] * (e[-1] / et) * np.log(et / e0) / np.log(e[-1] / e0)
    return np.concatenate([e, et]), np.concatenate([s, st])


class GasData:
    """Cross sections of one background gas on the logarithmic grid used by the kernels."""

    def __init__(self, folder: str):
        self.folder = folder
        info_path = os.path.join(folder, "gas.json")
        if not os.path.isfile(info_path):
            raise FileNotFoundError(f"No gas.json in {folder}")
        with open(info_path) as f:
            self.info = info = json.load(f)
        self.name = str(info.get("gas", os.path.basename(folder)))
        self.M = float(info["M_amu"]) * AMU
        self.E_iz = float(info["E_iz"])
        exc = info.get("excitations", [])
        self.exc_loss = np.array([float(c["E"]) for c in exc], dtype=float)
        self.exc_names = [str(c.get("process", c["file"])) for c in exc]

        self.x0 = np.log(E_MIN)
        self.dx = (np.log(E_MAX) - self.x0) / (N_GRID - 1)
        self.egrid = np.exp(self.x0 + self.dx * np.arange(N_GRID))

        def on_grid(name, tail=True, left_zero=True):
            e, s = _read(os.path.join(folder, name))
            if tail:
                e, s = _bethe_tail(e, s, self.E_iz)
            return np.interp(self.egrid, e, s, left=0.0 if left_zero else s[0], right=s[-1])

        self.ela = on_grid("electron_scattering.dat", left_zero=False)
        self.exc = (np.array([on_grid(c["file"]) for c in exc]) if exc
                    else np.zeros((0, N_GRID)))
        self.iz = on_grid("ionization.dat")
        self.iz[self.egrid < self.E_iz] = 0.0
        for k in range(len(self.exc_loss)):
            self.exc[k][self.egrid < self.exc_loss[k]] = 0.0
        self.has_ions = all(os.path.isfile(os.path.join(folder, f))
                            for f in ("ion_scattering.dat", "ion_back_scatter.dat"))
        if self.has_ions:
            self.ion_iso = on_grid("ion_scattering.dat", tail=False, left_zero=False)
            self.ion_bs = on_grid("ion_back_scatter.dat", tail=False, left_zero=False)
        else:
            self.ion_iso = np.zeros(N_GRID)
            self.ion_bs = np.zeros(N_GRID)

    # ------------------------------------------------------------------
    def sigma(self, which: str, eps):
        """Cross section (m^2) of ``which`` in {'elastic','excitation','ionization','ion_iso','ion_bs'}."""
        tab = {"elastic": self.ela, "excitation": self.exc.sum(axis=0) if len(self.exc) else
               np.zeros(N_GRID), "ionization": self.iz, "ion_iso": self.ion_iso, "ion_bs": self.ion_bs}[which]
        return np.interp(np.log(np.clip(np.asarray(eps, float), E_MIN, E_MAX)),
                         self.x0 + self.dx * np.arange(N_GRID), tab)

    def max_electron_rate(self, n_gas, me, eps_max):
        """Largest n sigma_total v (1/s) for electron energies up to eps_max (eV)."""
        sel = self.egrid <= max(eps_max, 1.0)
        st = self.ela + self.iz + (self.exc.sum(axis=0) if len(self.exc) else 0.0)
        v = np.sqrt(2.0 * self.egrid * 1.602176634e-19 / me)
        return float(np.max(n_gas * st[sel] * v[sel]))

    def max_ion_rate(self, n_gas, mu, eps_max):
        sel = self.egrid <= max(eps_max, 1.0)
        g = np.sqrt(2.0 * self.egrid * 1.602176634e-19 / mu)
        return float(np.max(n_gas * (self.ion_iso + self.ion_bs)[sel] * g[sel]))

    def sources(self) -> str:
        return str(self.info.get("source", self.info.get("source_file", "")))


def main(argv=None):
    """List the installed gases, or check a gas folder:  python -m picstudio.mcc [--check FOLDER]"""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m picstudio.mcc", description=main.__doc__)
    ap.add_argument("--check", metavar="FOLDER", help="check that FOLDER is a usable gas folder")
    a = ap.parse_args(argv)
    if a.check:
        probs = check_gas_folder(os.path.abspath(os.path.expanduser(a.check)))
        print("OK" if not probs else "\n".join("problem: " + p for p in probs))
        return 1 if probs else 0
    print("Gas libraries searched:", *gas_roots(), sep="\n  ")
    print("Installed gases:")
    for g, folder in available_gases().items():
        probs = check_gas_folder(folder)
        with open(os.path.join(folder, "gas.json")) as fh:
            info = json.load(fh)
        ions = "with ion tables" if all(os.path.isfile(os.path.join(folder, f)) for f in ION_FILES) else "no ion tables"
        print(f"  {g:8s} M = {info.get('M_amu')} amu, E_iz = {info.get('E_iz')} eV, "
              f"{len(info.get('excitations', []))} excitation channel(s), {ions}  {folder}"
              + ("" if not probs else "  PROBLEM: " + "; ".join(probs)))
    gases = available_gases()
    skipped = [(n, f) for n, f in _gas_folders() if gases.get(n) != f]
    if skipped:
        print("Not listed (incomplete, or the name is already taken by an earlier library):")
        for n, f in skipped:
            print(f"  {n:8s} {f}  " + ("; ".join(check_gas_folder(f)) or "duplicate name"))
    return 0

