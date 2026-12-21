"""Convert an LXCat electron cross-section file into the WarpX-style tables used by xsec.py.

usage: python convert_lxcat.py <lxcat.txt> <out_dir> <gas> <M_amu> [--ions <lxcat_ion.txt>]

Writes electron_scattering.dat (elastic momentum transfer; for sets that give an EFFECTIVE
cross section, elastic = effective - sum of all inelastic cross sections), excitation_<k>.dat for
every EXCITATION block (energy loss = the block's threshold), ionization.dat (sum of all
IONIZATION blocks; energy loss = lowest threshold) and gas.json. Lines may carry a leading '!'
(as in some PIC-code copies of LXCat files). With --ions, the ion-neutral file is converted to
ion_scattering.dat (isotropic) and ion_back_scatter.dat (backscattering / charge transfer).
"""
import argparse
import json
import os
import numpy as np

KEYS = ("ELASTIC", "EFFECTIVE", "EXCITATION", "IONIZATION", "ATTACHMENT", "ROTATIONAL")


def _num2(s):
    t = s.split()
    if len(t) < 2:
        return None
    try:
        return float(t[0]), float(t[1])
    except ValueError:
        return None


def parse(path):
    """Return a list of blocks: dict(kind, species, param, process, data[N,2])."""
    lines = [ln.rstrip("\n") for ln in open(path, encoding="latin-1")]
    lines = [ln[1:] if ln.startswith("!") else ln for ln in lines]
    blocks, i = [], 0
    while i < len(lines):
        key = lines[i].strip()
        if key in KEYS:
            b = dict(kind=key, species=lines[i + 1].strip(), process="")
            p = lines[i + 2].split()
            b["param"] = float(p[0]) if p and _isfloat(p[0]) else None
            j = i + 2
            while not lines[j].strip().startswith("-----"):
                if lines[j].startswith("PROCESS:"):
                    b["process"] = lines[j][8:].strip()
                j += 1
            j += 1
            data = []
            while j < len(lines) and not lines[j].strip().startswith("-----"):
                v = _num2(lines[j])
                if v is not None:
                    data.append(v)
                j += 1
            b["data"] = np.array(data)
            blocks.append(b)
            i = j
        i += 1
    return blocks


def _isfloat(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _write(path, e, s):
    np.savetxt(path, np.column_stack([e, np.maximum(s, 0.0)]), fmt="%.6e")


def convert(src, out, gas, M_amu, emax=1000.0):
    os.makedirs(out, exist_ok=True)
    bl = parse(src)
    grid = np.unique(np.concatenate([np.arange(0, 1, 0.001), np.arange(1, 50, 0.01),
                                     np.arange(50, emax + 0.1, 0.1)]))

    def on_grid(b):
        d = b["data"]
        s = np.interp(grid, d[:, 0], d[:, 1], left=0.0 if b["kind"] != "ELASTIC" and
                      b["kind"] != "EFFECTIVE" else d[0, 1], right=d[-1, 1])
        if b["kind"] in ("EXCITATION", "IONIZATION") and b["param"] is not None:
            s[grid <= b["param"] + 2.1e-3] = 0.0  # no cross section at or within 2 meV above the energy loss (WarpX checks sigma(E_loss) = 0 after interpolation)
        return s

    inel = [b for b in bl if b["kind"] in ("EXCITATION", "IONIZATION", "ATTACHMENT", "ROTATIONAL")]
    el = [b for b in bl if b["kind"] == "ELASTIC"]
    eff = [b for b in bl if b["kind"] == "EFFECTIVE"]
    if el:
        sel = sum(on_grid(b) for b in el)
        el_note = "ELASTIC (momentum transfer)"
    else:
        sel = on_grid(eff[0]) - sum(on_grid(b) for b in inel)
        neg = (sel < 0).sum()
        sel = np.maximum(sel, 0.0)
        el_note = f"EFFECTIVE minus all inelastic ({neg} grid points clipped at 0)"
    _write(os.path.join(out, "electron_scattering.dat"), grid, sel)
    excs = []
    for k, b in enumerate([b for b in bl if b["kind"] == "EXCITATION"], 1):
        fn = f"excitation_{k}.dat"
        _write(os.path.join(out, fn), grid, on_grid(b))
        excs.append(dict(file=fn, E=b["param"], process=b["process"] or b["species"]))
    iz = [b for b in bl if b["kind"] == "IONIZATION"]
    _write(os.path.join(out, "ionization.dat"), grid, sum(on_grid(b) for b in iz))
    att = [b for b in bl if b["kind"] == "ATTACHMENT"]
    info = dict(gas=gas, M_amu=M_amu, E_iz=min(b["param"] for b in iz), excitations=excs,
                ionization_channels=[dict(E=b["param"], process=b["process"] or b["species"])
                                     for b in iz],
                elastic=el_note, attachment_blocks_ignored=len(att), source_file=os.path.basename(src))
    return info


def convert_ions(src, out, energy="cm"):
    """energy: 'cm' if the file is tabulated in centre-of-mass energy, 'lab' for the ion's laboratory
    energy with the gas at rest (most LXCat ion data); lab energies are converted with E_cm = E_lab / 2,
    which holds for an ion of the gas's own mass (Ar+ on Ar, N2+ on N2, ...)."""
    bl = parse(src)
    res = {}
    for b in bl:
        name = (b["process"] + " " + b["species"]).lower()
        if "back" in name or "charge" in name:
            res.setdefault("bs", []).append(b)
        else:
            res.setdefault("iso", []).append(b)
    notes = {}
    for key, fn in (("iso", "ion_scattering.dat"), ("bs", "ion_back_scatter.dat")):
        d = res[key][0]["data"]
        _write(os.path.join(out, fn), d[:, 0] * (0.5 if energy == "lab" else 1.0), d[:, 1])
        notes[fn] = res[key][0]["process"] or res[key][0]["species"]
    return notes


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Convert an LXCat download into a VEXPACE gas folder.")
    ap.add_argument("src", help="LXCat electron cross-section file (.txt)")
    ap.add_argument("out", help="gas folder to write, e.g. ~/.vexpace/gases/Xe")
    ap.add_argument("gas", help="gas name written to gas.json")
    ap.add_argument("M_amu", type=float, help="neutral mass in amu")
    ap.add_argument("--ions", help="LXCat ion-neutral file (isotropic + backscatter / charge-transfer blocks)")
    ap.add_argument("--ion-energy", choices=("cm", "lab"), default="cm",
                    help="energy axis of the ion file: centre-of-mass (default) or ion laboratory energy")
    ap.add_argument("--source", default="", help="text stored in gas.json, e.g. the database and date")
    a = ap.parse_args()
    a.out = os.path.expanduser(a.out)
    os.makedirs(a.out, exist_ok=True)
    info = convert(a.src, a.out, a.gas, a.M_amu)
    info["source"] = a.source
    if a.ions:
        info["ion_files"] = convert_ions(a.ions, a.out, a.ion_energy)
    json.dump(info, open(os.path.join(a.out, "gas.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "excitations"}, indent=1))
    print(len(info["excitations"]), "excitation channels:",
          ", ".join(f"{c['E']:g}" for c in info["excitations"]))
