"""Write EDIPIC (1D) input files and read its output, for the SEE code-to-code benchmarks.

EDIPIC is not part of VEXPACE (it is GPL-3 and lives at
https://github.com/PrincetonUniversity/EDIPIC).  These helpers only edit copies of the
example input files that come with EDIPIC and parse the text files EDIPIC writes.

EDIPIC inputs are fixed-format: every value line is preceded by a description line whose
first 13 characters show the Fortran field (e.g. ``--dddddd.ddd-`` is f10.3 in columns
3-12).  ``set_value`` finds a description line by a unique piece of its text and rewrites
the value line in that field.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

import numpy as np


def _format(pattern: str, value) -> str:
    p = pattern[:13]
    idx = [i for i, ch in enumerate(p) if ch != "-"]
    start, end = idx[0], idx[-1] + 1
    field = p[start:end]
    width = end - start
    if "E" in field:                                   # #d.dddE#dd -> e10.3
        dec = field.split(".")[1].split("E")[0].count("d")
        txt = f"{float(value):.{dec}E}"
    elif "." in field:
        dec = field.split(".")[1].count("d")
        txt = f"{float(value):.{dec}f}"
    else:
        txt = str(int(value))
    if len(txt) > width:
        raise ValueError(f"value {value!r} does not fit the EDIPIC field {field!r}")
    return " " * start + txt.rjust(width)


def set_value(path: str, label: str, value, occurrence: int = 1):
    """Set the value that follows the ``occurrence``-th description line containing ``label``."""
    lines = open(path).read().split("\n")
    k = 0
    for i, line in enumerate(lines):
        if label in line:
            k += 1
            if k == occurrence:
                # the pattern line is the last line before the value that starts with '-'
                lines[i + 1] = _format(line, value)
                open(path, "w").write("\n".join(lines))
                return
    raise KeyError(f"{label!r} (occurrence {occurrence}) not found in {path}")


def prepare(run_dir: str, edipic_src: str, exe: str, settings: dict):
    """Copy EDIPIC's example inputs into run_dir and apply settings {file: [(label, value, occ)]}."""
    os.makedirs(run_dir, exist_ok=True)
    ex = os.path.join(edipic_src, "input_files_example")
    for f in os.listdir(ex):
        if f.endswith(".dat"):
            shutil.copy(os.path.join(ex, f), os.path.join(run_dir, f))
    shutil.copy(exe, os.path.join(run_dir, "edipic1d.out"))
    for fname, items in settings.items():
        for item in items:
            label, value = item[0], item[1]
            occ = item[2] if len(item) > 2 else 1
            set_value(os.path.join(run_dir, fname), label, value, occ)


def run(run_dir: str, nproc: int = 2, mpirun: str = "mpirun"):
    cmd = [mpirun, "-np", str(nproc), "./edipic1d.out"]
    if os.geteuid() == 0:
        cmd[1:1] = ["--allow-run-as-root", "--oversubscribe"]
    with open(os.path.join(run_dir, "out.txt"), "w") as fh:
        subprocess.run(cmd, cwd=run_dir, stdout=fh, stderr=subprocess.STDOUT, check=True)
    return parse_log(os.path.join(run_dir, "out.txt"))


def parse_log(path: str) -> dict:
    txt = open(path).read()
    out = {}
    for key, pat in (("debye_m", r"The electron Debye length\s*:\s*([\d.E+-]+) m"),
                     ("n_debye", r"The new plasma length is\s*:\s*(\d+)"),
                     ("cell_um", r"The cell size is\s*:\s*([\d.]+) mkm"),
                     ("dt_ps", r"The time step is\s*:\s*([\d.]+) ps"),
                     ("n_steps", r"Number of time steps\s*:\s*(\d+)")):
        m = re.search(pat, txt)
        if m:
            out[key] = float(m.group(1))
    return out


def read_snapshot(path: str):
    """EDIPIC ``_TTTT_all_vsx.dat``: x (m), phi (V), Ex, ne, ni, ... (one row per node)."""
    return np.loadtxt(path, comments="#")


def read_vst(path: str):
    return np.loadtxt(path)
