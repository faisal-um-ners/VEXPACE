"""Averages of the saved runs in results/ and the difference between VEXPACE and WarpX, as a Markdown table.

    python compare.py
"""
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    return [np.load(f) for f in sorted(glob.glob(os.path.join(HERE, "results", name)))]


def diode(h):
    x = np.abs(h[(h[:, 0] > 2e-9) & (h[:, 0] < 3e-9)]).mean(0)
    return {"line voltage (kV)": x[1] / 1e3, "charge in the gap (uC)": x[4] * 1e6, "anode current (kA)": x[6] / 1e3}


def magnetron(h, start=10e-9, end=16e-9):
    x = h[(h[:, 0] > start) & (h[:, 0] <= end)]
    emitted, returned = x[:, 3].mean(), x[:, 5].mean()
    stored = (x[-1, 2] - x[0, 2]) / (x[-1, 0] - x[0, 0])
    field = x[:, 6] - x[:, 6].mean()
    n = 16 * len(field)
    spectrum = np.abs(np.fft.rfft(field * np.hanning(len(field)), n))
    return {"emitted current (kA/m)": emitted / 1e3, "anode current (kA/m)": (emitted - returned - stored) / 1e3,
            "current back to the cathode (kA/m)": returned / 1e3, "charge in the gap (uC/m)": x[:, 2].mean() * 1e6,
            "cavity field, rms (MV/m)": field.std() / 1e6,
            "frequency (GHz)": np.fft.rfftfreq(n, h[1, 0] - h[0, 0])[spectrum.argmax()] / 1e9}


def table(title, vexpace, warpx):
    print(f"\n{title} ({len(vexpace)} VEXPACE and {len(warpx)} WarpX runs)\n\n| Quantity | VEXPACE | WarpX | Difference |"
          "\n|---|---|---|---|")
    for k in vexpace[0]:
        a, b = np.mean([r[k] for r in vexpace]), np.mean([r[k] for r in warpx])
        print(f"| {k} | {a:.4g} | {b:.4g} | {100 * (a / b - 1):+.1f} % |")


for r in (1, 2, 3):
    v, w = load(f"diode_vexpace_r{r}_*.npy"), load(f"diode_warpx_r{r}_*.npy")
    if v and w:
        table(f"Relativistic diode, {20 * r} cells in the gap", [diode(h) for h in v], [diode(h) for h in w])
v, w = load("magnetron_vexpace_*.npy"), load("magnetron_warpx_*.npy")
if v and w:
    table("Planar magnetron, 10 to 16 ns", [magnetron(h) for h in v], [magnetron(h) for h in w])
