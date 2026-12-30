"""Table and figure of the straight-groove SPR from results/h60.json.

    python h60_compare.py                               draws docs/images/spr_h60_warpx.png and prints the table
    python h60_compare.py METAL MESH_UM NAME HISTORY    first adds or replaces one run (history.csv or .npz)

NAME is a key of STYLE below.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np  # noqa: E402

from common import plt  # noqa: E402

FILE = os.path.join(HERE, "results", "h60.json")
FIGURE = os.path.join(HERE, "..", "..", "docs", "images", "spr_h60_warpx.png")
STYLE = {"conformal": ("VEXPACE, conformal", "#0072B2", "-", 1.8),
         "staircase": ("VEXPACE, stair-step", "#D55E00", "-", 2.6),
         "plain": ("VEXPACE, no corner correction", "#7A7A7A", "-", 2.6),
         "cut": ("VEXPACE, no correction and WarpX's cut corners", "#E69F00", "-", 2.6),
         "warpx": ("WarpX, plain Yee mesh", "#1B1B1B", "--", 1.2),
         "warpx_ect": ("WarpX, conformal (ect)", "#7A4E9E", "--", 1.2)}


def summary(path):
    """Final power (mean of the last 0.2 ns), wave frequency there, and the 8 ps mean of the power every 4 ps."""
    d = np.load(path) if path.endswith(".npz") else np.genfromtxt(path, delimiter=",", names=True)
    t, dt = d["t"], d["t"][1] - d["t"][0]
    p = (d["P_downstream"] - d["P_upstream"] + d["P_top"]) / 1e6
    last = t > t[-1] - .2e-9
    e = d["probe_middle_Ey"][last]
    f = np.fft.rfftfreq(1 << 20, dt) / 1e9
    a = np.abs(np.fft.rfft((e - e.mean()) * np.hanning(len(e)), 1 << 20)) * ((f > 500) & (f < 800))
    w = np.hanning(int(8e-12 / dt) + 2)[1:-1]
    times = np.arange(8e-12, t[-1] - 6e-12, 4e-12)
    mean = np.interp(times, t, np.convolve(p, w / w.sum(), "same"))
    return dict(power_MW_per_m=round(float(p[last].mean()), 4), frequency_GHz=round(float(f[a.argmax()]), 2),
                t_ns=[round(float(x) * 1e9, 3) for x in times], power=[round(float(x), 4) for x in mean])


if __name__ == "__main__":
    runs = json.load(open(FILE)) if os.path.exists(FILE) else []
    if len(sys.argv) > 1:
        metal, mesh, name, path = sys.argv[1:]
        key = dict(metal=metal, mesh_um=float(mesh), run=name)
        runs = [r for r in runs if any(r[k] != v for k, v in key.items())] + [{**key, **summary(path)}]
        runs.sort(key=lambda r: (r["metal"], -r["mesh_um"], list(STYLE).index(r["run"])))
        with open(FILE, "w") as out:
            out.write("[\n" + ",\n".join(json.dumps(r) for r in runs) + "\n]\n")
    for r in runs:
        print(f'{r["metal"]:9s} {r["mesh_um"]:4g} um  {r["run"]:10s} {r["power_MW_per_m"]:.3f} MW/m  {r["frequency_GHz"]:.1f} GHz')
    with plt.rc_context({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(2, 2, figsize=(6.8, 5.4), layout="constrained", sharex=True)
        names = {}
        for row, metal in enumerate(("copper", "lossless")):
            for col, mesh in enumerate((10, 5)):
                a = ax[row, col]
                for r in runs:
                    if r["metal"] == metal and r["mesh_um"] == mesh:
                        label, color, ls, lw = STYLE[r["run"]]
                        names[label], = a.plot(r["t_ns"], r["power"], color=color, ls=ls, lw=lw)
                a.set(title=f"{'Copper' if metal == 'copper' else 'Metal without loss'}, {mesh} µm cells", xlim=(0, 1.8))
                a.set_ylim(bottom=0)
                a.grid(lw=.4, color="#DDDDDD")
        for a in ax[:, 0]:
            a.set_ylabel("Radiated power (MW/m)")
        for a in ax[1]:
            a.set_xlabel("Time (ns)")
        fig.legend(names.values(), names.keys(), loc="outside lower center", ncols=2, frameon=False)
        fig.savefig(FIGURE, dpi=220)
