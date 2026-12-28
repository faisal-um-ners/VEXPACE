"""Growth rate and frequency from the stored traces: results/compare.json and .png."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np  # noqa: E402

from bench_spr_mesh import growth  # noqa: E402
from common import plt  # noqa: E402

R = os.path.join(HERE, "results")
CODES = {"vexpace": ("VEXPACE, conformal", "#0072B2", "o", "-"), "plain": ("same, without the corner correction", "#7A7A7A", "^", ":"),
         "warpx": ("WarpX, embedded boundary", "#B34700", "s", "--"), "cut": ("VEXPACE with WarpX's cut corners", "#1B1B1B", "x", "")}
rows = []
for current in (1000, 500, 300):
    for mesh in ("10", "5", "3.33", "2.5"):
        for code in CODES:
            path = os.path.join(R, f"{code}_{mesh}um_{current}Am.npz")
            if os.path.exists(path):
                rate, f = growth(path, current)
                rows.append(dict(code=code, mesh_um=float(mesh), current_A_per_m=current,
                                 growth_per_ns=round(float(rate[1:4].mean()), 2), frequency_GHz=round(f, 2)))
json.dump(rows, open(os.path.join(R, "compare.json"), "w"), indent=1)
for r in rows:
    print(*r.values())
with plt.rc_context({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False}):
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.4), layout="constrained")
    for code, (label, color, marker, ls) in CODES.items():
        for current in (1000, 500):
            p = [r for r in rows if r["code"] == code and r["current_A_per_m"] == current]
            for a, key in zip(ax, ("growth_per_ns", "frequency_GHz")):
                if a is ax[1] and current == 500:
                    continue
                a.plot([r["mesh_um"] for r in p], [r[key] for r in p], color=color, marker=marker, ls=ls, lw=1.4,
                       ms=5, mfc=color if code == "vexpace" else "none", label=label if current == 1000 else None)
    ax[0].text(7.5, 26.2, "1,000 A/m", ha="center")
    ax[0].text(7.5, 14.6, "500 A/m", ha="center")
    ax[0].set(ylabel="Growth rate (1/ns)", ylim=(0, 30))
    ax[1].set(ylabel="Wave frequency at 1,000 A/m (GHz)")
    for a in ax:
        a.set(xlabel="Cell size (µm)", xlim=(0, 10.8), xticks=[0, 2.5, 5, 7.5, 10])
        a.grid(axis="y", lw=.4, color="#DDDDDD")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(os.path.join(R, "compare.png"), dpi=300)
