"""VEXPACE side of the conformal-wall comparison with WarpX, and the figure and table.

    python compare.py            # runs VEXPACE (about a minute) and compares with results/warpx_*.npz
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import setup as S                                        # noqa: E402
from bench_conformal import base, block, simulation      # noqa: E402


def vexpace(case, n, treatment):
    if case == "pulse":
        m = base(n, S.HALF, treatment=treatment)
        t = np.linspace(0, 2 * np.pi, 721)[:-1]
        co, si = np.cos(S.TILT), np.sin(S.TILT)
        z, y = S.A * np.cos(t), S.B * np.sin(t)
        outline = "; ".join(f"{a:.10g},{b:.10g}" for a, b in zip(co * z - si * y, si * z + co * y))
        m["objects"] = [block(S.HALF), dict(name="cavity", shape="polygon", material="vacuum", points=outline),
                        dict(name="rod", shape="circle", material="conductor", zc=str(S.ROD[0]), yc=str(S.ROD[1]),
                             radius=str(S.ROD[2]))]
        low, h, total, probe = -S.HALF, 2 * S.HALF / n, S.PULSE_TIME, S.PROBE
    else:
        m = base(n, S.BOX / 2, treatment=treatment)
        m["domain"].update(z_min="0", z_max=str(S.BOX), y_min="0", y_max=str(S.BOX))
        m["objects"] = [dict(name="rod", shape="circle", material="conductor", zc=str(S.CYL[0]), yc=str(S.CYL[1]),
                             radius=str(S.CYL[2]), record_current=True)]
        low, h, total, probe = 0.0, S.BOX / n, S.BEAM_TIME, S.BEAM_PROBE
    dt = S.time_step(h)
    sim = simulation(m)
    sp = sim.species[0]
    sim.dt = min(dt, sim.dt)
    if case == "pulse":
        Z, Y = sim.grid.cell_centers()
        z, y, s = S.PULSE
        sim.yee.B2[:] = 1e-3 * np.exp(-((Z - z) ** 2 + (Y - y) ** 2) / (2 * s ** 2))
        sim.yee.B2[:] *= sim.yee.active if treatment == "conformal" else sim.mats.cell_obj < 1
    else:
        z0, z1, y0, y1 = S.SLAB
        x = (np.arange(4 * n) + .5) * h / 4
        Z, Y = (v.ravel() for v in np.meshgrid(x[(x > z0) & (x < z1)], x[(x > y0) & (x < y1)], indexing="ij"))
        o = np.zeros(len(Z))
        sp.add(Z, Y, o + S.UZ, o, o, o + S.DENSITY * h * h / 16)
    signal, charge = [], []
    for _ in range(int(total / sim.dt)):
        sim.step()
        signal.append(S.fine_probe(sim.yee.B2, *probe, low, low, h))
        charge.append(sp.w.sum())
    return dict(t=sim.dt * np.arange(1, len(signal) + 1), B=np.array(signal), charge=np.array(charge))


def difference(a, b, key="B"):
    """RMS difference of two traces relative to the RMS of the second."""
    x = np.interp(b["t"], a["t"], a[key])
    m = (b["t"] >= a["t"][0]) & (b["t"] <= a["t"][-1])
    return float(np.sqrt(np.mean((x - b[key])[m] ** 2) / np.mean(b[key][m] ** 2)))


def main():
    rows, traces = [], {}
    for case, sizes in (("pulse", (48, 96, 192)), ("beam", (80, 160))):
        for n in sizes:
            w = np.load(os.path.join(HERE, "results", f"warpx_{case}_{n}.npz"))
            traces[case, n, "WarpX"] = dict(t=float(w["dt"]) * np.arange(1, len(w["B"]) + 1), B=w["B"],
                                            charge=w["charge"])
            for treatment in ("conformal", "staircase"):
                traces[case, n, treatment] = vexpace(case, n, treatment)
        ref = traces[case, sizes[-1], "WarpX"]
        for n in sizes:
            for code in ("WarpX", "conformal", "staircase"):
                a = traces[case, n, code]
                row = dict(case=case, cells=n, code=code, B_vs_same_mesh_WarpX=difference(a, traces[case, n, "WarpX"]),
                           B_vs_finest_WarpX=difference(a, ref))
                if case == "beam":
                    row["charge_left_vs_WarpX"] = float(a["charge"][-1] / traces[case, n, "WarpX"]["charge"][-1] - 1)
                    row["collected_percent"] = float(100 * (1 - a["charge"][-1] / a["charge"][0]))
                rows.append(row)
                print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                      flush=True)
    with open(os.path.join(HERE, "results", "compare.json"), "w") as f:
        json.dump(rows, f, indent=1)
        f.write("\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    style = {"WarpX": dict(color="k", lw=2.5, alpha=.35), "conformal": dict(color="#0072B2", lw=1.2),
             "staircase": dict(color="#D55E00", lw=1, ls="--")}
    label = {"WarpX": "WarpX (ECT)", "conformal": "VEXPACE conformal", "staircase": "VEXPACE stair-step"}
    for a, case, n, key, title in ((ax[0], "pulse", 96, "B", "Pulse in the elliptical cavity, 96 x 96 cells"),
                                   (ax[1], "beam", 80, "B", "Beam onto a round rod, 80 x 80 cells"),
                                   (ax[2], "beam", 80, "charge", "Electrons left, 80 x 80 cells")):
        for code in style:
            d = traces[case, n, code]
            y = d[key] * 1e6 if key == "B" else 100 * d[key] / d[key][0]
            a.plot(d["t"] * 1e12, y, label=label[code], **style[code])
        a.set(xlabel="t (ps)", ylabel="B at the probe (uT)" if key == "B" else "electrons left (%)", title=title)
    ax[0].legend(fontsize=8)
    fig.savefig(os.path.join(HERE, "results", "compare.png"), dpi=150)


if __name__ == "__main__":
    main()
