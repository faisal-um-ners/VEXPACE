"""Mesh convergence of an SPR oscillator: growth rate, frequency and start current, both wall treatments.

The copper grating has 35 grooves (period 120 um, width 60 um, depth 60 um) and a 50 keV sheet beam 10 um thick,
10 um above the teeth.  "reentrant" grooves narrow to a 38.7 um mouth above y = 42 um, so their side walls do not
fit the grid; "straight" grooves (the example deck itself) lie on grid lines.  The deck is
examples/SPR_planar_35-cavity_5p8e7_h60um_10mm_5mmvac.pic.json with the empty space around the grating cut down:
at 10 um this changes the growth rate by less than 1 %.

    python benchmarks/bench_spr_mesh.py run 5 conformal 1000              # mesh [um], walls, current [A/m]
    python benchmarks/bench_spr_mesh.py run 5 staircase 1000 --shape straight
    python benchmarks/bench_spr_mesh.py summary                           # results/spr_mesh.json and .png

The growth rate is the slope of ln|B_x| above the grating, after the beam has crossed it and before the wave
saturates.  The start current is where the growth rate crosses zero, between the two nearest currents.
Run times on one core: minutes at 10 um, 5 to 25 minutes at 5 um, 20 minutes to 1.5 hours at 2.5 um.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from common import RESULTS, ROOT, WORK, Simulation, plt  # noqa: E402
from picstudio.model.model import load  # noqa: E402

DECK = os.path.join(ROOT, "examples", "SPR_planar_35-cavity_5p8e7_h60um_10mm_5mmvac.pic.json")
OUT = Path(WORK) / "spr_mesh"
MESHES = (10.0, 5.0, 10 / 3, 2.5)
PPC = {10.0: 16, 5.0: 8, 10 / 3: 5, 2.5: 4}
PERIOD, WIDTH, ENTRANCE, TEETH = 120.0, 60.0, 300.0, 34     # um
KINK, TOP, LIP = 42.0, 60.0, 10.6451612903226               # um
PAD = 1e-4          # um; keeps grid nodes that lie on a wall inside the metal
LENGTH = TEETH * PERIOD + WIDTH


def model(mesh, walls, current, shape="reentrant", time=300e-12, ends=600, vacuum=500, ppc=None, seed=9173):
    m = load(DECK)
    m["parameters"].update(z_left=f"{ENTRANCE - ends}e-6", exit_length=f"{ends}e-6", vacuum_height=f"{vacuum}e-6",
                           beam_current=str(current), ppc=str(ppc or PPC[mesh]))

    def polygon(obj, points):
        obj.update(shape="polygon", points="; ".join(f"{z * 1e-6:.16g},{y * 1e-6:.16g}" for z, y in points))

    end = ENTRANCE + LENGTH
    if shape == "reentrant":
        for obj in m["objects"]:
            if obj["name"].startswith("Tooth"):
                k = int(obj["name"].split()[1])
                a, b = ENTRANCE + (k - 1) * PERIOD + WIDTH - PAD, ENTRANCE + k * PERIOD + PAD
                polygon(obj, [(a, -PAD), (a, KINK), (a - LIP, TOP + PAD), (b + LIP, TOP + PAD), (b, KINK), (b, -PAD)])
            elif obj["name"] == "Left grating-height land":
                a, b = ENTRANCE - ends, ENTRANCE + PAD
                polygon(obj, [(a, -PAD), (a, TOP + PAD), (b + LIP, TOP + PAD), (b, KINK), (b, -PAD)])
            elif obj["name"] == "Right grating-height land":
                a, b = end - PAD, end + ends
                polygon(obj, [(a, -PAD), (a, KINK), (a - LIP, TOP + PAD), (b, TOP + PAD), (b, -PAD)])
    m["simulation"].update(wall_treatment=walls, t_end=str(1.01 * time), seed=seed)
    m["parallel"].update(mode="serial", threads=1)
    m["domain"].update(nz=str(round((LENGTH + 2 * ends) / mesh)), ny=str(round((100 + vacuum) / mesh)))
    for side in m["boundaries"].values():
        side["absorber_cells"] = round(160 / mesh)
    m["probes"], m["power_lines"] = [], []
    return m


def run(mesh, walls, current, shape="reentrant", time=300e-12, name=None, **extra):
    """B_x at 120 um height and five places along the grating, every step."""
    sim = Simulation(model(mesh, walls, current, shape, time, **extra), backend="cpu", write_output=False,
                     log=lambda _: None)
    g = sim.grid
    z = [ENTRANCE * 1e-6 + round(f * LENGTH / 40) * 40e-6 for f in (.1, .3, .5, .7, .9)]
    i = np.array([round((v - g.z_min) / g.dz) for v in z])
    j = round((120e-6 - g.y_min) / g.dy)
    steps = int(np.ceil(time / sim.dt))
    trace = np.empty((steps, len(z)), np.float32)
    for k in range(steps):
        sim.step()
        b = sim.yee.B2
        trace[k] = .25 * (b[i - 1, j - 1] + b[i, j - 1] + b[i - 1, j] + b[i, j])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / (name or f"{shape}_{walls}_{mesh:.3g}um_{current:g}Am.npz"), trace=trace, dt=sim.dt)


def growth(path, current):
    """Growth rate [1/ns] at the five places, frequency [GHz] at the middle."""
    data = np.load(path)
    dt, trace = float(data["dt"]), data["trace"].astype(float)
    t = np.arange(1, len(trace) + 1) * dt
    stop = 180e-12 if current >= 1000 else 230e-12 if current >= 500 else 260e-12
    use = (t > 90e-12) & (t < min(stop, t[-1] - 10e-12))
    window = np.hanning(int(8e-12 / dt))
    rates = []
    for k in range(trace.shape[1]):
        x = trace[:, k] - trace[:, k].mean()
        late = x[len(x) // 3:] * np.hanning(len(x) - len(x) // 3)
        f = np.fft.rfftfreq(1 << 21, dt)
        band = (f > 5.5e11) & (f < 7e11)
        f0 = f[band][np.argmax(np.abs(np.fft.rfft(late, 1 << 21))[band])]
        a = np.convolve(x * np.exp(-2j * np.pi * f0 * t), window / window.sum(), "same")[use]
        rates.append(np.polyfit(t[use] * 1e9, np.log(np.abs(a)), 1)[0])
        if k == 2:
            frequency = f0 + np.polyfit(t[use], np.unwrap(np.angle(a)), 1)[0] / 2 / np.pi
    return np.array(rates), frequency / 1e9


def summary():
    rows = []
    for shape in ("reentrant", "straight"):
        for walls in ("conformal", "staircase"):
            for mesh in MESHES:
                for current in (150, 250, 300, 500, 750, 1000):
                    path = OUT / f"{shape}_{walls}_{mesh:.3g}um_{current:g}Am.npz"
                    if path.exists():
                        rate, f = growth(path, current)
                        # the middle three places; the outer two see the ends of the grating
                        rows.append(dict(shape=shape, walls=walls, mesh_um=round(mesh, 3), current_A_per_m=current,
                                         growth_per_ns=round(float(rate[1:4].mean()), 2),
                                         growth_spread=round(float(np.ptp(rate[1:4]) / 2), 2),
                                         frequency_GHz=round(f, 2)))
    start = []
    for walls in ("conformal", "staircase"):
        for mesh in MESHES:
            p = [(r["current_A_per_m"], r["growth_per_ns"], r["growth_spread"]) for r in rows
                 if (r["shape"], r["walls"], r["mesh_um"]) == ("reentrant", walls, round(mesh, 3))]
            for (i0, g0, s0), (i1, g1, s1) in zip(p, p[1:]):
                if g0 < 0 <= g1:
                    start.append(dict(walls=walls, mesh_um=round(mesh, 3), between_A_per_m=[i0, i1],
                                      start_current_A_per_m=round(i0 - g0 * (i1 - i0) / (g1 - g0)),
                                      uncertainty_A_per_m=round((s0 + s1) / 2 * (i1 - i0) / (g1 - g0))))
                    break
    result = dict(description=__doc__.split("\n\n")[1].replace("\n", " "), runs=rows, start_current=start)
    Path(RESULTS, "spr_mesh.json").write_text(json.dumps(result, indent=1) + "\n")
    figure(rows, start)
    return result


def figure(rows, start):
    """Bars: half the range over the three middle places along the grating."""
    with plt.rc_context({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
        style = {"conformal": dict(color="#0072B2", marker="o", ls="-", label="Conformal"),
                 "staircase": dict(color="#B34700", marker="s", ls="--", mfc="none", label="Stair-step")}
        for walls, s in style.items():
            for shape, a in (("reentrant", ax[0]), ("straight", ax[2])):
                p = [r for r in rows if (r["shape"], r["walls"], r["current_A_per_m"]) == (shape, walls, 1000)]
                a.errorbar([r["mesh_um"] for r in p], [r["growth_per_ns"] for r in p],
                           [r["growth_spread"] for r in p], capsize=2, lw=1.4,
                           ms=8 if walls == "staircase" else 5, **s)
            p = [r for r in start if r["walls"] == walls]
            ax[1].errorbar([r["mesh_um"] for r in p], [r["start_current_A_per_m"] for r in p],
                           [r["uncertainty_A_per_m"] for r in p], capsize=2, lw=1.4,
                           ms=8 if walls == "staircase" else 5, **s)
        ax[0].set(title="Reentrant grooves, 1,000 A/m", ylabel="Growth rate (1/ns)")
        ax[1].set(title="Reentrant grooves", ylabel="Start current (A/m)")
        ax[2].set(title="Straight grooves, 1,000 A/m", ylabel="Growth rate (1/ns)")
        for a in ax:
            a.set(xlabel="Cell size (µm)", xlim=(0, 10.8), xticks=[0, 2.5, 5, 7.5, 10])
            a.set_ylim(0, 1.12 * a.get_ylim()[1])
            a.grid(axis="y", lw=.4, color="#DDDDDD")
            a.set_axisbelow(True)
        fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
        fig.savefig(os.path.join(RESULTS, "spr_mesh.png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("run")
    one.add_argument("mesh", type=float, choices=[10, 5, 3.33, 2.5])
    one.add_argument("walls", choices=["conformal", "staircase"])
    one.add_argument("current", type=float)
    one.add_argument("--shape", choices=["reentrant", "straight"], default="reentrant")
    one.add_argument("--time-ps", type=float, default=300)
    sub.add_parser("summary")
    args = parser.parse_args()
    if args.action == "run":
        run(10 / 3 if args.mesh == 3.33 else args.mesh, args.walls, args.current, args.shape, args.time_ps * 1e-12)
    else:
        print(json.dumps(summary()["start_current"], indent=1))
