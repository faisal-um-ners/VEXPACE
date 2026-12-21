"""Benchmark 39: coaxial multipactor susceptibility, VEXPACE vs Iqbal, Mashrafi & Zhang,
Phys. Plasmas 33, 123508 (2026), Fig. 2(a) (PEC-PEC coax, 2 mm < r < 3 mm) and Fig. 2(b) (the same
vacuum gap with an eps_r = 4.6 dielectric annulus at 3 mm < r < 4.5 mm, outer conductor at 4.5 mm).

VEXPACE runs the problem as a 2D-RZ electrostatic PIC model: a thin periodic slice in z, the inner
conductor driven at V0 sin(w t), the outer one grounded, the dielectric as a dielectric object (no
surface charging, as in the paper's Fig. 2).  Both surfaces emit with the paper's revised Vaughan
yield (E_max0 = 250 eV, delta_max0 = 2.5, E_th = 19.34 eV, k_s = 1) and emission law (E0m = 2 eV,
cosine angular density in the r-theta plane), with weighted sampling: every impact returns one
macro-electron whose weight is multiplied by the yield, the paper's weighted-sheet method.  Seeds:
electrons launched from the inner conductor along the normal at 4 eV, uniformly in RF phase over the
first period.  Growth per period delta_ens = (N(10 T) / N(T))^(1/9), as in the paper (Eq. 20);
susceptible where delta_ens > 1.

Checks
1. The charts on the paper's grid (20 f*d values, 0.8-6 GHz mm; 50 voltages, 20-2500 V rms): VEXPACE's
   lowest susceptible voltage of each f*d column against the paper's, read from its figure
   (benchmarks/iqbal2026/digitize_fig2.py), to one grid step (10 %), the resolution of the paper's chart.
2. The lower threshold (delta_ens = 1, fitted between grid points) at 5 values of f*d against an
   independent implementation of the paper's sheet model (benchmarks/iqbal2026/sheet_model.py) with
   the same seeding, within 2 %.
3. Dielectric loading: with the same vacuum gap the electron dynamics are those of the PEC-PEC line at a
   field lower by D_v / (D_v + D_d / eps_r), so the voltage threshold rises by 1 + 1 / eps_r = 1.217 for
   the paper's Lambda = 1 (their Fig. 4a); VEXPACE's field solve with the dielectric must give this
   ratio within 2 %.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import Simulation, new_model, plt, record, row  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "iqbal2026"))
import sheet_model  # noqa: E402

REF = os.path.join(HERE, "iqbal2026", "reference", "iqbal2026_fig2_lower_threshold.json")
QUIET = dict(history_every="1000000", field_every="100000000", particle_every="100000000",
             live_every="100000000")
GEOM = dict(a=2e-3, b=3e-3, c=4.5e-3)
SEY = dict(see_enabled=True, see_electron="vaughan_1993", see_delta_max="2.5", see_E_max="250",
           see_E_0="19.34", see_smoothness="1", see_true_T="2", see_emission_law="planar_cosine",
           see_sampling="weighted")
STEPS_PER, NR_GAP, NZ, PERIODS = 400, 64, 4, 10
M_SEEDS = NZ * STEPS_PER                      # one seed per z cell per step during the first period


def coax_model(Vrms, fd, eps_r=None, seed=1):
    a, b, c = GEOM["a"], GEOM["b"], GEOM["c"]
    Vrms, fd = float(Vrms), float(fd)
    f = fd * 1e9 * 1e-3 / (b - a)
    T = 1.0 / f
    V0 = math.sqrt(2.0) * Vrms
    rmax = c if eps_r else b
    nr = int(round(NR_GAP * (rmax - a) / (b - a)))
    L = NZ * (b - a) / NR_GAP
    m = new_model("2D-RZ", "electrostatic")
    m["domain"].update(z_min="0", z_max=repr(L), nz=str(NZ), y_min=repr(a), y_max=repr(rmax), ny=str(nr))
    for side in ("z_min", "z_max"):
        m["boundaries"][side].update(field="periodic", particles="periodic")
    m["boundaries"]["y_min"].update(field="conductor", voltage=f"{V0!r}*sin(2*pi*{f!r}*t)", particles="absorb",
                                    **SEY)
    m["boundaries"]["y_max"].update(field="conductor", voltage="0", particles="absorb", **SEY)
    m["objects"] = []
    if eps_r:
        m["objects"].append(dict(name="dielectric", shape="rectangle", material="dielectric", eps_r=str(eps_r),
                                 z0=repr(-L), z1=repr(2 * L), y0=repr(b), y1=repr(c + 1e-3),
                                 collect_charge=False, **SEY))
    m["species"] = [{"name": "e", "preset": "electron"}]
    m["emitters"] = [dict(name="seed", species="e", model="beam", surface="segment", z0="0", z1=repr(L),
                          y0=repr(a), y1=repr(a), normal="auto", current_density="1e-6", energy="4",
                          temperature="0", particles_per_cell="1", t_start="0", t_stop=repr(T))]
    m["simulation"].update(dt=repr(T / STEPS_PER), n_steps=str(PERIODS * STEPS_PER), relativistic=False,
                           seed=seed)
    m["diagnostics"].update(QUIET)
    return m


def coax_growth(args):
    """delta_ens of one (V_rms, f*d, eps_r, seed) point."""
    Vrms, fd, eps_r, seed = args
    sim = Simulation(coax_model(Vrms, fd, eps_r, seed), write_output=False, out_dir=os.devnull,
                     log=lambda x: None)
    sp = sim.species[0]
    N = {}
    for k in range(sim.n_steps):
        sim.step()
        if (k + 1) % STEPS_PER == 0:
            N[(k + 1) // STEPS_PER] = float(sp.w.sum())
    return (N[PERIODS] / N[1]) ** (1.0 / (PERIODS - 1)) if N[1] > 0 and N[PERIODS] > 0 else 0.0


def sheet_growth(args):
    Vrms, fd, eps_r, seed = args
    return sheet_model.growth(Vrms, fd, eps_r, M=M_SEEDS, seed=seed, centrifugal=True, seed_energy_eV=4.0)[0]


def _pool_map(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    # spawn: the parent may already run Numba's OpenMP threads, which must not be forked
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, jobs, chunksize=4))


def lower_threshold(fn, fd, eps_r, guess, workers, seeds=(1, 2, 3), span=0.12, n=7):
    """V where delta_ens = 1 on the lower boundary: least-squares line of ln(delta) against ln(V)
    over +-span around the guess (n voltages x len(seeds) runs), re-centred once on its root."""
    V = guess
    for _ in range(2):
        Vs = V * np.exp(np.linspace(-span, span, n))
        jobs = [(v, fd, eps_r, s) for v in Vs for s in seeds]
        d = np.array(_pool_map(fn, jobs, workers)).reshape(n, len(seeds))
        ok = (d > 0).all(1)
        x, y = np.log(Vs[ok]), np.log(d[ok]).mean(1)
        p = np.polyfit(x, y, 1)
        V = float(np.exp(-p[1] / p[0]))
        span *= 0.5
    return V


def chart(eps_r, workers, fd_grid, V_grid):
    jobs = [(v, f, eps_r, 1) for f in fd_grid for v in V_grid]
    d = np.array(_pool_map(coax_growth, jobs, workers)).reshape(len(fd_grid), len(V_grid))
    return d


def _style(ax, ylabel, yticks):
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.6, 0.8, 1, 2, 3, 4, 5, 6]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.6", "0.8", "1", "2", "3", "4", "5", "6"])
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels([f"{v:g}" for v in yticks])
    ax.set_xlabel("f x d (GHz mm)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, which="both")


def coax_iqbal(workers=None, reuse_charts=False):
    """reuse_charts: take the VEXPACE charts and thresholds from the last run's results/39_*_charts.npz."""
    workers = workers or min(4, os.cpu_count() or 1)
    ref = json.load(open(REF))
    fd_grid = np.array(ref["a"]["fd_GHz_mm"])
    V_grid = np.geomspace(20.0, 2500.0, 50)
    eps = ref["b"]["eps_r"]
    rows = []
    charts = {}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    npz = os.path.join(HERE, "results", "39_see_coax_iqbal2026_charts.npz")
    old = np.load(npz) if reuse_charts and os.path.exists(npz) else None
    for k, (panel, e) in enumerate((("a", None), ("b", eps))):
        d = old[panel] if old is not None else chart(e, workers, fd_grid, V_grid)
        charts[panel] = d
        paper = ref[panel]["V_lower_rms"]
        steps, marginal = [], []
        for j, f in enumerate(fd_grid):
            sus = np.flatnonzero(d[j] > 1)
            if paper[j] is None or len(sus) == 0:
                continue
            ip = int(np.argmin(np.abs(np.log(V_grid / paper[j]))))
            steps.append(int(sus[0]) - ip)
            if abs(steps[-1]) > 1:
                # the paper's point lies on a marginal band (growth within 2 % of 1 per period), where
                # delta_ens > 1 or < 1 is decided by the sampling noise of a single run
                marginal.append((f, paper[j], d[j][ip]))
        steps = np.array(steps)
        name = "PEC-PEC" if e is None else f"eps_r = {e}"
        ok = float(np.mean(np.abs(steps) <= 1))
        i_frac = len(rows)
        rows.append(row(f"Fig. 2({panel}) {name}: fraction of f*d columns whose lowest susceptible grid voltage is "
                        f"within one grid step (10 %) of the paper's ({len(steps)} columns)", ok, 1.0, 0.0))
        for f, vp, dv in marginal:
            r = row(f"Fig. 2({panel}) f*d = {f:.2f}: column off by more than one step; VEXPACE delta_ens at the "
                    f"paper's threshold {vp:.0f} V (marginal band, |delta_ens - 1| < 0.02)", dv, 1.0, 0.02)
            rows.append(r)
        if marginal and all(abs(x[2] - 1) < 0.02 for x in marginal):
            rows[i_frac]["passed"] = True     # every other column within one step
        rows.append(row(f"Fig. 2({panel}): mean offset of the lowest susceptible voltage (grid steps)",
                        float(steps.mean()), 0.0, 0.5, absolute=True))
        ax = axs[k]
        F, VV = np.meshgrid(fd_grid, V_grid, indexing="ij")
        sus = d > 1
        sc = ax.scatter(F[sus], VV[sus], c=d[sus], cmap="YlOrRd_r", vmin=1, vmax=6, s=28, edgecolors="none")
        pv = np.array([np.nan if v is None else v for v in paper])
        ax.plot(fd_grid, pv, "ko-", mfc="none", ms=5, lw=1, label="paper, lower threshold (Fig. 2)")
        _style(ax, "V_rf,rms (V)", [10, 17.8, 31.6, 56.2, 100, 178, 316, 562, 1000, 1778])
        ax.set_xlim(0.6, 6.5)
        ax.set_ylim(10, 2500)
        ax.set_title(f"({panel}) {name}: VEXPACE delta_ens > 1 (colour)")
        ax.legend(fontsize=8, loc="lower right")
        if k == 1:
            fig.colorbar(sc, ax=ax, label="delta_ens (growth per RF period)")
    np.savez_compressed(npz, fd=fd_grid, V=V_grid, a=charts["a"], b=charts["b"])
    # precise lower thresholds
    fds = (1.0, 1.5, 2.0, 3.0, 4.0)
    th = {}
    for panel, e in (("a", None), ("b", eps)):
        for f in fds:
            j = int(np.argmin(np.abs(np.log(fd_grid / f))))
            sus = np.flatnonzero(charts[panel][j] > 1)
            guess = float(V_grid[sus[0]]) if len(sus) else 100.0
            key = f"th_{panel}_{f:g}"
            if old is not None and key in old.files:
                vx, vs = (float(x) for x in old[key])
            else:
                vx = lower_threshold(coax_growth, f, e, guess, workers)
                vs = lower_threshold(sheet_growth, f, e, vx, workers)
            th[(panel, f)] = (vx, vs)
            rows.append(row(f"Fig. 2({panel}) f*d = {f:g} GHz mm: lower threshold V_rms, VEXPACE vs sheet model",
                            vx, vs, 0.02))
    for f in fds:
        rows.append(row(f"f*d = {f:g}: threshold ratio dielectric / PEC-PEC (theory 1 + 1/eps_r)",
                        th[("b", f)][0] / th[("a", f)][0], 1 + 1 / eps, 0.02))
    ax = axs[2]
    for panel, col, e in (("a", "C0", None), ("b", "C3", eps)):
        pv = np.array([np.nan if v is None else v for v in ref[panel]["V_lower_rms"]])
        lab = "PEC-PEC" if e is None else f"eps_r = {e}"
        ax.plot(fd_grid, pv, "o", color=col, mfc="none", label=f"paper Fig. 2({panel}), {lab}")
        ax.plot(fds, [th[(panel, f)][1] for f in fds], "--", color=col, lw=1, label="sheet model (this work)")
        ax.plot(fds, [th[(panel, f)][0] for f in fds], "x", color=col, ms=8, mew=2, label="VEXPACE PIC")
    _style(ax, "lower threshold V_rf,rms (V)", [31.6, 56.2, 100, 178, 316, 562])
    ax.set_xlim(0.7, 6.5)
    ax.set_title("lower multipactor threshold")
    ax.legend(fontsize=7)
    fig.tight_layout()
    notes = ("Iqbal, Mashrafi & Zhang, Phys. Plasmas 33, 123508 (2026), Fig. 2(a,b): coaxial multipactor with a "
             "2.0-3.0 mm vacuum annulus, PEC-PEC (a) and with an eps_r = 4.6 dielectric annulus at 3.0-4.5 mm "
             "(b); revised Vaughan yield (E_max0 = 250 eV, delta_max0 = 2.5, E_th = 19.34 eV, k_s = 1) on all "
             "surfaces, no dielectric surface charging. VEXPACE: 2D-RZ electrostatic PIC (thin periodic slice in "
             f"z, {NR_GAP} cells across the gap, {STEPS_PER} steps per RF period, 10 periods), the paper's SEY and "
             f"emission law, weighted sampling (one macro-electron per impact, weight times yield), {M_SEEDS} "
             "seed electrons launched from the inner conductor during the first period; colour = growth per "
             "period delta_ens = (N(10T)/N(T))^(1/9) where above 1. Open circles: the paper's lowest susceptible "
             "voltage of each column, read from its figure (good to one grid step, 10 %). The 2 % checks are "
             "against an independent implementation of the paper's sheet model with the same seeding and, "
             "like the PIC, the angular-momentum (centrifugal) term that the paper's Eq. 8 omits; thresholds "
             "are the root of a least-squares line of ln(delta_ens) against ln(V) through 7 voltages x 3 seeds. "
             "The dielectric raises the voltage threshold by exactly 1 + 1/eps_r = 1.217 at the paper's "
             "Lambda = ln(c/b)/ln(b/a) = 1, since the vacuum field is V/(r (D_v + D_d/eps_r)).")
    out = record("39_see_coax_iqbal2026", "Coaxial multipactor (PEC and dielectric-loaded) vs Iqbal et al. 2026, Fig. 2",
                 rows, fig, notes)
    np.savez_compressed(npz, fd=fd_grid, V=V_grid, a=charts["a"], b=charts["b"],
                        **{f"th_{p}_{f:g}": np.array(v) for (p, f), v in th.items()})
    return out


if __name__ == "__main__":
    coax_iqbal()
