"""Conformal walls against exact solutions (curved walls, wall loss, SCL emission, RZ).

    python benchmarks/bench_conformal.py                # all, about four minutes
    python benchmarks/bench_conformal.py cavity_zy      # one of: capacitor, cavity_zy, cavity_rz, materials, diode
"""
import json
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, jnp_zeros, jv, jvp, yv, yvp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from picstudio import constants as C                      # noqa: E402
from picstudio.core.simulation import Simulation          # noqa: E402
from picstudio.model import model as M                    # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def base(n, half, geometry="2D-ZY", treatment="conformal", **sim):
    """Square domain of half-width ``half`` around the origin (RZ: its upper half)."""
    rz = geometry == "2D-RZ"
    m = M.new_model(geometry, "electromagnetic")
    m["simulation"].update(dict(em_conductors="pec only", initial_field="none", wall_treatment=treatment), **sim)
    m["parallel"].update(mode="serial")
    m["domain"].update(z_min=str(-half), z_max=str(half), nz=str(n), y_min="0" if rz else str(-half),
                       y_max=str(half), ny=str(n // 2 if rz else n))
    for side in m["boundaries"].values():
        side.update(field="conductor", particles="absorb")
    if rz:
        m["boundaries"]["y_min"].update(field="axis")
    m["species"] = [{"name": "electrons", "preset": "electron"}]
    return m


def block(half, **kw):
    return dict(dict(name="Block", shape="rectangle", material="conductor", z0=str(-2 * half), z1=str(2 * half),
                     y0=str(-2 * half), y1=str(2 * half)), **kw)


def simulation(m, log=None):
    return Simulation(m, backend="cpu", write_output=False, log=log or (lambda _: None))


# --------------------------------------------------------------------------- electrostatics
def capacitor(sizes=(24, 48, 96)):
    """Concentric circles (ZY: coaxial line, RZ: spheres) with a DC bias: charge on the inner electrode."""
    a, b, V = 1e-3, 2.5e-3, 1000.0
    exact = {"2D-ZY": 2 * np.pi * C.eps0 * V / np.log(b / a), "2D-RZ": 4 * np.pi * C.eps0 * V / (1 / a - 1 / b)}
    rows = []
    for geometry in exact:
        for eps_r in (1, 4):
            for n in sizes:
                m = base(n, 2.77e-3, geometry, em_conductors="rf-compatible dc bias")
                outer = dict(zc="0", yc="0", radius=str(b), shape="circle")
                m["objects"] = [block(2.77e-3), dict(name="gap", material="vacuum", **outer)]
                if eps_r != 1:
                    m["objects"].append(dict(name="fill", material="dielectric", eps_r=str(eps_r), **outer))
                m["objects"].append(dict(name="inner", shape="circle", material="conductor", zc="0", yc="0",
                                         radius=str(a), voltage=str(V)))
                m["emitters"] = []
                sim = simulation(m)
                k = [c["name"] for c in sim.mats.conductors].index("inner")
                q = sim.statics.flux_from(k, sim.yee.static0, sim.yee.static1)
                rows.append(dict(test="capacitor", geometry=geometry, eps_r=eps_r, cells_per_gap=(b - a) / sim.grid.dz,
                                 error_percent=100 * (q / (eps_r * exact[geometry]) - 1)))
    return rows


# --------------------------------------------------------------------------- cavities
def ring(sim, mode, periods, f0):
    """Frequency and Q of a cavity mode: project B2 on the mode and fit a damped oscillation."""
    w = mode * sim.yee.active
    signal = []
    steps = int(periods / f0 / sim.dt)
    for _ in range(steps):
        sim.step()
        signal.append(float(np.sum(sim.yee.B2 * w)))
    s = np.array(signal)
    # x[n+1] + x[n-1] r^2 = 2 r cos(w dt) x[n]
    k = max(1, int(0.2 / f0 / sim.dt))
    A = np.c_[s[k:-k], -s[:-2 * k]]
    (p, q), *_ = np.linalg.lstsq(A, s[2 * k:], rcond=None)
    r = np.sqrt(q)
    omega = np.arccos(p / (2 * r)) / (k * sim.dt)
    alpha = -np.log(r) / (k * sim.dt)
    return omega / (2 * np.pi), omega / (2 * alpha) if alpha > 0 else np.inf


def wall_loss(x, m_term, radius, sigma, share=1.0):
    """Exact complex frequency of a circular / spherical cavity mode with a small surface impedance:
    (f, Q) with Z = (1 - i) sqrt(w mu0 / 2 sigma)."""
    w0 = C.c * x / radius
    w = complex(w0)
    for _ in range(50):
        Z = (1 - 1j) * np.sqrt(w.real * C.mu0 / (2 * sigma)) * share
        # first order: k' R = x - i Z / eta0 / (1 - m_term / x^2)
        w = w0 * (1 - 1j * Z / (C.mu0 * C.c) / (x * (1 - m_term / x ** 2)))
    return w.real / (2 * np.pi), -w.real / (2 * w.imag)


def cavity_zy(sizes=(24, 48, 96), periods=12):
    """Circular vacuum region in metal, dipole and ring modes; lossless, lossy and half-lossy walls."""
    R, sigma = 1e-3, 5.8e5
    x1, x0 = jnp_zeros(1, 1)[0], jnp_zeros(0, 1)[0]
    rows = []
    for label, order, x in (("dipole", 1, x1), ("ring", 0, x0)):
        for wall in ("lossless", "copper-like", "half copper-like", "two conductivities"):
            if wall not in ("lossless", "copper-like") and label == "dipole":
                continue
            for treatment in ("conformal", "staircase"):
                if treatment == "staircase" and wall not in ("lossless", "copper-like"):
                    continue
                for n in sizes:
                    half = 1.13e-3
                    m = base(n, half, treatment=treatment)
                    metal = dict(material="surface_impedance", surface_sigma=str(sigma))
                    left = dict(z1="0", name="Left")
                    m["objects"] = {
                        "lossless": [block(half)], "copper-like": [block(half, **metal)],
                        "half copper-like": [block(half), block(half, **metal, **left)],
                        "two conductivities": [block(half, **metal), block(half, **dict(
                            metal, surface_sigma=str(sigma / 9)), **left)]}[wall]
                    m["objects"].append(dict(name="Cavity", shape="circle", material="vacuum", zc="0", yc="0",
                                             radius=str(R)))
                    # keep the general solver also where the older closed solver would apply
                    m["emitters"] = [dict(name="off", species="electrons", model="photo", current_density="0",
                                          surface="object", object="Block")] if treatment == "conformal" else []
                    sim = simulation(m)
                    if treatment == "conformal":
                        assert sim.open_cut is not None
                    g = sim.grid
                    Z, Y = g.cell_centers()
                    r, th = np.hypot(Z, Y), np.arctan2(Y, Z)
                    mode = (j0(x * r / R) if order == 0 else jv(1, x * r / R) * np.cos(th)) * (r < R)
                    sim.yee.B2[:] = 1e-3 * mode * (sim.yee.active if treatment == "conformal" else 1)
                    if treatment == "staircase":
                        sim.yee.active = 1
                    share = {"half copper-like": .5, "two conductivities": 2.}.get(wall, 1.)
                    f_exact, Q_exact = ((C.c * x / (2 * np.pi * R), np.inf) if wall == "lossless" else
                                        wall_loss(x, order ** 2, R, sigma, share))
                    f, Q = ring(sim, mode, periods, f_exact)
                    rows.append(dict(test="cavity_zy", mode=label, wall=wall, treatment=treatment,
                                     cells_per_radius=R / g.dz, f_error_percent=100 * (f / f_exact - 1),
                                     Q=Q, Q_exact=Q_exact, Q_error_percent=100 * (Q / Q_exact - 1)
                                     if np.isfinite(Q_exact) else None))
    return rows


def cavity_rz(sizes=(24, 48, 96), periods=12):
    """Spherical cavity, lowest TM mode."""
    R, sigma, x = 1e-3, 5.8e5, 2.743707269992265
    rows = []
    for wall in ("lossless", "copper-like"):
        for n in sizes:
            half = 1.13e-3
            m = base(n, half, "2D-RZ")
            m["objects"] = [block(half, **(dict(material="surface_impedance", surface_sigma=str(sigma))
                                           if wall != "lossless" else {})),
                            dict(name="Cavity", shape="circle", material="vacuum", zc="0", yc="0", radius=str(R))]
            sim = simulation(m)
            g = sim.grid
            Z, Y = g.cell_centers()
            r = np.hypot(Z, Y)
            kr = x * r / R
            mode = (np.sin(kr) / kr ** 2 - np.cos(kr) / kr) * Y / r * (r < R)
            sim.yee.B2[:] = 1e-3 * mode * sim.yee.active
            f_exact, Q_exact = ((C.c * x / (2 * np.pi * R), np.inf) if wall == "lossless" else
                                wall_loss(x, 2, R, sigma))
            f, Q = ring(sim, mode * Y, periods, f_exact)
            rows.append(dict(test="cavity_rz", wall=wall, cells_per_radius=R / g.dz,
                             f_error_percent=100 * (f / f_exact - 1), Q=Q, Q_exact=Q_exact,
                             Q_error_percent=100 * (Q / Q_exact - 1) if np.isfinite(Q_exact) else None))
    return rows


def rod_mode(order, a, R, eps, mu, sigma, guess):
    """Circular cavity (radius R) with a round rod (radius a): complex angular frequency and H(r)."""
    def parts(w):
        e1 = eps + 1j * sigma / (w * C.eps0)
        k1, k0 = w / C.c * np.sqrt(e1 * mu + 0j), w / C.c
        # H = J_m(k0 r) Y_m'(k0 R) - Y_m(k0 r) J_m'(k0 R) outside, amp J_m(k1 r) inside
        jr, yr = jvp(order, k0 * R), yvp(order, k0 * R)
        outside = lambda r: jv(order, k0 * r) * yr - yv(order, k0 * r) * jr                   # noqa: E731
        slope = k0 * (jvp(order, k0 * a) * yr - yvp(order, k0 * a) * jr)
        return e1, k1, outside, slope

    def mismatch(w):
        e1, k1, outside, slope = parts(w)
        return slope * jv(order, k1 * a) - k1 * jvp(order, k1 * a) / e1 * outside(a)
    w = complex(guess)
    for _ in range(100):
        h = 1e-6 * w
        step = mismatch(w) * 2 * h / (mismatch(w + h) - mismatch(w - h))
        w -= step
        if abs(step) < 1e-13 * abs(w):
            break
    _, k1, outside, _ = parts(w.real)
    amp = outside(a) / jv(order, k1 * a)
    return w, lambda r: np.real(np.where(r < a, amp * jv(order, k1 * np.minimum(r, a)), outside(np.maximum(r, a))))


MATERIAL_CASES = {
    "dielectric eps_r=4": (dict(material="dielectric", eps_r="4"), 4, 1, 0.),
    "dielectric eps_r=10": (dict(material="dielectric", eps_r="10"), 10, 1, 0.),
    "macroscopic mu_r=3": (dict(material="macroscopic", eps_r="1", mu_r="3", macro_sigma="0"), 1, 3, 0.),
    "macroscopic eps_r=4 mu_r=2 sigma": (dict(material="macroscopic", eps_r="4", mu_r="2", macro_sigma="1"), 4, 2, 1.),
    "lossy sigma": (dict(material="lossy", loss_spec="conductivity", sigma="0.5"), 1, 1, .5),
}


def materials(sizes=(24, 48, 96), periods=12):
    """Round rod of each volume material in a round lossless cavity, conformal and stair-step."""
    R, a = 1e-3, 0.55e-3
    rows = []
    for label, (settings, eps, mu, sigma) in MATERIAL_CASES.items():
        for mode_name, order, x in (("dipole", 1, jnp_zeros(1, 1)[0]), ("ring", 0, jnp_zeros(0, 1)[0])):
            # follow the empty-cavity mode while the rod is switched on
            w = C.c * x / R
            for s in np.linspace(0, 1, 21)[1:]:
                w, H = rod_mode(order, a, R, 1 + s * (eps - 1), 1 + s * (mu - 1), s * sigma, w)
            f_exact, Q_exact = w.real / (2 * np.pi), (-w.real / (2 * w.imag) if sigma else np.inf)
            for treatment in ("conformal", "staircase"):
                for n in sizes:
                    half = 1.13e-3
                    m = base(n, half, treatment=treatment)
                    m["objects"] = [block(half), dict(name="Cavity", shape="circle", material="vacuum", zc="0", yc="0",
                                                      radius=str(R)),
                                    dict(name="Rod", shape="circle", zc="0", yc="0", radius=str(a), **settings)]
                    sim = simulation(m)
                    g = sim.grid
                    Z, Y = g.cell_centers()
                    r = np.hypot(Z, Y)
                    mode = H(np.minimum(r, R)) * (r < R) * (1 if order == 0 else np.cos(np.arctan2(Y, Z)))
                    mode = mode / abs(mode).max()
                    if treatment == "staircase":
                        sim.yee.active = 1
                    sim.yee.B2[:] = 1e-3 * mode * np.where(r < a, mu, 1) * sim.yee.active
                    f, Q = ring(sim, mode, periods, f_exact)
                    rows.append(dict(test="materials", material=label, mode=mode_name, treatment=treatment,
                                     cells_per_radius=a / g.dz, f_exact=f_exact, f_error_percent=100 * (f / f_exact - 1),
                                     Q=Q, Q_exact=Q_exact, Q_error_percent=100 * (Q / Q_exact - 1) if sigma else None))
    return rows


# --------------------------------------------------------------------------- SCL diode
def scl_current(ratio, V, spherical):
    """Total relativistic space-charge-limited electron current between concentric electrodes with the
    cathode inside (radius 1, anode ``ratio``): per metre of length, or for the full sphere."""
    p = 2 if spherical else 1
    k = C.e / (C.me * C.c ** 2)

    def anode(I):
        # (r^p phi')' = I / (S eps0 v), S = 2 pi or 4 pi; start with the planar Child-Langmuir law
        S = 4 * np.pi if spherical else 2 * np.pi
        s0 = 1e-5
        J = I / S
        ph0 = (9 * J / (4 * C.eps0) / np.sqrt(2 * C.e / C.me)) ** (2 / 3) * s0 ** (4 / 3)

        def rhs(r, f):
            g = 1 + k * max(f[0], 1e-30)
            return [f[1] / r ** p, J / (C.eps0 * C.c * np.sqrt(1 - 1 / g ** 2))]
        y = solve_ivp(rhs, (1 + s0, ratio), [ph0, 4 / 3 * ph0 / s0], rtol=1e-9, atol=1e-9, method="LSODA")
        return y.y[0, -1]
    lo, hi = 1e-3, 1e6
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if anode(mid) < V else (lo, mid)
    return lo


DIODE = dict(a=1e-3, b=2.5e-3, V=2e4)


def diode_model(geometry, n):
    a, b, V = DIODE.values()
    half = 2.77e-3
    transit = 2.5 * (b - a) / (C.c * np.sqrt(1 - 1 / (1 + V * C.e / (C.me * C.c ** 2)) ** 2))
    m = base(n, half, geometry, em_conductors="held at their potentials", t_end=f"{3 * transit:.6g}")
    m["objects"] = [block(half, name="anode", voltage=str(V), record_current=True),
                    dict(name="gap", shape="circle", material="vacuum", zc="0", yc="0", radius=str(b)),
                    dict(name="cathode", shape="circle", material="conductor", zc="0", yc="0",
                         radius=str(a), voltage="0")]
    m["emitters"] = [dict(name="scl", species="electrons", model="scl", surface="object",
                          object="cathode", particles_per_cell="1")]
    return m


def diode(sizes=(24, 48)):
    """Cylindrical (ZY) and spherical (RZ) diodes with the round cathode inside, Gauss-law emission."""
    a, b, V = DIODE.values()
    rows = []
    for geometry in ("2D-ZY", "2D-RZ"):
        exact = scl_current(b / a, V, geometry == "2D-RZ") / (a if geometry == "2D-ZY" else 1.0)
        for n in sizes:
            for correction in (False, True):
                m = diode_model(geometry, n)
                m["emitters"][0]["near_cathode_correction"] = correction
                sim = simulation(m)
                collected = []
                for _ in range(sim.n_steps):
                    sim.coll_obj[:] = 0
                    sim.step()
                    collected.append(-sim.coll_obj[0] / sim.dt)      # electrons that reach the anode
                late = slice(int(.5 * len(collected)), None)
                net = np.mean(collected[late])
                rows.append(dict(test="diode", geometry=geometry, cells_per_gap=(b - a) / sim.grid.dz,
                                 correction=correction, exact=exact, current=net,
                                 error_percent=100 * (net / exact - 1), particles=int(sim.species[0].n)))
    return rows


TESTS = dict(capacitor=capacitor, cavity_zy=cavity_zy, cavity_rz=cavity_rz, materials=materials, diode=diode)


def main(names=()):
    rows = []
    for name in names or TESTS:
        for row in TESTS[name]():
            print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                            if v is not None), flush=True)
            rows.append(row)
    if not names:
        with open(os.path.join(RESULTS, "conformal_general.json"), "w") as f:
            json.dump(rows, f, indent=1, default=float)
            f.write("\n")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
