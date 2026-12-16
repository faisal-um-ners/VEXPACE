"""Passive frequency-resolved Poynting flux for planar EM power monitors.

Store only tangential E and B (or mu0 H for macroscopic media) on the
selected lines, at uniform time intervals. FFT *before* multiplying fields.
Temporary line traces are disk-backed; the final FFT processes spatial
blocks to avoid keeping a full time-by-boundary array in RAM.
"""
from __future__ import annotations

import csv
import tempfile

import numpy as np

from ..constants import mu0


def settings(model, ev):
    """Validate options and return evaluated monitor settings, or None."""
    specs = model.get("power_lines", [])
    for pl in specs:
        if pl.get("mode", "instantaneous") not in ("instantaneous", "spectral", "both"):
            raise ValueError("Unknown power monitor mode")
    selected = [p for p in specs if p.get("mode") in ("spectral", "both")]
    if not selected:
        return None
    sim, d, dom = model["simulation"], model["diagnostics"], model["domain"]
    if sim["solver"] != "electromagnetic" or sim["geometry"] != "2D-ZY":
        raise ValueError("Spectral power monitors currently require 2D-ZY electromagnetic runs.")
    every = ev.num(d["spectral_every"])
    start = ev.num(d["spectral_start"])
    end = ev.num(d["spectral_end"]) if str(d["spectral_end"]).strip() else None
    window = d["spectral_window"]
    if not np.isfinite(every) or every < 1 or every != int(every):
        raise ValueError("Spectral sampling interval must be a positive integer (steps).")
    if not np.isfinite(start) or start < 0 or (end is not None and
            (not np.isfinite(end) or end <= start)):
        raise ValueError("Spectral time window requires 0 <= start < end (or blank end).")
    if window not in ("hann", "rectangular"):
        raise ValueError("Spectral window must be hann or rectangular.")
    seen, lines = set(), []
    for pl in selected:
        name = str(pl["name"]).strip()
        if not name or name in seen or name == "total":
            raise ValueError("Spectral monitor names must be nonempty, unique, and not 'total'.")
        seen.add(name)
        orient, normal = pl["orientation"], pl["spectral_normal"]
        if orient not in ("z", "y") or normal not in ("positive", "negative"):
            raise ValueError(f"Invalid line orientation or outward normal for '{name}'.")
        pos = ev.num(pl["position"])
        a, b = sorted((ev.num(pl["start"]), ev.num(pl["end"])))
        cross = "y" if orient == "z" else "z"
        lo, hi = (ev.num(dom[f"{orient}_{q}"]) for q in ("min", "max"))
        amin, amax = (ev.num(dom[f"{cross}_{q}"]) for q in ("min", "max"))
        if not all(np.isfinite([pos, a, b])) or not (lo <= pos <= hi and amin <= a < b <= amax):
            raise ValueError(f"Spectral monitor '{name}' must be a nonzero line inside the domain.")
        lines.append(dict(name=name, orientation=orient, position=pos, start=a, end=b,
                          sign=1 if normal == "positive" else -1))
    return dict(every=int(every), start=start, end=end, window=window, lines=lines)


class _Line:
    def __init__(self, g, spec):
        self.spec = spec
        # Same grid-node convention as Simulation.power_through. Unlike the
        # instantaneous monitor, the explicitly chosen normal sets the sign.
        zline = spec["orientation"] == "z"
        axis, cross = (g.z, g.y) if zline else (g.y, g.z)
        i = min(max(int(round((spec["position"] - axis[0]) / (g.dz if zline else g.dy))), 0), len(axis)-1)
        mask = (cross >= spec["start"] - 1e-12) & (cross <= spec["end"] + 1e-12)
        self.s = cross[mask]
        if self.s.size < 2:
            raise ValueError(f"Spectral monitor '{spec['name']}' covers fewer than two grid nodes.")
        # Each point has (E_a, B_b, E_c, B_d), with S = (E_a B_b - E_c B_d)/mu0.
        # F ordering is (Ez,Ey,Ex,Bz,By,Bx).
        self.components = (2, 4, 1, 5) if zline else (0, 5, 2, 3)
        indices = np.flatnonzero(mask)
        self.iz = np.full(indices.shape, i) if zline else indices
        self.iy = indices if zline else np.full(indices.shape, i)
        self.position = float(axis[i])
        self.file = None

    def _write(self, data, inv_mu):
        if self.file is None:
            self.file = tempfile.TemporaryFile()
        if inv_mu is not None:
            data[:, 1::2] *= inv_mu[self.iz, self.iy, None]
        # No full-field snapshots, no change to the fields used by the solver.
        data.astype(np.float64, copy=False).tofile(self.file)

    def sample(self, fields, inv_mu):
        self._write(np.stack([fields[c, self.iz, self.iy] for c in self.components],
                             axis=-1), inv_mu)

    def sample_cpu_yee(self, yee, inv_mu):
        # Same nodal interpolation as fdtd_kernels.nodal, but only at the line
        # points. Avoid an extra full-grid interpolation on every CPU sample.
        i, j = self.iz, self.iy
        nz, ny = yee.B2.shape
        im = np.where(i == 0, nz - 1 if yee.pz else 0, i - 1)
        ip = np.where(i == nz, 0 if yee.pz else nz - 1, i)
        jm = np.where(j == 0, ny - 1 if yee.py else 0, j - 1)
        jp = np.where(j == ny, 0 if yee.py else ny - 1, j)
        ex = yee.E2[i, j]
        bx = .25 * (yee.B2[im, jm] + yee.B2[ip, jm] +
                    yee.B2[im, jp] + yee.B2[ip, jp])
        if self.spec["orientation"] == "z":
            ey = .5 * (yee.E1[i, jm] + yee.E1[i, jp])
            by = .5 * (yee.B1[im, j] + yee.B1[ip, j])
            data = np.stack((ex, by, ey, bx), axis=-1)
        else:
            ez = .5 * (yee.E0[im, j] + yee.E0[ip, j])
            bz = .5 * (yee.B0[i, jm] + yee.B0[i, jp])
            data = np.stack((ez, bx, ex, bz), axis=-1)
        self._write(data, inv_mu)

    def spectrum(self, n, window):
        self.file.flush()
        trace = np.memmap(self.file, dtype=np.float64, mode="r", shape=(n, len(self.s), 4))
        try:
            return flux_bins(trace, self.s, window, self.spec["sign"])
        finally:
            del trace

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def flux_bins(trace, s, window="hann", sign=1):
    """One-sided AC cross-power per DFT bin (W/m), including signed inward flux.

    trace shape (sample, spatial point, 4), tangential (E_a,B_b,E_c,B_d).
    Subtract temporal DC at each point. With rectangular window the bin sum
    equals the integrated mean AC Poynting flux exactly (Parseval).
    Hann uses mean-square window normalization, so sum the complete peak's
    bins rather than comparing a single bin for off-bin tones.
    """
    n, ns, nc = trace.shape
    if n < 4 or ns < 2 or nc != 4 or len(s) != ns or window not in ("hann", "rectangular"):
        raise ValueError("Need at least four uniform time samples and two line points.")
    w = np.hanning(n) if window == "hann" else np.ones(n)
    scale = np.full(n // 2 + 1, 2.0 / (n * np.dot(w, w) * mu0))
    scale[0] *= 0.5
    if n % 2 == 0:
        scale[-1] *= 0.5  # DC and Nyquist are not doubled
    weights = np.zeros(ns)
    ds = np.diff(s)
    weights[:-1] += ds / 2
    weights[1:] += ds / 2
    # Limit temporary FFT memory by splitting the spatial dimension.
    block = max(1, (16 * 1024**2) // (n * 4 * 8))
    result = np.zeros_like(scale)
    for j in range(0, ns, block):
        x = np.array(trace[:, j:j+block, :], dtype=float, copy=True)
        x -= x.mean(axis=0)
        x *= w[:, None, None]
        f = np.fft.rfft(x, axis=0)
        cross = (f[..., 0] * f[..., 1].conj() -
                 f[..., 2] * f[..., 3].conj()).real
        result += cross @ weights[j:j+block]
    return sign * scale * result


def write_csv(path, data):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frequency_Hz", "total_W_per_m_per_bin"] +
                        [f"{name}_W_per_m_per_bin" for name in data["names"]])
        writer.writerows(np.column_stack((data["frequency_Hz"], data["total_W_m"],
                                         data["power_W_m"])))


class SpectralPower:
    def __init__(self, sim, config):
        self.sim = sim
        self.config = config
        self.lines = [_Line(sim.grid, spec) for spec in config["lines"]]
        self.n = 0
        self.last_step = -1
        self.first_step = None
        self.fields = None

    def sample(self):
        sim, cfg = self.sim, self.config
        s = sim.step_count
        # Use integer steps, not accumulated t, for a uniformly sampled FFT.
        t = s * sim.dt
        if (s == self.last_step or s % cfg["every"] or
                t < cfg["start"] - sim.dt * 1e-8 or
                (cfg["end"] is not None and t > cfg["end"] + sim.dt * 1e-8)):
            return
        # Raw synchronized Yee fields, as in instantaneous power_through:
        # exclude separately applied fields, DC electrodes and gather smoothing.
        inv_mu = sim.yee.inv_mu_node if getattr(sim.yee, "macro", False) else None
        if sim.gpu is None:
            for line in self.lines:
                line.sample_cpu_yee(sim.yee, inv_mu)
        else:
            # Reuse the existing GPU nodal conversion (no new untested device
            # kernels); only selected line samples are retained on disk.
            if self.fields is None:
                self.fields = np.empty_like(sim.F)
            sim.yee.nodal(self.fields)
            for line in self.lines:
                line.sample(self.fields, inv_mu)
        if self.first_step is None:
            self.first_step = s
        self.last_step = s
        self.n += 1

    def finish(self):
        try:
            if self.n < 4:
                self.sim.log("Spectral power: fewer than four samples; no spectrum saved.")
                return
            dt = self.sim.dt * self.config["every"]
            power = np.column_stack([line.spectrum(self.n, self.config["window"])
                                     for line in self.lines])
            data = dict(frequency_Hz=np.fft.rfftfreq(self.n, dt), power_W_m=power,
                        total_W_m=power.sum(axis=1),
                        names=np.array([line.spec["name"] for line in self.lines]),
                        normal=np.array([line.spec["sign"] for line in self.lines]),
                        orientation=np.array([line.spec["orientation"] for line in self.lines]),
                        position_m=np.array([line.position for line in self.lines]),
                        start_m=np.array([line.s[0] for line in self.lines]),
                        end_m=np.array([line.s[-1] for line in self.lines]),
                        dt_s=dt, n_samples=self.n, window=self.config["window"],
                        start_s=self.first_step * self.sim.dt, end_s=self.last_step * self.sim.dt)
            self.sim.out.save_npz("", "spectral_power.npz", data)
            import os
            if self.sim.out.enabled:
                write_csv(os.path.join(self.sim.out_dir, "spectral_power.csv"), data)
            self.sim.log(f"Spectral power: {self.n} samples, df={1/(self.n*dt):.4g} Hz, "
                         f"Nyquist={.5/dt:.4g} Hz; saved signed AC flux per bin.")
        finally:
            for line in self.lines:
                line.close()
            self.fields = None
