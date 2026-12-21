"""Compare the VEXPACE and WarpX 2D crossed-field diode runs.

Usage: python compare.py [vexpace_out] [warpx_zy.npz] [results_dir]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})

VX = sys.argv[1] if len(sys.argv) > 1 else "vexpace_out"
WXF = sys.argv[2] if len(sys.argv) > 2 else "warpx_zy.npz"
OUT = sys.argv[3] if len(sys.argv) > 3 else "results"
os.makedirs(OUT, exist_ok=True)

QE = 1.602176634e-19
wx = np.load(WXF)
cfg = json.loads(str(wx["cfg"]))
H = wx["hist"]                       # t, I_inj, I_cathode(abs), I_anode, N
tw, wc, wa, wn = H[:, 0], H[:, 2], H[:, 3], H[:, 4]
vh = np.genfromtxt(f"{VX}/history.csv", delimiter=",", names=True)
tv, vc, va, vn = vh["t"], np.abs(vh["I_cathode"]), np.abs(vh["I_anode"]), vh["N_electrons"]
Iemit = np.abs(vh["Iemit_cathode"][-1])
snaps = sorted(int(k[2:]) for k in wx.files if k.startswith("x_"))

def vx_part(tns):
    f = f"{VX}/particles/part_{int(round(tns*1e-9/2e-12)):07d}.npz"
    d = np.load(f); return d["electrons__z"], d["electrons__y"], d["electrons__u0"]

def vx_field(tns):
    f = f"{VX}/fields/field_{int(round(tns*1e-9/2e-12)):07d}.npz"
    d = np.load(f); return d["phi"], d["Ey"]           # (nz+1, ny+1), y periodic

def mode_power(F, axis):
    """F with y (periodic) along `axis`: power of each y-mode summed over z, the duplicated periodic node dropped."""
    F = np.moveaxis(F, axis, 0)
    if F.shape[0] in (101,):
        F = F[:-1]
    P = np.abs(np.fft.rfft(F - F.mean(axis=0), axis=0)) ** 2
    return P.sum(axis=1)

def dphi_rms(phi, axis):
    phi = np.moveaxis(phi, axis, 0)[:-1]
    return float(np.sqrt(np.mean((phi - phi.mean(axis=0)) ** 2)))

rows = []
for s in snaps:
    if s == 0: continue
    pv, eyv = vx_field(s)
    phw, exw = wx[f"phi_{s}"], wx[f"Ex_{s}"]
    mv, mw = mode_power(eyv, 1), mode_power(exw, 0)
    rows.append(dict(t_ns=s, dphi_rms_vexpace=dphi_rms(pv, 1), dphi_rms_warpx=dphi_rms(phw, 0),
                     mode_vexpace=int(np.argmax(mv[1:]) + 1), mode_warpx=int(np.argmax(mw[1:]) + 1)))

def window(t, x, a, b):
    k = (t >= a * 1e-9) & (t <= b * 1e-9); return float(np.mean(x[k]))
summ = {}
for a, b in ((0, 10), (10, 30), (30, 60), (60, 100), (50, 100)):
    summ[f"{a}-{b} ns"] = dict(
        cathode_return_vexpace=window(tv, vc, a, b) / Iemit, cathode_return_warpx=window(tw, wc, a, b) / Iemit,
        anode_vexpace=window(tv, va, a, b) / Iemit, anode_warpx=window(tw, wa, a, b) / Iemit,
        N_vexpace=window(tv, vn, a, b), N_warpx=window(tw, wn, a, b))
json.dump(dict(snapshots=rows, windows=summ, wall_warpx=float(wx["wall"]),
               wall_vexpace=json.load(open(f"{VX}/run_info.json")).get("wall_s")), open(f"{OUT}/compare.json", "w"), indent=1)

# currents
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
def smooth(x, n=10): return np.convolve(x, np.ones(n) / n, mode="same")
ax[0].plot(tv * 1e9, smooth(vc) * 1e3, lw=1, label="VEXPACE"); ax[0].plot(tw * 1e9, smooth(wc) * 1e3, lw=1, label="WarpX")
ax[0].axhline(Iemit * 1e3, color="0.5", ls="--", lw=0.8, label="emitted"); ax[0].set_ylabel("|I_cathode| return (mA/m)")
ax[1].plot(tv * 1e9, smooth(va) * 1e3, lw=1); ax[1].plot(tw * 1e9, smooth(wa) * 1e3, lw=1); ax[1].set_ylabel("|I_anode| (mA/m)")
ax[2].plot(tv * 1e9, vn / 1e3, lw=1); ax[2].plot(tw * 1e9, wn / 1e3, lw=1); ax[2].set_ylabel("macro-electrons (k)")
ax[2].set_xlabel("t (ns)"); ax[0].legend(loc="upper right")
for a in ax: a.grid(alpha=0.3)
ax[0].set_title("2D crossed-field diode, 200x100, 16 ppc, B = 1.2 B_H: currents (10-row running mean)")
fig.tight_layout(); fig.savefig(f"{OUT}/cmp_currents.png", dpi=130)

# phase space
show = [t for t in (2, 5, 10, 20, 30, 50, 80, 100) if t in snaps]
fig, ax = plt.subplots(2, len(show), figsize=(2.6 * len(show), 5.2), sharex=True, sharey=True)
for j, t in enumerate(show):
    z, y, uz = vx_part(t)
    ax[0, j].scatter(z * 1e3, uz / 1e6, s=0.2, lw=0, color="C0", rasterized=True)
    ax[1, j].scatter(wx[f"z_{t}"] * 1e3, wx[f"uz_{t}"] / 1e6, s=0.2, lw=0, color="C1", rasterized=True)
    ax[0, j].set_title(f"{t} ns")
    ax[1, j].set_xlabel("z (mm)")
ax[0, 0].set_ylabel("VEXPACE\nvz (Mm/s)"); ax[1, 0].set_ylabel("WarpX\nvz (Mm/s)")
for a in ax.flat: a.set_xlim(0, 1); a.set_ylim(-5, 5); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/cmp_phase.png", dpi=130)

# Ey maps
show = [t for t in (10, 20, 50, 100) if t in snaps]
fig, ax = plt.subplots(2, len(show), figsize=(3.2 * len(show), 5.0))
for j, t in enumerate(show):
    _, ey = vx_field(t); ex = wx[f"Ex_{t}"]
    v = max(np.abs(ey).max(), np.abs(ex).max()) / 1e3
    ax[0, j].imshow(ey.T / 1e3, origin="lower", extent=[0, 1, 0, 0.5], cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax[1, j].imshow(ex / 1e3, origin="lower", extent=[0, 1, 0, 0.5], cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax[0, j].set_title(f"Ey  {t} ns  (±{v:.2g} kV/m)"); ax[1, j].set_xlabel("z (mm)")
ax[0, 0].set_ylabel("VEXPACE\ny (mm)"); ax[1, 0].set_ylabel("WarpX\nx (mm)")
fig.tight_layout(); fig.savefig(f"{OUT}/cmp_Ey.png", dpi=130)

# overview for the README: currents (left, 1/3) and phase space (right, 2/3)
fig = plt.figure(figsize=(22, 8.5))
left, right = fig.subfigures(1, 2, width_ratios=[1, 2], wspace=0.02)
ax = left.subplots(3, 1, sharex=True)
ax[0].plot(tv * 1e9, smooth(vc) * 1e3, lw=1.3, label="VEXPACE"); ax[0].plot(tw * 1e9, smooth(wc) * 1e3, lw=1.3, label="WarpX")
ax[0].axhline(Iemit * 1e3, color="0.5", ls="--", lw=1, label="emitted"); ax[0].set_ylabel("|I_cathode|\n(mA/m)")
ax[1].plot(tv * 1e9, smooth(va) * 1e3, lw=1.3); ax[1].plot(tw * 1e9, smooth(wa) * 1e3, lw=1.3); ax[1].set_ylabel("|I_anode|\n(mA/m)"); ax[1].set_ylim(-1, 1)
ax[2].plot(tv * 1e9, vn / 1e6, lw=1.3); ax[2].plot(tw * 1e9, wn / 1e6, lw=1.3); ax[2].set_ylabel("macro-e⁻ (M)")
ax[2].set_xlabel("t (ns)"); ax[0].legend(loc="lower right", fontsize=12)
for a in ax: a.grid(alpha=0.3)
left.subplots_adjust(left=0.2, right=0.97)
left.suptitle("Currents and particles, vacuum")
show = [t for t in (2, 5, 10, 20, 50, 100) if t in snaps]
ax = right.subplots(2, len(show), sharex=True, sharey=True)
for j, t in enumerate(show):
    z, y, uz = vx_part(t)
    ax[0, j].scatter(z * 1e3, uz / 1e6, s=0.3, lw=0, color="C0", rasterized=True)
    ax[1, j].scatter(wx[f"z_{t}"] * 1e3, wx[f"uz_{t}"] / 1e6, s=0.3, lw=0, color="C1", rasterized=True)
    ax[0, j].set_title(f"{t} ns"); ax[1, j].set_xlabel("z (mm)")
ax[0, 0].set_ylabel("VEXPACE\nvz (Mm/s)"); ax[1, 0].set_ylabel("WarpX\nvz (Mm/s)")
for a in ax.flat: a.set_xlim(0, 1); a.set_ylim(-5, 5); a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.grid(alpha=0.3)
right.subplots_adjust(left=0.07, right=0.99, wspace=0.12)
right.suptitle("Electron phase space z–vz")
fig.savefig(f"{OUT}/cmp_overview.png", dpi=110, bbox_inches="tight")
print(json.dumps(dict(snapshots=rows, windows=summ), indent=1))
