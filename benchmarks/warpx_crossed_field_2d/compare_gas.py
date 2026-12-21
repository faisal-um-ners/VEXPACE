"""Compare the VEXPACE and WarpX 2D crossed-field diode runs with an argon background (MCC).

Usage: python compare_gas.py [vexpace_out] [warpx_zy_gas.npz] [results_dir]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})

VX = sys.argv[1] if len(sys.argv) > 1 else "vexpace_gas_out"
WXF = sys.argv[2] if len(sys.argv) > 2 else "warpx_zy_gas.npz"
OUT = sys.argv[3] if len(sys.argv) > 3 else "results_gas"
os.makedirs(OUT, exist_ok=True)

wx = np.load(WXF)
cfg = json.loads(str(wx["cfg"]))
dt = cfg["dt"]
H = wx["hist"]          # t, I_inj, e->cathode, e->anode, N_e, ion->cathode, ion->anode, N_ion  (A/m, charge magnitudes)
tw = H[:, 0]
# net conventional current collected by each electrode (A/m): electrons negative, ions positive
wc, wa = -H[:, 2] + H[:, 5], -H[:, 3] + H[:, 6]
wne, wni = H[:, 4], H[:, 7]
vh = np.genfromtxt(f"{VX}/history.csv", delimiter=",", names=True)
tv, vc, va = vh["t"], vh["I_cathode"], vh["I_anode"]
vne, vni = vh["N_electrons"], vh["N_Ar"] if "N_Ar" in vh.dtype.names else vh[vh.dtype.names[4]]
Iemit = abs(vh["Iemit_cathode"][-1])
t_end = min(tv[-1], tw[-1])
snaps = sorted(int(k[2:]) for k in wx.files if k.startswith("x_") and int(k[2:]) * 1e-9 <= t_end + 1e-12)


def vx_part(tns, sp="electrons"):
    d = np.load(f"{VX}/particles/part_{int(round(tns * 1e-9 / dt)):07d}.npz")
    return d[f"{sp}__z"], d[f"{sp}__u0"]


def window(t, x, a, b):
    k = (t >= a * 1e-9) & (t <= b * 1e-9)
    return float(np.mean(x[k]))


summ = {}
for a, b in ((0, 10), (10, 20), (20, 30), (30, 40)):
    summ[f"{a}-{b} ns"] = dict(
        anode_vexpace=window(tv, va, a, b) / Iemit, anode_warpx=window(tw, wa, a, b) / Iemit,
        cathode_vexpace=window(tv, vc, a, b) / Iemit, cathode_warpx=window(tw, wc, a, b) / Iemit,
        Ne_vexpace=window(tv, vne, a, b), Ne_warpx=window(tw, wne, a, b),
        Ni_vexpace=window(tv, vni, a, b), Ni_warpx=window(tw, wni, a, b))
mcc = json.load(open(f"{VX}/mcc_summary.json"))
json.dump(dict(windows=summ, t_end_ns=t_end * 1e9, vexpace_mcc_macro_events=mcc.get("macro_events"),
               note="currents: net conventional current collected / emitted current; negative = electrons in"),
          open(f"{OUT}/compare_gas.json", "w"), indent=1)


def smooth(x, n=10):
    return np.convolve(x, np.ones(n) / n, mode="same")


fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
edge = 5 * cfg["n_hist"] * dt             # half the running-mean window: drop the smoothed end point
k = tv <= t_end - edge
kw = tw <= t_end - edge
ax[0].plot(tv[k] * 1e9, smooth(vc)[k] * 1e3, lw=1, label="VEXPACE")
ax[0].plot(tw[kw] * 1e9, smooth(wc)[kw] * 1e3, lw=1, label="WarpX")
ax[0].set_ylabel("I_cathode (mA/m)")
ax[0].legend(loc="upper right")
ax[1].plot(tv[k] * 1e9, smooth(va)[k] * 1e3, lw=1)
ax[1].plot(tw[kw] * 1e9, smooth(wa)[kw] * 1e3, lw=1)
ax[1].set_ylabel("I_anode (mA/m)")
ax[2].plot(tv[k] * 1e9, vne[k] / 1e6, lw=1, color="C0", label="e⁻")
ax[2].plot(tw[kw] * 1e9, wne[kw] / 1e6, lw=1, color="C1")
ax[2].plot(tv[k] * 1e9, vni[k] / 1e6, lw=1, ls="--", color="C0", label="Ar⁺")
ax[2].plot(tw[kw] * 1e9, wni[kw] / 1e6, lw=1, ls="--", color="C1")
ax[2].set_ylabel("macro-particles (M)")
ax[2].legend(loc="upper left")
ax[2].set_xlabel("t (ns)")
for a in ax:
    a.grid(alpha=0.3)
ax[0].set_title("2D crossed-field diode, Ar 100 mTorr, 200x100, 16 ppc, B = 1.2 B_H (10-row running mean)")
fig.tight_layout()
fig.savefig(f"{OUT}/cmp_gas_currents.png", dpi=130)

show = [t for t in (2, 5, 10, 20, 30, 40) if t in snaps]
fig, ax = plt.subplots(2, len(show), figsize=(2.6 * len(show), 5.2), sharex=True, sharey=True)
for j, t in enumerate(show):
    z, uz = vx_part(t)
    s = np.random.default_rng(0).choice(len(z), min(len(z), 60000), replace=False)
    ax[0, j].scatter(z[s] * 1e3, uz[s] / 1e6, s=0.2, lw=0, color="C0", rasterized=True)
    ax[1, j].scatter(wx[f"z_{t}"] * 1e3, wx[f"uz_{t}"] / 1e6, s=0.2, lw=0, color="C1", rasterized=True)
    ax[0, j].set_title(f"{t} ns")
    ax[1, j].set_xlabel("z (mm)")
ax[0, 0].set_ylabel("VEXPACE\nvz (Mm/s)")
ax[1, 0].set_ylabel("WarpX\nvz (Mm/s)")
for a in ax.flat:
    a.set_xlim(0, 1)
    a.set_ylim(-8, 8)
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/cmp_gas_phase.png", dpi=130)

# overview for the README: currents (left, 1/3) and phase space (right, 2/3)
fig = plt.figure(figsize=(22, 8.5))
left, right = fig.subfigures(1, 2, width_ratios=[1, 2], wspace=0.02)
ax = left.subplots(3, 1, sharex=True)
ax[0].plot(tv[k] * 1e9, smooth(vc)[k] * 1e3, lw=1.3, label="VEXPACE")
ax[0].plot(tw[kw] * 1e9, smooth(wc)[kw] * 1e3, lw=1.3, label="WarpX")
ax[0].set_ylabel("I_cathode\n(mA/m)"); ax[0].legend(loc="lower right", fontsize=12)
ax[1].plot(tv[k] * 1e9, smooth(va)[k] * 1e3, lw=1.3); ax[1].plot(tw[kw] * 1e9, smooth(wa)[kw] * 1e3, lw=1.3)
ax[1].set_ylabel("I_anode\n(mA/m)")
ax[2].plot(tv[k] * 1e9, vne[k] / 1e6, lw=1.3, color="C0", label="e⁻")
ax[2].plot(tw[kw] * 1e9, wne[kw] / 1e6, lw=1.3, color="C1")
ax[2].plot(tv[k] * 1e9, vni[k] / 1e6, lw=1.3, ls="--", color="C0", label="Ar⁺")
ax[2].plot(tw[kw] * 1e9, wni[kw] / 1e6, lw=1.3, ls="--", color="C1")
ax[2].set_ylabel("macro-particles\n(M)"); ax[2].legend(loc="upper left", fontsize=12); ax[2].set_xlabel("t (ns)")
for a in ax: a.grid(alpha=0.3)
left.subplots_adjust(left=0.2, right=0.97)
left.suptitle("Currents and particles, Ar 100 mTorr")
ax = right.subplots(2, len(show), sharex=True, sharey=True)
for j, t in enumerate(show):
    z, uz = vx_part(t)
    s = np.random.default_rng(0).choice(len(z), min(len(z), 60000), replace=False)
    ax[0, j].scatter(z[s] * 1e3, uz[s] / 1e6, s=0.3, lw=0, color="C0", rasterized=True)
    ax[1, j].scatter(wx[f"z_{t}"] * 1e3, wx[f"uz_{t}"] / 1e6, s=0.3, lw=0, color="C1", rasterized=True)
    ax[0, j].set_title(f"{t} ns"); ax[1, j].set_xlabel("z (mm)")
ax[0, 0].set_ylabel("VEXPACE\nvz (Mm/s)"); ax[1, 0].set_ylabel("WarpX\nvz (Mm/s)")
for a in ax.flat: a.set_xlim(0, 1); a.set_ylim(-8, 8); a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.grid(alpha=0.3)
right.subplots_adjust(left=0.07, right=0.99, wspace=0.12)
right.suptitle("Electron phase space z–vz")
fig.savefig(f"{OUT}/cmp_gas_overview.png", dpi=110, bbox_inches="tight")
print(json.dumps(summ, indent=1))
