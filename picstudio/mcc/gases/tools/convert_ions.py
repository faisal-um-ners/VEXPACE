"""Convert the user-supplied ion-neutral data to the two tables the PIC codes read
(ion_scattering.dat = isotropic, ion_back_scatter.dat = backscatter; centre-of-mass energy, m^2).

Ne+/Ne: Piscitelli, Phelps et al., PRE 68, 046408 (2003), Eqs. (7)-(8), already split into
        isotropic and backscatter parts and tabulated in the centre-of-mass frame. Used as is.
N2+/N2: Phelps, JPCRD 20, 557 (1991), Table 3, laboratory energy. Table 3 gives the momentum-
        transfer cross section Q_m and the resonant charge-transfer cross section Q_CT but no
        isotropic/backscatter split. We take backscatter (in the CM frame) = resonant charge
        transfer, Q_b = Q_CT, and put the rest of the momentum transfer into isotropic
        scattering, Q_iso = max(Q_m - 2 Q_b, 0), since a backscatter event transfers twice the
        momentum of an isotropic one. Where Q_m < 2 Q_CT (Q_m/Q_CT = 1.87-2, a third of the grid)
        we set Q_b = Q_m/2, lowering Q_CT there by under 7%, so Q_m (and the mobility) is exact. Below 3.16 eV (lab), where Q_CT is not tabulated, Q_CT is extended with
        the log-log slope of the 3.16-10 eV points. E_cm = E_lab / 2 (equal masses).
usage: python convert_ions.py <ion_raw_dir> <cross_sections_dir>
"""
import os, sys, json
import numpy as np

raw, xs = sys.argv[1], sys.argv[2]


def write(path, e, s):
    np.savetxt(path, np.column_stack([e, s]), fmt="%.6e")


# --- Ne ---
d = np.array([[float(x) for x in l.split()] for l in open(os.path.join(raw, "Neplus_Ne_Piscitelli_Phelps_2003_fits.txt")) if l.strip() and l.strip()[0] in "0123456789."])
write(os.path.join(xs, "Ne", "ion_scattering.dat"), d[:, 0], d[:, 1])
write(os.path.join(xs, "Ne", "ion_back_scatter.dat"), d[:, 0], d[:, 2])

# --- N2 ---
rows = [l.split("\t") for l in open(os.path.join(raw, "N2plus_N2_Phelps_1991_Table3.txt"))
        if l.strip() and not l.startswith("#")]
hdr, rows = rows[0], rows[1:]
col = lambda name: np.array([np.nan if r[hdr.index(name)].strip() == "NA" else float(r[hdr.index(name)])
                             for r in rows])
el, qm, qct = col("ion_energy_lab_eV"), col("Q_m_m2"), col("Q_CT_m2")
ok = ~np.isnan(qct)
fit = np.polyfit(np.log(el[ok][:4]), np.log(qct[ok][:4]), 1)
qct_f = np.where(ok, qct, np.exp(np.polyval(fit, np.log(el))))
ecm = el / 2.0
g = np.geomspace(ecm[0], ecm[-1], 600)
lin = lambda y: np.exp(np.interp(np.log(g), np.log(ecm), np.log(y)))
qmg = lin(qm)
qb = np.minimum(lin(qct_f), 0.5 * qmg)  # keep Q_m exact where Q_m < 2 Q_CT (Q_CT lowered by <7%)
qiso = np.clip(qmg - 2 * qb, 0.0, None)
write(os.path.join(xs, "N2", "ion_scattering.dat"), g, qiso)
write(os.path.join(xs, "N2", "ion_back_scatter.dat"), g, qb)
print("N2 CT low-E slope", fit[0], "fraction of grid where Q_m < 2 Q_CT:", float(np.mean(qmg < 2 * qb)))
for e0 in (0.05, 0.5, 5, 50, 500):
    i = np.argmin(abs(g - e0))
    print(f"  N2 E_cm={g[i]:7.3f} Q_iso={qiso[i]:.3e} Q_b={qb[i]:.3e} Q_m={qmg[i]:.3e}")

for gas, src in [("Ne", "Piscitelli, Phelps et al., PRE 68, 046408 (2003), Eqs. 7-8 (CM energy)"),
                 ("N2", "Phelps, JPCRD 20, 557 (1991), Table 3; Q_b = Q_CT, Q_iso = Q_m - 2 Q_CT (see convert_ions.py)")]:
    f = os.path.join(xs, gas, "gas.json")
    j = json.load(open(f))
    j.pop("ion_placeholder", None)
    j["ion_source"] = src
    json.dump(j, open(f, "w"), indent=1)
