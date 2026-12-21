# Background-gas cross sections for PIC-MCC

Each folder holds one gas in the WarpX MCC table format: two columns (energy in eV, cross section in
m²) and a `gas.json` with the neutral mass `M_amu`, the ionization threshold `E_iz` and the
excitation channels (file and energy loss `E`).

| File | Process | Energy axis |
|---|---|---|
| `electron_scattering.dat` | electron–neutral elastic momentum transfer (isotropic scattering) | electron energy |
| `excitation_<k>.dat` | excitation channel k, loss from `gas.json` | electron energy |
| `ionization.dat` | total ionization, loss `E_iz` | electron energy |
| `ion_scattering.dat` | ion–neutral isotropic scattering | centre-of-mass energy |
| `ion_back_scatter.dat` | ion–neutral backscattering (resonant charge exchange) | centre-of-mass energy |

## Sources

| Gas | Electrons | Ions |
|---|---|---|
| **Ar** | elastic: Zatsarinny & Bartschat, J. Phys. B 37, 4693 (2004); excitation (lumped, 11.5 eV): Yamabe, Buckman & Phelps, PRA 27, 1345 (1983); ionization: Biagi, MagBoltz 8.97 | Phelps, J. Appl. Phys. 76, 747 (1994) (LXCat Phelps database). Copied unchanged from github.com/BLAST-WarpX/warpx-data (`MCC_cross_sections/Ar`), see `Ar/README.md` |
| **He** | Biagi, MAGBOLTZ 7.1 (elastic, triplet 19.82 eV and singlet 20.61 eV excitation, ionization 24.55 eV); the set used in the Turner et al. (2013) CCP benchmark | Phelps database (LXCat). Copied unchanged from warpx-data (`MCC_cross_sections/He`), see `He/README.md` |
| **Ne** | LXCat **Biagi-v7.1** database (9 excitation channels), www.lxcat.net, retrieved 2026-12-14 | Piscitelli, Phelps, de Urquijo, Basurto & Pitchford, PRE 68, 046408 (2003), Eqs. 7–8 |
| **N2** | LXCat **IST-Lisbon** database (23 excitation channels incl. vibrational and electronic, 2 ionization channels summed), retrieved 2026-12-14. Elastic = EFFECTIVE − Σ inelastic | Phelps, J. Phys. Chem. Ref. Data 20, 557 (1991), Table 3: Q_backscatter = Q_CT, Q_iso = Q_m − 2 Q_CT |

The original downloads are in `sources/lxcat/` and `sources/ion/`; `tools/convert_lxcat.py` and
`tools/convert_ions.py` rebuild the Ne and N2 tables from them. When you publish results obtained with
these data, cite the databases above and LXCat (Pitchford et al., Plasma Process. Polym. 14, 1600098
(2017)).

Note: the `ion_note` entry in `Ne/gas.json` and `N2/gas.json` ("TEMPORARY: Ar+/Ar tables copied") is
left over from an earlier step of the conversion. The ion tables in those folders are the converted
Ne+/Ne and N2+/N2 data named in `ion_source`, not argon data.

## Your own gas

Make a folder with the same files (the ion files are optional; without them ions do not collide),
select **MCC: background gas = custom** and give the folder. Electron tables are extended above
their last point with a Bethe-like ln(E)/E tail up to 20 keV.
