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

## Installed gases

The **MCC: background gas** list in the model builder is filled automatically. VEXPACE searches, in this
order:

1. this folder (`picstudio/mcc/gases/`, the built-in Ar, He, Ne, N2);
2. every folder in the environment variable `VEXPACE_GAS_PATH` (separated by `:` on macOS/Linux, `;` on
   Windows);
3. `~/.vexpace/gases/`.

Every sub-folder with a `gas.json`, `electron_scattering.dat` and `ionization.dat` is listed under its
folder name (`~/.vexpace/gases/Xe/` appears as **Xe**). A name already used by an earlier library is
skipped, so the built-in gases cannot be replaced by accident. Restart the model builder after adding a
gas. To see what is installed and why a folder is not listed:

```bash
python -m picstudio.mcc                          # list gases, libraries and incomplete folders
python -m picstudio.mcc --check ~/.vexpace/gases/Xe   # check one folder (loads every table)
```

**MCC: background gas = custom** still takes any folder by path (relative to the project file), for a
gas that you keep next to one project.

## Adding a gas

Put new gases in `~/.vexpace/gases/<Name>/` (or a library in `VEXPACE_GAS_PATH`), not in this folder, so
that updating VEXPACE does not touch them.

### Folder layout and format

```
~/.vexpace/gases/Xe/
  gas.json
  electron_scattering.dat
  excitation_1.dat ... excitation_N.dat     (one per excitation channel, any number, may be none)
  ionization.dat
  ion_scattering.dat                         (optional, with ion_back_scatter.dat)
  ion_back_scatter.dat                       (optional)
```

Every `.dat` file is plain text, two columns separated by spaces: energy in **eV** and cross section in
**m²**, one point per line, increasing energy (lines starting with `#` are ignored). Electron tables use the
electron's kinetic energy; ion tables use the **centre-of-mass** energy of the ion–neutral pair. Points
are interpolated on a logarithmic grid (10⁻⁴ eV to 10⁵ eV); electron tables are extended above their last
point with a Bethe-like ln(E)/E tail up to 20 keV.

`gas.json`:

```json
{
 "gas": "Xe",
 "M_amu": 131.293,
 "E_iz": 12.1298,
 "excitations": [
  {"file": "excitation_1.dat", "E": 8.315, "process": "E + Xe -> E + Xe(1s5)"},
  {"file": "excitation_2.dat", "E": 9.447}
 ],
 "source": "LXCat Biagi-v7.1, retrieved 2026-12-21"
}
```

| Key | Meaning |
|---|---|
| `gas` | name shown in the run log |
| `M_amu` | neutral mass in atomic mass units (also the mass of the background partners of ions) |
| `E_iz` | ionization energy loss in eV (threshold of `ionization.dat`) |
| `excitations` | one entry per channel: `file`, energy loss `E` in eV, optional `process` text |
| `source` | optional, where the data came from (printed by `python -m picstudio.mcc`) |

Without the two ion files the ions of this gas do not collide. Use an ion species with the gas's mass
(a custom species, e.g. charge 1, mass 131.293 amu for Xe⁺): backscattering is resonant charge exchange
only when the ion and the neutral are the same species.

### Where to get cross sections

- **LXCat** ([www.lxcat.net](https://www.lxcat.net)), electrons: *Data center → Cross sections* →
  choose a database (Biagi, Phelps, IST-Lisbon, Hayashi, SIGLO, ...) → tick the gas (e.g. Xe) → *Download*
  as text. The file holds ELASTIC or EFFECTIVE, EXCITATION, IONIZATION (and ATTACHMENT) blocks.
- **LXCat**, ions: the *Ion-neutral* scattering data (e.g. Phelps database, "Ar+ / Ar") give isotropic and
  backscatter (charge-transfer) cross sections, usually against the ion's laboratory energy.
- **warpx-data** ([github.com/BLAST-WarpX/warpx-data](https://github.com/BLAST-WarpX/warpx-data),
  `MCC_cross_sections/<gas>`): ready-made tables in exactly this format; copy the folder and write a
  `gas.json` (mass, ionization energy, excitation files and losses from the README of that folder).

Keep the original download (for example in `~/.vexpace/gases/sources/`) and cite the database and
LXCat (Pitchford et al., Plasma Process. Polym. 14, 1600098 (2017)) when you publish results.

### Converting an LXCat download

```bash
python picstudio/mcc/gases/tools/convert_lxcat.py Xe_Biagi.txt ~/.vexpace/gases/Xe Xe 131.293 \
    --source "LXCat Biagi-v7.1, retrieved 2026-12-21" \
    --ions Xe+_Xe_Phelps.txt --ion-energy lab
python -m picstudio.mcc --check ~/.vexpace/gases/Xe
```

The converter writes `electron_scattering.dat` (from ELASTIC; for an EFFECTIVE set, elastic = effective −
the sum of all inelastic cross sections), one `excitation_<k>.dat` per EXCITATION block (loss = the block's
threshold), `ionization.dat` (sum of all IONIZATION blocks, `E_iz` = the lowest threshold) and `gas.json`.
ATTACHMENT blocks are counted and ignored. With `--ions`, blocks whose name contains "back" or "charge"
become `ion_back_scatter.dat` and the others `ion_scattering.dat`; `--ion-energy lab` converts the ion's
laboratory energy to the centre-of-mass energy (E_cm = E_lab / 2 for an ion on its own neutral). Ion data
that is not in LXCat format (fits, tables from papers) can be written by hand in the two-column format;
`tools/convert_ions.py` shows how this was done for Ne⁺/Ne and N₂⁺/N₂.
