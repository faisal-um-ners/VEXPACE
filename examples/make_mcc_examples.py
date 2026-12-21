"""Generate the PIC-MCC example projects (solver ``electrostatic_mcc``).

    python examples/make_mcc_examples.py

Gas-filled diodes in 1D-Z, 2D-ZY and 2D-RZ: electrons emitted from the cathode collide with a
neutral background (elastic, excitation, ionization), ionization creates electron-ion pairs, and
the ions scatter on the gas (isotropic and charge exchange).  See docs/MCC.md.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from picstudio.model.model import new_model, save  # noqa: E402


def out(m, fname):
    m["diagnostics"]["output_dir"] = "output_" + fname.replace(".pic.json", "")
    save(m, os.path.join(HERE, fname))
    print("wrote", fname)


def bset(m, side, **kw):
    m["boundaries"][side].update(kw)


def gas(m, gas="Ar", p="200", unit="mTorr", ions="Ar+"):
    m["simulation"].update(mcc_gas=gas, mcc_pressure=p, mcc_pressure_unit=unit, mcc_temperature="300",
                           mcc_electron_species="electrons", mcc_ion_species=ions)


def species(m, motion="full"):
    m["species"] = [{"name": "electrons", "preset": "electron", "motion": motion},
                    {"name": "Ar+", "preset": "Ar+"}]


def gap(m, z0, z1, y0, y1):
    m["objects"] = [{"name": "gas gap", "shape": "rectangle", "material": "vacuum",
                     "z0": z0, "z1": z1, "y0": y0, "y1": y1}]


DESC = ("Electrons from the cathode (J0, half-Maxwellian flux at 0.5 eV raised by 1 eV) cross an argon-filled gap of width d at "
        "voltage V0 and pressure p. Elastic, excitation and ionization collisions (Monte Carlo, "
        "Zatsarinny-Bartschat / Phelps / Biagi tables) multiply the current; the Ar+ ions drift back to "
        "the cathode with isotropic and charge-exchange collisions. Change Study / Solver > MCC: background "
        "gas to Ne or N2 (and the ion species mass). Collision counts and energy losses are written to "
        "mcc_summary.json.")


def gas_diode_mcc_1d():
    m = new_model("1D-Z", "electrostatic_mcc", "Argon-filled planar diode, PIC-MCC (1D)")
    m["description"] = DESC
    m["parameters"] = {"V0": "300", "d": "5e-3", "J0": "1"}
    m["domain"].update(z_min="0", z_max="d", nz="200")
    gap(m, "0", "d", "0", "1")
    bset(m, "z_min", field="conductor", voltage="0", name="cathode")
    bset(m, "z_max", field="conductor", voltage="V0", name="anode")
    species(m)
    m["emitters"] = [{"name": "cathode", "species": "electrons", "model": "beam", "z0": "0",
                      "current_density": "J0", "energy": "1", "temperature": "0.5", "velocity_distribution": "maxwellian", "velocity_version": "2", "particles_per_cell": "20"}]
    gas(m)
    m["simulation"].update(t_end="50e-9", relativistic=False)
    m["diagnostics"].update(history_every="20", field_every="2000", particle_every="2000")
    out(m, "gas_diode_mcc_1d.pic.json")


def crossed_field_gas_diode_mcc_1d():
    m = new_model("1D-Z", "electrostatic_mcc", "Gas-filled crossed-field diode above the Hull field, PIC-MCC (1D)")
    m["description"] = ("Planar magnetically insulated diode (B = Bratio B_H parallel to the electrodes, "
                        "B_H = sqrt(2 me e V0)/(e d)) filled with argon at pressure p. Without gas no "
                        "electron reaches the anode; collisions break the insulation and carry a current "
                        "across the gap. Sweep p or Bratio.")
    m["parameters"] = {"V0": "100", "d": "1e-3", "Bratio": "1.2", "BH": "sqrt(2*me*e*V0)/(e*d)",
                       "J0": "1e21*e"}
    m["domain"].update(z_min="0", z_max="d", nz="200")
    gap(m, "0", "d", "0", "1")
    bset(m, "z_min", field="conductor", voltage="0", name="cathode")
    bset(m, "z_max", field="conductor", voltage="V0", name="anode")
    species(m)
    m["emitters"] = [{"name": "cathode", "species": "electrons", "model": "beam", "z0": "0",
                      "current_density": "J0", "energy": "0", "temperature": "0.1", "velocity_distribution": "maxwellian", "velocity_version": "2", "particles_per_cell": "20"}]
    # 1D-Z vector order is (z, x, y): B along y, parallel to the electrodes
    m["external_fields"] = [{"name": "B", "type": "uniform", "B": ["0", "0", "Bratio*BH"]}]
    gas(m, p="100")
    m["simulation"].update(t_end="100e-9", dt="2e-12", relativistic=False)
    m["diagnostics"].update(history_every="50", field_every="5000", particle_every="5000")
    m["sweep"].update(parameter="Bratio", values="[1.1, 1.2, 1.5, 2.0]", workers=2)
    out(m, "crossed_field_gas_diode_mcc_1d.pic.json")


def crossed_field_gas_diode_mcc_zy():
    m = new_model("2D-ZY", "electrostatic_mcc",
                  "Gas-filled crossed-field diode above the Hull field, PIC-MCC (2D ZY)")
    m["description"] = ("2D-ZY version of crossed_field_gas_diode_mcc_1d: cathode z = 0, anode z = d, "
                        "periodic along y (width Ly), B = Bratio B_H along x (out of the plane, parallel to "
                        "the electrodes), argon at pressure p. The E x B drift is along y, so electrons drift "
                        "across the periodic direction and the y-dependent (diocotron-type) structure of the "
                        "trapped electron layer can develop. Without gas no electron reaches the anode; "
                        "collisions break the insulation. Sweep p or Bratio.")
    m["parameters"] = {"V0": "100", "d": "1e-3", "Ly": "0.5e-3", "Bratio": "1.2", "BH": "sqrt(2*me*e*V0)/(e*d)",
                       "J0": "1e21*e"}
    m["domain"].update(z_min="0", z_max="d", nz="100", y_min="0", y_max="Ly", ny="50")
    gap(m, "0", "d", "0", "Ly")
    bset(m, "z_min", field="conductor", voltage="0", name="cathode")
    bset(m, "z_max", field="conductor", voltage="V0", name="anode")
    for s_ in ("y_min", "y_max"):
        bset(m, s_, field="periodic", particles="periodic")
    species(m)
    m["emitters"] = [{"name": "cathode", "species": "electrons", "model": "beam", "z0": "0", "y0": "0",
                      "z1": "0", "y1": "Ly", "current_density": "J0", "energy": "0", "temperature": "0.1",
                      "velocity_distribution": "maxwellian", "velocity_version": "2", "particles_per_cell": "4"}]
    # 2D-ZY vector order is (z, y, x): B along x, out of the plane
    m["external_fields"] = [{"name": "B", "type": "uniform", "B": ["0", "0", "Bratio*BH"]}]
    gas(m, p="100")
    m["simulation"].update(t_end="100e-9", dt="2e-12", relativistic=False)
    m["diagnostics"].update(history_every="50", field_every="2500", particle_every="2500")
    m["sweep"].update(parameter="Bratio", values="[1.1, 1.2, 1.5, 2.0]", workers=2)
    out(m, "crossed_field_gas_diode_mcc_zy.pic.json")


def gas_diode_mcc_zy():
    m = new_model("2D-ZY", "electrostatic_mcc", "Argon-filled diode with a strip emitter, PIC-MCC (2D ZY)")
    m["description"] = DESC + " The emitter is a strip of width W; the side walls are open (Neumann, absorbing)."
    m["parameters"] = {"V0": "300", "d": "5e-3", "W": "4e-3", "Ly": "W/2+d", "J0": "1"}
    m["domain"].update(z_min="0", z_max="d", nz="64", y_min="-Ly", y_max="Ly", ny="96")
    gap(m, "0", "d", "-Ly", "Ly")
    bset(m, "z_min", field="conductor", voltage="0", name="cathode")
    bset(m, "z_max", field="conductor", voltage="V0", name="anode")
    bset(m, "y_min", field="neumann", particles="absorb")
    bset(m, "y_max", field="neumann", particles="absorb")
    species(m)
    m["emitters"] = [{"name": "cathode", "species": "electrons", "model": "beam", "z0": "0", "y0": "-W/2",
                      "z1": "0", "y1": "W/2", "current_density": "J0", "energy": "1", "temperature": "0.5", "velocity_distribution": "maxwellian", "velocity_version": "2",
                      "particles_per_cell": "4"}]
    gas(m)
    m["simulation"].update(t_end="20e-9", relativistic=False)
    m["diagnostics"].update(history_every="20", field_every="1000", particle_every="1000")
    out(m, "gas_diode_mcc_zy.pic.json")


def gas_diode_mcc_rz():
    m = new_model("2D-RZ", "electrostatic_mcc", "Argon-filled diode with a disk emitter, PIC-MCC (2D RZ)")
    m["description"] = DESC + " Axisymmetric: a disk emitter of radius R on the axis; open outer wall."
    m["parameters"] = {"V0": "300", "d": "5e-3", "R": "2e-3", "Lr": "R+d", "J0": "1"}
    m["domain"].update(z_min="0", z_max="d", nz="64", y_min="0", y_max="Lr", ny="56")
    gap(m, "0", "d", "0", "Lr")
    bset(m, "z_min", field="conductor", voltage="0", name="cathode")
    bset(m, "z_max", field="conductor", voltage="V0", name="anode")
    bset(m, "y_min", field="axis", particles="reflect")
    bset(m, "y_max", field="neumann", particles="absorb")
    species(m)
    m["emitters"] = [{"name": "cathode", "species": "electrons", "model": "beam", "z0": "0", "y0": "0",
                      "z1": "0", "y1": "R", "current_density": "J0", "energy": "1", "temperature": "0.5", "velocity_distribution": "maxwellian", "velocity_version": "2",
                      "particles_per_cell": "4"}]
    gas(m)
    m["simulation"].update(t_end="20e-9", relativistic=False)
    m["diagnostics"].update(history_every="20", field_every="1000", particle_every="1000")
    out(m, "gas_diode_mcc_rz.pic.json")


def ccp_helium_turner_1d():
    m = new_model("1D-Z", "electrostatic_mcc", "Capacitive RF discharge in helium, Turner benchmark case 1 (1D)")
    m["description"] = ("Turner et al., Phys. Plasmas 20, 013507 (2013), case 1: helium at 9.64e20 m^-3 "
                        "(30 mTorr), 6.7 cm gap, 450 V at 13.56 MHz, seed plasma 2.56e14 m^-3. Run 1280 RF "
                        "cycles and average the ion density over the last 32 to compare with the benchmark "
                        "(benchmarks/bench_mcc_ccp.py does this). About an hour on a laptop.")
    m["parameters"] = {"f": "13.56e6", "Vrf": "450", "L": "0.067", "n0": "2.56e14", "mi": "6.67e-27"}
    m["domain"].update(z_min="0", z_max="L", nz="128")
    gap(m, "0", "L", "0", "1")
    bset(m, "z_min", field="conductor", voltage="0", name="grounded")
    bset(m, "z_max", field="conductor", voltage="Vrf*sin(2*pi*f*t)", name="powered")
    m["species"] = [{"name": "electrons", "preset": "electron"},
                    {"name": "He+", "preset": "custom", "charge": "1", "mass": "mi"}]
    m["loaders"] = [dict(name="electrons", species="electrons", z0="0", z1="L", y0="0", y1="1", density="n0",
                         ppc="512", temperature="kB*30000/e"),
                    dict(name="ions", species="He+", z0="0", z1="L", y0="0", y1="1", density="n0", ppc="512",
                         temperature="kB*300/e")]
    m["simulation"].update(mcc_gas="He", mcc_pressure="9.64e20*kB*300", mcc_pressure_unit="Pa",
                           mcc_temperature="300", mcc_electron_species="electrons", mcc_ion_species="He+",
                           dt="1/(400*f)", t_end="1280/f", relativistic=False, max_particles="1e8")
    m["diagnostics"].update(history_every="400", field_every="12800", particle_every="128000",
                            live_every="400")
    out(m, "ccp_helium_turner_1d.pic.json")


if __name__ == "__main__":
    for f in (gas_diode_mcc_1d, crossed_field_gas_diode_mcc_1d, crossed_field_gas_diode_mcc_zy, gas_diode_mcc_zy, gas_diode_mcc_rz,
              ccp_helium_turner_1d):
        f()
