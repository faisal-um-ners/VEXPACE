"""Model schema: every input of VEXPACE is described here.

The same description drives
  * default values and validation (``picstudio.model.model``),
  * the automatically generated property forms of the GUI,
  * the JSON project file format (``*.pic.json``).

Conventions
-----------
Coordinates are written (z, y) for both Cartesian ZY and cylindrical RZ
geometries; in RZ the second coordinate ``y`` is the radius ``r``.
Vector quantities are ordered (z, y, x) in ZY, (z, r, theta) in RZ and
(z, x, y) in 1D-Z.  All units are SI except energies/temperatures in eV.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..fields.wall_treatment import CHOICES as WALL_CHOICES, LABELS as WALL_TREATMENTS


@dataclass
class Field:
    name: str
    kind: str                     # expr | int | bool | choice | str | vec3 | text
    default: Any = None
    label: str = ""
    unit: str = ""
    help: str = ""
    choices: tuple = ()
    show_if: dict = field(default_factory=dict)   # {other_field: [allowed values]}
    choice_labels: dict = field(default_factory=dict)  # display labels; stored values stay compatible

    def __post_init__(self):
        if not self.label:
            self.label = self.name.replace("_", " ").capitalize()


GEOMETRIES = ("1D-Z", "2D-ZY", "2D-RZ")
SOLVERS = ("electrostatic", "electrostatic_mcc", "electromagnetic")

_MCC = {"solver": ["electrostatic_mcc"]}


def _mcc_gases():
    """Installed MCC gases (built-in library, $VEXPACE_GAS_PATH, ~/.vexpace/gases) + 'custom'."""
    try:
        from ..mcc.gas import available_gases
        return tuple(available_gases()) + ("custom",)
    except Exception:  # noqa: BLE001 - the model builder still opens without the MCC module
        return ("Ar", "He", "Ne", "N2", "custom")


MCC_GASES = _mcc_gases()
# Background-gas collisions; only used (and shown) with the electrostatic_mcc solver.
MCC_FIELDS = [
    Field("mcc_gas", "choice", "Ar", "MCC: background gas", choices=MCC_GASES, show_if=_MCC,
          help="Ar: WarpX MCC tables (Zatsarinny-Bartschat, Phelps).  He: WarpX tables (Biagi MAGBOLTZ 7.1, "
               "Phelps), the set of the Turner et al. (2013) CCP benchmark.  Ne: LXCat Biagi-v7.1 electrons, "
               "Piscitelli-Phelps ions.  N2: LXCat IST-Lisbon electrons, Phelps ions.  Every other gas folder "
               "installed in ~/.vexpace/gases (or $VEXPACE_GAS_PATH) is listed too.  custom: any folder of "
               "tables in the same format (see picstudio/mcc/gases/README.md)."),
    Field("mcc_gas_dir", "str", "", "MCC: custom gas folder",
          show_if={"solver": ["electrostatic_mcc"], "mcc_gas": ["custom"]},
          help="Folder with gas.json and the .dat tables; relative paths are taken from the project file."),
    Field("mcc_pressure", "expr", "10", "MCC: gas pressure", show_if=_MCC,
          help="Neutral pressure in the unit below; the gas density is n = p / (k_B T)."),
    Field("mcc_pressure_unit", "choice", "mTorr", "MCC: pressure unit",
          choices=("mTorr", "Torr", "Pa", "mbar"), show_if=_MCC),
    Field("mcc_temperature", "expr", "300", "MCC: gas temperature", "K", show_if=_MCC),
    Field("mcc_electron_species", "str", "electrons", "MCC: electron species", show_if=_MCC,
          help="Name of the species that collides as electrons (blank: none)."),
    Field("mcc_ion_species", "str", "", "MCC: ion species", show_if=_MCC,
          help="Name of the ion species: it receives the ions born by ionization and has ion-neutral "
               "collisions.  Use the gas ion (e.g. preset Ar+ for argon).  Blank: no ions."),
    Field("mcc_elastic", "bool", True, "MCC: electron elastic", show_if=_MCC,
          help="Momentum-transfer cross section with isotropic scattering and atom recoil."),
    Field("mcc_excitation", "bool", True, "MCC: electron excitation", show_if=_MCC,
          help="Every excitation channel of the gas, each with its own energy loss; isotropic."),
    Field("mcc_ionization", "bool", True, "MCC: electron-impact ionization", show_if=_MCC,
          help="Loses E_iz; the remaining energy is shared equally by the two electrons (isotropic) and "
               "an ion with the gas temperature is born at the same point."),
    Field("mcc_ion_isotropic", "bool", True, "MCC: ion isotropic scattering", show_if=_MCC),
    Field("mcc_ion_backscatter", "bool", True, "MCC: ion backscatter (charge exchange)", show_if=_MCC),
    Field("mcc_seed", "int", 1, "MCC: random seed", show_if=_MCC,
          help="Seed of the collision random numbers (separate from the solver seed)."),
]

SIMULATION = [
    Field("geometry", "choice", "2D-ZY", "Geometry", choices=GEOMETRIES,
          help="1D-Z: planar 1D along z.  2D-ZY: Cartesian (z,y), per unit depth in x.  "
               "2D-RZ: axisymmetric cylinder (z,r)."),
    Field("solver", "choice", "electrostatic", "Field solver", choices=SOLVERS,
          help="Electrostatic: scikit-fem finite-element Poisson solve every step.  "
               "Electrostatic_mcc: the same electrostatic solver plus Monte Carlo collisions (PIC-MCC) of "
               "electrons and ions with a uniform neutral gas (Ar, Ne, N2 or your own tables).  "
               "Electromagnetic: Yee FDTD Maxwell solver with charge-conserving current deposition."),
    Field("t_end", "expr", "1e-9", "End time", "s"),
    Field("dt", "expr", "auto", "Time step", "s",
          help="'auto' chooses dt from CFL, plasma and cyclotron frequencies."),
    Field("cfl", "expr", "0.95", "CFL number", "",
          help="EM: fraction of the Courant limit.  ES (auto dt): max cells a particle moves per step."),
    Field("n_steps", "expr", "", "Number of steps (override)", "",
          help="If given, overrides End time."),
    Field("relativistic", "bool", True, "Relativistic pusher"),
    Field("em_coupling", "choice", "legacy", "EM particle–field coupling",
          choices=("legacy", "work-centered"), show_if={"solver": ["electromagnetic"]},
          choice_labels={"legacy": "Legacy explicit", "work-centered": "Work-centered (implicit)"},
          help="Work-centered: solve Lorentz momentum and native current together using the same "
               "midpoint electric field and orbit weights; stop at the first absorbing surface. "
               "Cartesian 2D, full motion, prescribed electrode bias/static uniform applied fields, no smoothing/current filter. "
               "Uses its own implicit momentum update instead of the explicit pusher below. "
               "Physical equations and emission laws stay the same; numerical trajectories may change. "
               "Legacy preserves existing runs. Finite-grid Maxwell/boundary errors still require convergence checks."),
    Field("coupling_tolerance", "expr", "1e-11", "Coupling relative tolerance",
          show_if={"solver": ["electromagnetic"], "em_coupling": ["work-centered"]},
          help="Nonlinear particle/field iteration tolerance. Failure stops the run; never falls back to legacy."),
    Field("coupling_iterations", "int", 100, "Maximum coupling iterations",
          show_if={"solver": ["electromagnetic"], "em_coupling": ["work-centered"]}),
    Field("particle_pusher", "choice", "boris", "Explicit particle pusher", choices=("boris", "vay", "higuera"),
          show_if={"em_coupling": ["legacy"]},
          help="boris (default; Boris 1970), vay (Vay 2008, correct "
               "E x B drift for relativistic particles) or higuera (Higuera & Cary 2017, volume preserving "
               "and correct E x B drift)."),
    Field("field_gathering", "choice", "auto", "Field gathering",
          choices=("auto", "energy-conserving", "momentum-conserving"),
          help="energy-conserving: every Yee component is interpolated from its "
               "own staggered position with the shape order lowered by one along its staggering; in ES "
               "runs this is E = -grad of the bilinear interpolant of phi.  momentum-conserving: bilinear "
               "interpolation of node-centred fields - second-order accurate at emitting surfaces, so "
               "space-charge-limited emission converges faster.  auto: energy-conserving for the EM "
               "solver, momentum-conserving for the ES solver.  In ES runs with electrodes drawn "
               "as objects, keep auto for the most accurate space-charge-limited current, and choose "
               "energy-conserving when the particle energy at the electrode matters most (for example for "
               "secondary emission); a finer mesh improves both.  Choose energy-conserving "
               "for compatible native-grid spatial weighting; finite timesteps still require convergence. "
               "Local 2D P1 mesh: auto uses the direct "
               "element gradient; momentum-conserving selects an L2-projected nodal reconstruction, "
               "which does not imply exact momentum conservation on an irregular mesh."),
    Field("smoothing", "int", 0, "Binomial smoothing passes", "",
          help="1-2-1 filter passes. ES: applied to the charge density.  EM: applied to the fields "
               "gathered by the particles (keeps the current deposition charge conserving)."),
    Field("em_conductors", "choice", "held at their potentials", "EM conductor / bias model",
          choices=("held at their potentials", "rf-compatible dc bias", "pec only"),
          choice_labels={
              "held at their potentials": "Held at set voltages (default)",
              "rf-compatible dc bias": "DC bias, RF free",
              "pec only": "No voltage (PEC only)",
              "floating": "Floating (older files)",
          },
          show_if={"solver": ["electromagnetic"]},
          help="Conductors are perfect metal walls (or surface-impedance walls) in every mode.  "
               "Held at set voltages: each conductor is tied to an ideal supply, so its voltage stays at the set "
               "value; use it for diodes and guns.  It can suppress RF voltages between conductors.  "
               "DC bias, RF free: adds the static field of constant voltages to the particles and leaves the "
               "RF field alone; use it for biased RF structures.  It is not a circuit model.  "
               "No voltage: ignores conductor voltages; use it for gratings and waveguides, and for "
               "surface-impedance walls."),
    Field("wall_treatment", "choice", "staircase", "Wall treatment", choices=WALL_CHOICES,
          choice_labels=WALL_TREATMENTS, show_if={"solver": ["electromagnetic"], "geometry": ["2D-ZY", "2D-RZ"]},
          help="Stair-step: every cell is metal or vacuum.  Use it when the walls lie on grid lines.  "
               "Conformal (experimental): the true surface is used, for curved, sloped or off-grid walls.  It "
               "works with every shape and object material, and with secondary emission, emitters and wave "
               "sources.  Macroscopic materials need 2D-ZY.  Conformal runs on the CPU in one process, without "
               "smoothing.  Check model lists what to change, and the Geometry tab draws the walls in use."),
    Field("current_filter", "int", 0, "Current filter passes (EM)", "",
          help="1-2-1 filter of the deposited current J, this many passes along every "
               "axis before the field update (use 1 when comparing with WarpX's Cartesian default).  "
               "Damps grid-scale noise and numerical Cherenkov; 0 = off (exact discrete Gauss law with the "
               "unfiltered charge)."),
    Field("axis_correction", "bool", True, "RZ axis volume correction",
          help="Use the exact linear-weighting volume pi*dr^2/3 for the on-axis node "
               "(Verboncoeur 2001). Applies to 2D-RZ only.",
          show_if={"geometry": ["2D-RZ"]}),
    Field("initial_field", "choice", "poisson", "Initial self-field (EM)", choices=("poisson", "none"),
          show_if={"solver": ["electromagnetic"]},
          help="poisson: start EM runs from the electrostatic field of the initial charge.  none: start "
               "with zero fields (like WarpX's default; use for relativistic beams injected into neutral "
               "plasma)."),
    Field("seed", "int", 12345, "Random seed"),
    Field("max_particles", "expr", "2e7", "Particle limit (safety)"),
] + MCC_FIELDS

DOMAIN = [
    Field("z_min", "expr", "0", "z min", "m"),
    Field("z_max", "expr", "1e-2", "z max", "m"),
    Field("nz", "expr", "128", "Cells in z"),
    Field("y_min", "expr", "0", "y / r min", "m", help="In RZ this is r_min (0 = on axis)."),
    Field("y_max", "expr", "1e-2", "y / r max", "m"),
    Field("ny", "expr", "128", "Cells in y / r"),
]

MESH_REFINE = [
    Field("name", "str", "emission region"),
    Field("enabled", "bool", True, "Enabled"),
    Field("axis", "choice", "z", "Refinement type", choices=("z", "y", "local 2D"),
          choice_labels={"z": "Along z", "y": "Along y", "local 2D": "2D"},
          help="Along z / Along y: full-domain graded bands along the chosen coordinate. "
               "2D: refine only a filled rectangle or "
               "polygon that you prescribe before the electrostatic PIC run; its conforming triangular "
               "mesh stays fixed. Particles can leave the region freely."),
    Field("start", "expr", "0", "From", "m", show_if={"axis": ["z", "y"]}),
    Field("end", "expr", "1e-3", "To", "m", show_if={"axis": ["z", "y"]}),
    Field("region_shape", "choice", "rectangle", "Region shape", choices=("rectangle", "polygon"),
          show_if={"axis": ["local 2D"]}),
    Field("z0", "expr", "0", "Region z min", "m", show_if={"axis": ["local 2D"], "region_shape": ["rectangle"]}),
    Field("z1", "expr", "1e-3", "Region z max", "m", show_if={"axis": ["local 2D"], "region_shape": ["rectangle"]}),
    Field("y0", "expr", "0", "Region y / r min", "m", show_if={"axis": ["local 2D"], "region_shape": ["rectangle"]}),
    Field("y1", "expr", "1e-3", "Region y / r max", "m", show_if={"axis": ["local 2D"], "region_shape": ["rectangle"]}),
    Field("points", "text", "0,0; 1e-2,0; 1e-2,2e-3; 0,2e-4", "Polygon points (z,y; ...)", "m",
          show_if={"axis": ["local 2D"], "region_shape": ["polygon"]},
          help="Ordered boundary vertices around the entire expected electron region, not just a trajectory. "
               "Use parameter expressions. In RZ the second coordinate is radius; in a half-domain "
               "start at y=0. Add separate regions for cathode return footprints if needed."),
    Field("buffer", "expr", "0", "Safety buffer outside", "m", show_if={"axis": ["local 2D"]},
          help="Additional refined width around the prescribed region, including possible sideways motion."),
    Field("size", "expr", "1", "Cell size inside", "m",
          help="For local 2D this is the maximum rectangular leaf-edge length in the refined region; "
               "each leaf is split into conforming P1 triangles."),
    Field("growth", "expr", "1.2", "Growth ratio outside",
          help="Smooth target size grows with distance from the region (1.05-1.2 recommended). "
               "Local 2D uses discrete subdivisions; neighboring triangle sizes therefore change in levels. "
               "The Domain & Mesh counts retain moderate background resolution elsewhere."),
]

def see_fields(base):
    """Secondary electron emission settings of one surface (a domain side or an object).
    ``base`` is the show_if condition under which the surface can absorb particles."""
    on = dict(base, see_enabled=[True])
    vau = dict(on, see_electron=["vaughan"])
    vv = dict(on, see_electron=["vaughan", "vaughan_1993"])
    con = dict(on, see_electron=["constant"])
    el = dict(on, see_electron=["vaughan", "vaughan_1993", "constant"])
    return [
        Field("see_enabled", "bool", False, "Secondary electron emission", show_if=dict(base),
              help="Electrons and ions striking this surface release secondary electrons "
                   "(elastic reflection, inelastic backscattering, true secondaries and ion-induced "
                   "emission, as in EDIPIC). See docs/SEE.md."),
        Field("see_species", "str", "", "Secondary species", show_if=on,
              help="Name of the electron species that receives the secondaries. Empty: the first "
                   "electron species of the model."),
        Field("see_electron", "choice", "vaughan", "Electron-induced yield model",
              choices=("off", "constant", "vaughan", "vaughan_1993"),
              choice_labels={"off": "Off", "constant": "Constant coefficients",
                             "vaughan": "Vaughan (energy and angle dependent)",
                             "vaughan_1993": "Vaughan 1993 (revised, true secondaries only)"},
              show_if=on,
              help="Vaughan: delta(E, theta) of Vaughan (1989) split into elastic, inelastic and true "
                   "secondaries as in EDIPIC. Vaughan 1993: the revised formula (exponent 0.56 below the "
                   "peak, high-energy tail 1.125 delta_max w^-0.35), true secondaries only, as in coaxial "
                   "multipactor studies. Constant: fixed coefficients between E_min and E_max."),
        Field("see_delta_max", "expr", "2.0", "Peak yield delta_max (normal incidence)", show_if=vv),
        Field("see_E_max", "expr", "300", "Energy of peak yield E_max", "eV", show_if=vv),
        Field("see_E_0", "expr", "12.5", "Threshold energy E_0", "eV", show_if=vv),
        Field("see_smoothness", "expr", "1", "Surface smoothness k_s", show_if=vv,
              help="Angular dependence of the Vaughan yield: 0 rough, 1 dull, 2 polished."),
        Field("see_elastic_E_0", "expr", "2", "Elastic: threshold energy", "eV", show_if=vau),
        Field("see_elastic_E_max", "expr", "10", "Elastic: energy of peak", "eV", show_if=vau),
        Field("see_elastic_peak", "expr", "0.55", "Elastic: peak coefficient", show_if=vau),
        Field("see_elastic_width", "expr", "14", "Elastic: half-width above the peak", "eV", show_if=vau),
        Field("see_elastic_fraction", "expr", "0.03", "Elastic: fraction of delta at high energy", show_if=vau),
        Field("see_inelastic_fraction", "expr", "0.07", "Inelastic: fraction of delta", show_if=vau),
        Field("see_const_true", "expr", "0.3", "True-secondary yield delta", show_if=con),
        Field("see_const_elastic", "expr", "0", "Elastic reflection coefficient", show_if=con),
        Field("see_const_inelastic", "expr", "0", "Inelastic backscattering coefficient", show_if=con),
        Field("see_const_E_min", "expr", "0", "Lower energy limit E_min", "eV", show_if=con),
        Field("see_const_E_max", "expr", "1e4", "Upper energy limit E_max", "eV", show_if=con),
        Field("see_true_T", "expr", "2", "True-secondary temperature", "eV", show_if=el,
              help="Temperature of the thermal spectrum of the true secondaries."),
        Field("see_elastic_type", "choice", "diffuse", "Elastic reflection", choices=("diffuse", "specular"),
              show_if=el, help="diffuse: same energy, new direction by the emission law. specular: mirror."),
        Field("see_emission_law", "choice", "lambertian", "Emission law",
              choices=("lambertian", "edipic", "normal", "planar_cosine"),
              choice_labels={"lambertian": "Lambertian, flux-Maxwellian",
                             "edipic": "EDIPIC (sin θ uniform, √E·exp(−E/T))",
                             "planar_cosine": "Planar cosine, E·exp(−E/T) (coaxial sheet models)",
                             "normal": "Normal, single energy T (multipactor theory)"},
              show_if=on,
              help="Angles and energies of emitted electrons. Lambertian: cosine law per solid angle and "
                   "spectrum E exp(-E/T) (a half-Maxwellian emitted at T). EDIPIC: the law used in "
                   "EDIPIC, for code-to-code comparisons; works in 1D, ZY and RZ. Normal: every electron leaves along the "
                   "normal with energy T (cold emission of multipactor theory). Planar cosine: angle "
                   "density cos(theta) in the plane of the normal and the out-of-plane (in RZ azimuthal) "
                   "direction, spectrum E exp(-E/T), as in coaxial multi-sheet models."),
        Field("see_sampling", "choice", "split", "Secondary sampling", choices=("split", "weighted"),
              choice_labels={"split": "Split (integer numbers, same weight)",
                             "weighted": "Weighted (one particle, weight x yield)"},
              show_if=on,
              help="Split: each impact returns 0, 1 or more macro-particles of the incident weight. "
                   "Weighted: each impact returns one macro-particle whose weight is multiplied by the "
                   "total yield (constant particle number; for multipactor growth studies)."),
        Field("see_ion_gamma", "expr", "0", "Ion-induced yield gamma", show_if=on,
              help="Mean number of electrons released per incident ion (any positive species). 0: off."),
        Field("see_ion_E_min", "expr", "0", "Ion-induced: minimum ion energy", "eV", show_if=on),
        Field("see_ion_T", "expr", "1", "Ion-induced: electron temperature", "eV", show_if=on),
    ]


BOUNDARY_FIELD = ("conductor", "surface_impedance", "neumann", "periodic", "absorbing", "axis")
BOUNDARY_PARTICLE = ("absorb", "reflect", "periodic")
BOUNDARY = [
    Field("name", "str", "", "Name (e.g. cathode, anode)",
          help="Optional label used for this boundary's current / voltage diagnostics "
               "(I_<name>, V_<name>); default is the side name."),
    Field("field", "choice", "conductor", "Field boundary", choices=BOUNDARY_FIELD,
          choice_labels={"surface_impedance": "Surface impedance (SIBC)"},
          help="conductor: Dirichlet potential (ES) / perfect conductor (EM).  "
               "neumann: zero normal E (symmetry / insulating).  periodic.  "
               "absorbing: open boundary (EM graded absorbing layer, ES Neumann).  "
               "axis: r = 0 in RZ.  surface impedance: causal conducting wall in planar EM."),
    Field("voltage", "expr", "0", "Voltage V(t)", "V", show_if={"field": ["conductor"]}),
    Field("surface_sigma", "expr", "5.8e7", "Wall conductivity σ", "S/m", show_if={"field": ["surface_impedance"]},
          help="Positive material conductivity. Copper is about 5.8e7 S/m; any positive value may be entered."),
    Field("particles", "choice", "absorb", "Particle boundary", choices=BOUNDARY_PARTICLE),
    Field("absorber_cells", "int", 16, "Absorbing layer cells", show_if={"field": ["absorbing"]}),
] + see_fields({"particles": ["absorb"]})
SIDES = ("z_min", "z_max", "y_min", "y_max")

SHAPES = ("rectangle", "circle", "ellipse", "annulus", "polygon", "expression")
MATERIALS = ("conductor", "surface_impedance", "dielectric", "vacuum", "absorber", "lossy", "macroscopic")
MATERIAL_SUMMARIES = {
    "conductor": (
        "Electrode: absorbs particles; emission is set separately.",
        "ES: φ = V(t). EM: perfect conductor, tangential E = 0."),
    "surface_impedance": (
        "Conducting wall: absorbs particles; no copper interior mesh is needed.",
        "Planar EM: causal good-conductor surface impedance on exposed staircase faces."),
    "dielectric": (
        "Insulator (εr): absorbs particles; charging is optional.",
        "ES: continuous φ; normal εE changes with surface charge."),
    "vacuum": (
        "Empty region: particles pass through; can carve holes.",
        "No internal field boundary or prescribed potential."),
    "absorber": (
        "Particle sink: removes incoming particles.",
        "Vacuum-like fields; no EM wave-absorbing layer."),
    "macroscopic": (
        "Volume EM material (σ, εr, μr) on the planar Yee mesh.",
        "Fields and particles are advanced through the volume."),
    "lossy": (
        "Resistive EM load: damps fields; particles pass through.",
        "EM: J = σE (Q or σ input). No resistive damping in ES."),
}
OBJECT = [
    Field("name", "str", "object"),
    Field("shape", "choice", "rectangle", "Shape", choices=SHAPES),
    Field("z0", "expr", "0", "z0", "m", show_if={"shape": ["rectangle"]}),
    Field("z1", "expr", "1e-3", "z1", "m", show_if={"shape": ["rectangle"]}),
    Field("y0", "expr", "0", "y0 / r0", "m", show_if={"shape": ["rectangle"]}),
    Field("y1", "expr", "1e-3", "y1 / r1", "m", show_if={"shape": ["rectangle"]}),
    Field("zc", "expr", "0", "Center z", "m", show_if={"shape": ["circle", "ellipse", "annulus"]}),
    Field("yc", "expr", "0", "Center y", "m", show_if={"shape": ["circle", "ellipse", "annulus"]}),
    Field("radius", "expr", "1e-3", "Radius", "m", show_if={"shape": ["circle", "annulus"]}),
    Field("radius_inner", "expr", "5e-4", "Inner radius", "m", show_if={"shape": ["annulus"]}),
    Field("a", "expr", "1e-3", "Semi-axis z", "m", show_if={"shape": ["ellipse"]}),
    Field("b", "expr", "1e-3", "Semi-axis y", "m", show_if={"shape": ["ellipse"]}),
    Field("points", "text", "0,0; 1e-3,0; 0,1e-3", "Polygon points (z,y; ...)", "m",
          show_if={"shape": ["polygon"]}),
    Field("expression", "str", "z**2 + y**2 < 1e-6", "Inside if (expr of z,y)", "",
          show_if={"shape": ["expression"]}),
    Field("material", "choice", "conductor", "Material", choices=MATERIALS,
          choice_labels={"surface_impedance": "Surface impedance (SIBC)"},
          help="Objects are painted in list order; 'vacuum' carves holes in earlier objects."),
    Field("voltage", "expr", "0", "Voltage V(t)", "V", show_if={"material": ["conductor"]}),
    Field("surface_sigma", "expr", "5.8e7", "Wall conductivity σ", "S/m", show_if={"material": ["surface_impedance"]},
          help="Positive material conductivity. Copper is about 5.8e7 S/m; any positive value may be entered."),
    Field("record_current", "bool", False, "Record current (I)",
          show_if={"material": ["conductor", "dielectric", "absorber"]},
          help="Save this object's collected current in history and show I_<name> in History signals. "
               "Off skips this object's current-history accounting; particle absorption and dielectric charging are unchanged."),
    Field("record_voltage", "bool", False, "Record voltage (V)",
          show_if={"material": ["conductor"]},
          help="Save this object's prescribed voltage in history and show V_<name> in History signals. "
               "Off affects recording only: Voltage V(t) still drives the conductor normally."),
    Field("eps_r", "expr", "1", "Relative permittivity", "", show_if={"material": ["dielectric", "macroscopic"]}),
    Field("mu_r", "expr", "1", "Relative permeability", "", show_if={"material": ["macroscopic"]}),
    Field("macro_sigma", "expr", "0", "Conductivity", "S/m", show_if={"material": ["macroscopic"]}),
    Field("loss_spec", "choice", "Q", "Loss specified by", choices=("Q", "conductivity"),
          show_if={"material": ["lossy"]},
          help="EM lossy load (e.g. a magnetron loss port).  Q: give the loaded quality factor at the "
               "mode frequency; the conductivity is sigma = 2 pi f eps0 / (Q * fill).  Use Model > "
               "'Calibrate loss Q' to adjust 'fill' with a cold-test ring-down so the structure has "
               "exactly this Q.  Particles pass through lossy regions."),
    Field("Q", "expr", "250", "Loaded Q", "", show_if={"material": ["lossy"], "loss_spec": ["Q"]}),
    Field("frequency", "expr", "5.8e9", "Mode frequency", "Hz",
          show_if={"material": ["lossy"], "loss_spec": ["Q"]}),
    Field("fill", "expr", "1", "Energy fill factor (calibrated)", "",
          show_if={"material": ["lossy"], "loss_spec": ["Q"]},
          help="Fraction of the mode's electric energy inside the lossy region (1 = region fills the "
               "mode).  Several lossy objects with the same Q and frequency form one load: give them the "
               "same fill (the total fraction in all of them).  Set automatically by 'Calibrate loss Q'."),
    Field("cal_period", "expr", "", "Calibration: mode period", "m",
          show_if={"material": ["lossy"], "loss_spec": ["Q"]},
          help="Optional, for periodic slow-wave structures (e.g. the vane period of a magnetron). If set, "
               "the cold test drives the first probe position and all its periodic images z + k*period "
               "with phase k*(mode phase), which excites the wanted mode alone. Without it a single point "
               "drive excites the neighbouring modes too, and close modes (pi and 2pi/3 in a 6-cavity "
               "magnetron) are hard to separate."),
    Field("cal_phase", "expr", "pi", "Calibration: mode phase per period", "rad",
          show_if={"material": ["lossy"], "loss_spec": ["Q"]},
          help="Phase advance of the calibrated mode per period: pi for the pi mode, 2*pi/3 for the "
               "2pi/3 mode. Used only when the mode period is set."),
    Field("sigma", "expr", "1", "Conductivity", "S/m",
          show_if={"material": ["lossy"], "loss_spec": ["conductivity"]}),
    Field("collect_charge", "bool", True, "Accumulate surface charge",
          show_if={"material": ["dielectric"]},
          help="Particles hitting a dielectric leave their charge on its surface."),
] + see_fields({"material": ["conductor", "surface_impedance", "dielectric", "absorber"]})

SPECIES_PRESETS = ("electron", "positron", "proton", "H+", "H2+", "He+", "Ar+", "Xe+", "Cs+", "custom")
SPECIES = [
    Field("name", "str", "electrons"),
    Field("preset", "choice", "electron", "Preset", choices=SPECIES_PRESETS),
    Field("charge", "expr", "-1", "Charge", "e", show_if={"preset": ["custom"]}),
    Field("mass", "expr", "me", "Mass", "kg", show_if={"preset": ["custom"]}),
    Field("beam_self_B", "bool", False, "Relativistic beam self-B (ES)",
          help="Electrostatic solver only: adds the magnetic self-field B = beta x E / c of this "
               "species (1/gamma^2 space-charge reduction for relativistic beams)."),
    Field("motion", "choice", "full", "Motion (B field model)", choices=("full", "z_only", "y_only"),
          help="full: 3V Boris motion in the applied fields - B = 0 if no Applied Field is defined, or "
               "any finite B (e.g. a uniform axial field B = [Bz, 0, 0] T in Applied Fields).  "
               "z_only: motion along z only = the limit of an INFINITE magnetic field along z (confined "
               "flow), as in Luginsland et al. (1996), Lau (2001) and Lau, Chernin, Heri & Zhang (2026).  "
               "y_only: motion along y (r in RZ) only = the limit of an INFINITE magnetic field along y, "
               "e.g. for a cathode lying along y = 0 that emits in +y (2D only)."),
]

# The GUI edits these fields in a guided dialog with a plot, rather than a raw form.
VELOCITY_FIELD_NAMES = {"velocity_distribution", "velocity_width", "velocity_plateau",
                        "velocity_pdf_0", "velocity_pdf_1", "velocity_pdf_2", "velocity_mean",
                        "velocity_spread", "velocity_min", "velocity_max", "velocity_table_kind",
                        "transverse_distribution", "transverse_width", "velocity_version",
                        "velocity_cut_min", "velocity_cut_max", "velocity_weight"}


def velocity_fields(beam=False):
    """Particle Loading: drift + symmetric offsets of the phase-space density f(v).
    Beam emission: current-flux distribution P(v_n) of the normal speed (v_n >= 0, SI) plus
    independent transverse spreads (see picstudio.sources.distributions)."""
    if not beam:
        return [
            Field("velocity_distribution", "choice", "default", "Velocity distribution",
                  choices=("default", "cold", "maxwellian", "waterbag", "trapezoid", "arbitrary"),
                  help="Offsets of each velocity component about the drift (phase-space density of "
                       "the loaded particles); u = gamma*v in m/s, like the drift."),
            Field("velocity_width", "vec3", ["1e5", "1e5", "1e5"], "Half-widths", "m/s",
                  show_if={"velocity_distribution": ["waterbag", "trapezoid"]}),
            Field("velocity_plateau", "expr", "0.5", "Plateau fraction", "",
                  show_if={"velocity_distribution": ["trapezoid"]}),
            *[Field(f"velocity_pdf_{c}", "text", "-100000, 0\n0, 1\n100000, 0", f"Component {c} PDF",
                    show_if={"velocity_distribution": ["arbitrary"]}) for c in range(3)],
        ]
    visible = {"model": ["beam"]}
    bounded = ["waterbag", "waterbag_phase", "trapezoid"]
    return [
        Field("velocity_distribution", "choice", "default", "Normal-velocity distribution",
              choices=("default", "cold", "maxwellian", "gaussian", "waterbag", "waterbag_phase",
                       "trapezoid", "arbitrary"), show_if=visible,
              help="Current-flux distribution P(v_n) of the speed normal to the emitter (v_n >= 0, "
                   "particles always leave the surface).  default: beam energy plus an isotropic "
                   "thermal spread (older models).  cold: all at the beam-energy speed.  maxwellian: "
                   "P ~ v exp(-m v^2/2kT) at the emission temperature, raised by the beam energy as "
                   "an acceleration.  gaussian: Gaussian of mean and sigma between the cut-offs.  waterbag: "
                   "uniform between v- and v+.  waterbag_phase: older name of a waterbag of uniform "
                   "phase density.  trapezoid: flat plateau with linear edges.  "
                   "arbitrary: your table of speed and weight."),
        Field("velocity_mean", "expr", "", "Mean normal speed", "m/s",
              show_if={**visible, "velocity_distribution": ["gaussian"]},
              help="Blank: the speed of the beam energy.  speed_eV(E, me) converts an energy in eV."),
        Field("velocity_spread", "expr", "1e5", "Normal speed sigma", "m/s",
              show_if={**visible, "velocity_distribution": ["gaussian"]}),
        Field("velocity_cut_min", "expr", "0", "Lower cut-off v_min", "m/s",
              show_if={**visible, "velocity_distribution": ["gaussian"]},
              help="No particle is emitted slower than v_min (>= 0; 0 = the surface)."),
        Field("velocity_cut_max", "expr", "", "Upper cut-off v_max", "m/s",
              show_if={**visible, "velocity_distribution": ["gaussian"]},
              help="Blank: no upper cut-off."),
        Field("velocity_weight", "choice", "flux", "Shape describes", choices=("flux", "phase_density"),
              show_if={**visible, "velocity_distribution": ["gaussian", "waterbag", "trapezoid", "arbitrary"]},
              help="flux: the shape is the current-flux distribution P(v_n) itself.  phase_density: the "
                   "shape is the phase-space density f(v_n) at the surface and P = v_n f(v_n) (a Gaussian "
                   "then is a drifting-Maxwellian flux, as WarpX 'gaussianflux'; a waterbag the constant-f "
                   "waterbag of Ignatov 2025)."),
        Field("velocity_min", "expr", "0", "Lowest normal speed v-", "m/s",
              show_if={**visible, "velocity_distribution": bounded}),
        Field("velocity_max", "expr", "2e5", "Highest normal speed v+", "m/s",
              show_if={**visible, "velocity_distribution": bounded}),
        Field("velocity_plateau", "expr", "0.5", "Plateau fraction", "",
              show_if={**visible, "velocity_distribution": ["trapezoid"]}),
        Field("velocity_pdf_0", "text", "0, 0\n1e5, 1\n2e5, 1\n3e5, 0", "Normal-speed table", "m/s",
              show_if={**visible, "velocity_distribution": ["arbitrary"]}),
        Field("velocity_table_kind", "choice", "flux", "Table gives", choices=("flux", "phase_density"),
              show_if={**visible, "velocity_distribution": ["arbitrary"]},
              help="flux: the weight is the current-flux distribution P(v_n).  phase_density: the "
                   "weight is the phase-space density f(v_n); VEXPACE samples P ~ v_n f(v_n)."),
        Field("transverse_distribution", "choice", "thermal", "Transverse velocities",
              choices=("thermal", "cold", "gaussian", "waterbag", "trapezoid", "arbitrary"),
              show_if={**visible, "velocity_distribution": ["cold", "maxwellian", "gaussian", "waterbag",
                                                            "waterbag_phase", "trapezoid", "arbitrary"]},
              help="Velocity along the surface and out of plane (symmetric about zero).  thermal: "
                   "Gaussian of sigma = sqrt(kT/m) at the emission temperature."),
        Field("transverse_width", "vec2", ["0", "0"], "Transverse sigma / half-width", "m/s",
              show_if={**visible, "transverse_distribution": ["gaussian", "waterbag", "trapezoid"]}),
        *[Field(f"velocity_pdf_{c}", "text", "-100000, 0\n0, 1\n100000, 0",
                ("Along-surface" if c == 1 else "Out-of-plane") + " offset table", "m/s",
                show_if={**visible, "transverse_distribution": ["arbitrary"]}) for c in (1, 2)],
        Field("velocity_version", "str", "2", "Velocity format", show_if={"model": ["__never__"]}),
    ]


LOADER = [
    Field("name", "str", "plasma"),
    Field("species", "str", "electrons"),
    Field("z0", "expr", "0", "Region z0", "m"),
    Field("z1", "expr", "1e-2", "Region z1", "m"),
    Field("y0", "expr", "0", "Region y0 / r0", "m"),
    Field("y1", "expr", "1e-2", "Region y1 / r1", "m"),
    Field("density", "expr", "1e15", "Density n(z,y)", "m^-3",
          help="Number or expression of z, y (or r)."),
    Field("ppc", "expr", "16", "Particles per cell"),
    Field("temperature", "expr", "0", "Temperature", "eV"),
    Field("drift", "vec3", ["0", "0", "0"], "Drift velocity", "m/s",
          help="(vz, vy/vr, vx/vtheta).  Non-relativistic value or gamma*v."),
    Field("quiet_start", "bool", False, "Quiet start (regular positions)"),
    Field("perturbation", "choice", "none", "Perturbation", choices=("none", "density", "velocity")),
    Field("pert_amplitude", "expr", "0.01", "Perturbation amplitude",
          help="density: relative amplitude;  velocity: m/s", show_if={"perturbation": ["density", "velocity"]}),
    Field("pert_mode", "expr", "1", "Mode number (along z)", show_if={"perturbation": ["density", "velocity"]}),
]

LOADER += velocity_fields()

EMISSION_MODELS = ("beam", "scl", "fowler_nordheim", "thermionic", "photo")
NORMALS = ("auto", "+z", "-z", "+y", "-y")
EMITTER = [
    Field("name", "str", "cathode"),
    Field("species", "str", "electrons"),
    Field("model", "choice", "scl", "Emission model", choices=EMISSION_MODELS,
          help="beam: prescribed current & energy.  scl: space-charge-limited (Gauss law / "
               "Child-Langmuir).  fowler_nordheim: field emission (Murphy-Good).  thermionic: "
               "Richardson-Dushman + Schottky.  photo: prescribed J(t) with excess energy."),
    Field("surface", "choice", "segment", "Emitting surface", choices=("segment", "object"),
          help="segment: straight line (z0,y0)-(z1,y1) (a point z0 in 1D).  object: the whole "
               "surface of a conductor object that faces vacuum."),
    Field("object", "str", "", "Object name", show_if={"surface": ["object"]}),
    Field("z0", "expr", "0", "Segment z0", "m", show_if={"surface": ["segment"]}),
    Field("y0", "expr", "0", "Segment y0 / r0", "m", show_if={"surface": ["segment"]}),
    Field("z1", "expr", "0", "Segment z1", "m", show_if={"surface": ["segment"]}),
    Field("y1", "expr", "1e-3", "Segment y1 / r1", "m", show_if={"surface": ["segment"]}),
    Field("normal", "choice", "auto", "Emission direction", choices=NORMALS, show_if={"surface": ["segment"]}),
    Field("current_density", "expr", "1e4", "Current density J(t)", "A/m^2",
          show_if={"model": ["beam", "photo"]}),
    Field("energy", "expr", "0", "Beam / excess energy", "eV", show_if={"model": ["beam", "photo"]}),
    Field("temperature", "expr", "0", "Emission temperature", "eV",
          show_if={"model": ["beam", "photo", "scl"]}),
    Field("work_function", "expr", "4.5", "Work function", "eV",
          show_if={"model": ["fowler_nordheim", "thermionic"]}),
    Field("beta", "expr", "1", "Field enhancement factor", "", show_if={"model": ["fowler_nordheim"]}),
    Field("cathode_temperature", "expr", "2000", "Cathode temperature", "K",
          show_if={"model": ["thermionic"]}),
    Field("richardson", "expr", "1.20173e6", "Richardson constant", "A/m^2/K^2",
          show_if={"model": ["thermionic"]}),
    Field("schottky", "bool", True, "Schottky barrier lowering", show_if={"model": ["thermionic"]}),
    Field("relax", "expr", "1.0", "Gauss-law relaxation factor", show_if={"model": ["scl"]}),
    Field("near_cathode_correction", "bool", False, "Coarse-mesh current correction", show_if={"model": ["scl"]}),
    Field("profile", "expr", "1", "Spatial profile f(z,y)", "",
          help="Multiplies the emitted current (e.g. gauss(r,0,1e-3))."),
    Field("particles_per_cell", "expr", "4", "Macro-particles per cell per step"),
    Field("t_start", "expr", "0", "Start time", "s"),
    Field("t_stop", "expr", "1e9", "Stop time", "s"),
]

EMITTER += velocity_fields(beam=True)

EXTFIELD_TYPES = ("uniform", "expression", "coil", "solenoid")
EXTFIELD = [
    Field("name", "str", "Bext"),
    Field("type", "choice", "uniform", "Type", choices=EXTFIELD_TYPES),
    Field("E", "vec3", ["0", "0", "0"], "Uniform E", "V/m", show_if={"type": ["uniform"]}),
    Field("B", "vec3", ["0", "0", "0"], "Uniform B", "T", show_if={"type": ["uniform"]}),
    Field("Ez", "str", "0", "Ez(z,y,t)", "V/m", show_if={"type": ["expression"]}),
    Field("Ey", "str", "0", "Ey / Er(z,y,t)", "V/m", show_if={"type": ["expression"]}),
    Field("Ex", "str", "0", "Ex / Etheta(z,y,t)", "V/m", show_if={"type": ["expression"]}),
    Field("Bz", "str", "0", "Bz(z,y,t)", "T", show_if={"type": ["expression"]}),
    Field("By", "str", "0", "By / Br(z,y,t)", "T", show_if={"type": ["expression"]}),
    Field("Bx", "str", "0", "Bx / Btheta(z,y,t)", "T", show_if={"type": ["expression"]}),
    Field("zc", "expr", "0", "Coil center z / solenoid start", "m", show_if={"type": ["coil", "solenoid"]}),
    Field("z_end", "expr", "1e-2", "Solenoid end z", "m", show_if={"type": ["solenoid"]}),
    Field("radius", "expr", "1e-2", "Coil radius", "m", show_if={"type": ["coil", "solenoid"]}),
    Field("ampere_turns", "expr", "1000", "Ampere-turns", "A", show_if={"type": ["coil", "solenoid"]}),
    Field("time_factor", "expr", "1", "Time factor f(t)"),
]

SOURCE_TYPES = ("laser", "tem_port", "plane_wave")
SOURCE = [
    Field("name", "str", "laser"),
    Field("type", "choice", "laser", "Type", choices=SOURCE_TYPES,
          help="EM only.  Current-sheet antenna launching a wave from plane z = z_position.  "
               "laser: Gaussian pulse/beam.  tem_port: TEM wave V(t) in a coax (RZ) or "
               "parallel-plate gap (ZY).  plane_wave: CW wave with ramp."),
    Field("z_position", "expr", "0", "Antenna plane z", "m"),
    Field("direction", "choice", "+z", "Propagation", choices=("+z", "-z")),
    Field("wavelength", "expr", "800e-9", "Wavelength", "m", show_if={"type": ["laser", "plane_wave"]}),
    Field("a0", "expr", "0.1", "Normalized amplitude a0", "", show_if={"type": ["laser", "plane_wave"]}),
    Field("polarization", "choice", "x", "Polarization", choices=("x", "y", "r"),
          show_if={"type": ["laser", "plane_wave"]},
          help="1D: x or y.  ZY: x = out of plane, y = in plane.  RZ: r (radial).")
    ,
    Field("duration", "expr", "30e-15", "Pulse duration (FWHM intensity)", "s", show_if={"type": ["laser"]}),
    Field("t_peak", "expr", "60e-15", "Peak time at antenna", "s", show_if={"type": ["laser"]}),
    Field("waist", "expr", "0", "Waist w0 (0 = plane)", "m", show_if={"type": ["laser"]}),
    Field("y_center", "expr", "0", "Transverse center", "m", show_if={"type": ["laser"]}),
    Field("focus_z", "expr", "0", "Focal plane z", "m", show_if={"type": ["laser"]}),
    Field("ramp", "expr", "10e-15", "Ramp time", "s", show_if={"type": ["plane_wave"]}),
    Field("voltage", "expr", "1e5*min(t/1e-9,1)", "Port voltage V(t)", "V", show_if={"type": ["tem_port"]}),
    Field("inner", "expr", "1e-3", "Inner radius / gap start", "m", show_if={"type": ["tem_port"]}),
    Field("outer", "expr", "2e-3", "Outer radius / gap end", "m", show_if={"type": ["tem_port"]}),
]

PROBE_QTY = ("Ez", "Ey", "Ex", "Bz", "By", "Bx", "phi", "rho")
PROBE = [
    Field("name", "str", "probe"),
    Field("quantity", "choice", "Ez", "Quantity", choices=PROBE_QTY,
          help="Value at one point vs time (history column probe_<name>).  Components: Ey=Er, "
               "Ex=Etheta in RZ.  In 1D: Ex,Ey transverse."),
    Field("z", "expr", "0", "z", "m"),
    Field("y", "expr", "0", "y / r", "m"),
]

LINE_PROBE = [
    Field("name", "str", "phi"),
    Field("quantity", "choice", "phi", "Quantity", choices=PROBE_QTY,
          help="The quantity is sampled along a straight line every step of the history; its minimum "
               "and/or maximum and the position where it occurs are recorded.  Example: phi along z on "
               "the emission axis gives the potential minimum (virtual-cathode depth) phi_min and its "
               "position z_min.  The live monitor can also show the whole profile (Field: 'line: <name>')."),
    Field("extremum", "choice", "min", "Record", choices=("min", "max", "min and max"),
          help="History columns, for a probe named 'phi' along z:  always probe_phi_avg (average along "
               "the line);  min -> probe_phi_min [V] and probe_phi_zmin [m];  max -> probe_phi_max and "
               "probe_phi_zmax."),
    Field("along", "choice", "z", "Line along", choices=("z", "y"),
          help="z: the line z_from..z_to at a fixed y (r in RZ).  y: the line y_from..y_to at a fixed z."),
    Field("y", "expr", "0", "at y / r", "m", show_if={"along": ["z"]}),
    Field("z", "expr", "0", "at z", "m", show_if={"along": ["y"]}),
    Field("start", "expr", "0", "from", "m"),
    Field("end", "expr", "1e-3", "to", "m"),
]

POWERLINE = [
    Field("name", "str", "port_power"),
    Field("mode", "choice", "instantaneous", "Monitor type",
          choices=("instantaneous", "spectral", "both"),
          help="Instantaneous: existing signed P(t) history. Spectral: FFT the boundary fields first "
               "(2D-ZY EM). Both keeps the history and adds a frequency-resolved power spectrum."),
    Field("spectral_normal", "choice", "positive", "Spectral outward normal",
          choices=("positive", "negative"), show_if={"mode": ["spectral", "both"]},
          help="Positive: +z or +y (right/top); negative: -z or -y (left/bottom). "
               "Only changes spectral power; the legacy history retains its original sign."),
    Field("orientation", "choice", "z", "Line of constant", choices=("z", "y")),
    Field("position", "expr", "0", "Position of line", "m"),
    Field("start", "expr", "0", "From", "m"),
    Field("end", "expr", "1e-2", "To", "m"),
]

DIAGNOSTICS = [
    Field("output_dir", "str", "output", "Output folder",
          help="Relative to the project file location."),
    Field("history_every", "expr", "10", "History every N steps"),
    Field("spectral_every", "expr", "1", "Spectral power sample every N steps",
          help="For spectral/both power monitors only. Nyquist = 1/(2*N*dt). "
               "Use every step for highest frequency coverage."),
    Field("spectral_start", "expr", "0", "Spectral power start time", "s",
          help="Choose a late time to exclude startup transients."),
    Field("spectral_end", "expr", "", "Spectral power end time", "s",
          help="Blank: use all remaining samples through the end of the run."),
    Field("spectral_window", "choice", "hann", "Spectral power FFT window",
          choices=("hann", "rectangular"), help="Hann reduces leakage; sum the bins in each peak. "
               "Rectangular preserves the exact mean AC power by Parseval."),
    Field("field_every", "expr", "200", "Field snapshot every N steps"),
    Field("particle_every", "expr", "200", "Particle snapshot every N steps"),
    Field("max_dump_particles", "expr", "50000", "Max particles per snapshot"),
    Field("live_every", "expr", "50", "Live plot update every N steps"),
    Field("energy_enabled", "bool", False, "Energy conversion diagnostics",
          help="Passive measurements for 2D-ZY electromagnetic Boris/full-motion runs. Adds work, "
               "load loss, electrode impact energy and selected particle histories without changing forces."),
    Field("energy_direct_rf", "bool", False, "Direct RF work every particle push", show_if={"energy_enabled":[True]},
          help="Explicit -q(E-Emean).dBoris at every existing push. Adds direct RF work/power and particle-grid checks to History; does not change forces. Available after reference freeze."),
    Field("energy_rf_push_trace", "bool", False, "Save gathered RF fields every push (selected IDs)",
          show_if={"energy_enabled":[True], "energy_direct_rf":[True]},
          help="Optional buffered NPZ traces for the same deterministic ID sample below, including absorption pushes. Can produce large files. Integration always runs every push, regardless of output cadence."),
    Field("energy_start", "expr", "0", "Mean-field reference starts at", "s", show_if={"energy_enabled":[True]},
          help="Choose a time after the mode settles. Fields continue evolving normally."),
    Field("energy_reference_time", "expr", "10e-9", "Mean-field reference duration", "s", show_if={"energy_enabled":[True]}),
    Field("energy_block_time", "expr", "5e-9", "Grid work averaging block", "s", show_if={"energy_enabled":[True]}),
    Field("energy_track_every", "expr", "20", "Tracked-particle write interval (steps)", show_if={"energy_enabled":[True]}),
    Field("energy_track_stride", "expr", "100", "Track one particle ID in every", show_if={"energy_enabled":[True]},
          help="Deterministic selection per rank, independent of the solver random generator. 1 tracks every particle."),
    Field("energy_hub_y", "expr", "", "Optional hub-reference y", "m", show_if={"energy_enabled":[True]},
          help="Empty disables hub crossings. A plane inside the domain records selected trajectories crossing either way."),
    Field("energy_hist_bins", "expr", "64", "Impact-energy histogram bins", show_if={"energy_enabled":[True]}),
    Field("energy_hist_max_eV", "expr", "100e3", "Impact histogram upper energy", "eV", show_if={"energy_enabled":[True]},
          help="Higher-energy impacts are retained in a separate overflow bin."),
    Field("energy_save_work_grids", "bool", False, "Save block-mean E and J grids", show_if={"energy_enabled":[True]}),
]

PARALLEL = [
    Field("backend", "choice", "default", "Compute backend",
          choices=("default", "cpu", "gpu", "auto"),
          choice_labels={"default": "Default (environment or CPU)", "cpu": "CPU",
                         "gpu": "GPU", "auto": "Auto (GPU if available)"},
          help="Select where the solver runs. GPU uses the detected CUDA device and reports "
               "any fallback in the run log. A command-line --backend overrides this setting."),
    Field("mode", "choice", "threads", "Parallel mode", choices=("serial", "threads", "mpi"),
          help="threads: shared-memory multi-core (numba), one process.  mpi: particle decomposition "
               "over several processes (mpi4py + an MPI library); Run starts 'mpiexec -n <ranks>' "
               "automatically.  The field solve is repeated on every rank, so MPI pays off for "
               "particle-dominated runs (many particles per cell)."),
    Field("ranks", "int", 4, "MPI processes (ranks)", show_if={"mode": ["mpi"]}),
    Field("threads", "int", 0, "Threads per process (0 = auto)",
          help="0 = all cores for 'threads'; with MPI, 0 = cores / ranks for each process."),
]

SWEEP = [
    Field("enabled", "bool", False, "Enable parametric sweep"),
    Field("parameter", "str", "", "Parameter name"),
    Field("values", "str", "linspace(0,1,5)", "Values (list or expression)"),
    Field("workers", "int", 2, "Parallel workers"),
]

SINGLE_SECTIONS = {
    "simulation": SIMULATION,
    "domain": DOMAIN,
    "diagnostics": DIAGNOSTICS,
    "parallel": PARALLEL,
    "sweep": SWEEP,
}
LIST_SECTIONS = {
    "mesh_refinements": MESH_REFINE,
    "objects": OBJECT,
    "species": SPECIES,
    "loaders": LOADER,
    "emitters": EMITTER,
    "external_fields": EXTFIELD,
    "sources": SOURCE,
    "probes": PROBE,
    "line_probes": LINE_PROBE,
    "power_lines": POWERLINE,
}
SECTION_TITLES = {
    "parameters": "Parameters",
    "simulation": "Study / Solver",
    "domain": "Domain & Mesh",
    "mesh_refinements": "Mesh Refinement",
    "boundaries": "Boundaries",
    "objects": "Geometry Objects",
    "species": "Species",
    "loaders": "Particle Loading",
    "emitters": "Emission",
    "external_fields": "Applied Fields",
    "sources": "EM Sources / Ports",
    "probes": "Point Probes",
    "line_probes": "Line Probes (min / max)",
    "power_lines": "Power Monitors",
    "diagnostics": "Output",
    "parallel": "Parallel",
    "sweep": "Parametric Sweep",
}


def defaults(fields):
    out = {}
    for f in fields:
        v = f.default
        out[f.name] = list(v) if isinstance(v, list) else v
    return out


def is_visible(f: Field, values: dict) -> bool:
    for k, allowed in f.show_if.items():
        if values.get(k) not in allowed:
            return False
    return True


# ----------------------------------------------------------------------------------------------
# Plain-language meaning of every input that has no help text above.  Shown as tooltips and in the
# "Meaning of the settings" paragraph at the end of every form.
DESCRIPTIONS = {
    "simulation": {
        "t_end": "Physical time to simulate. The number of steps is End time / dt.",
        "relativistic": "On: momentum u = gamma v is pushed (needed above ~10 keV). Off: classical "
                        "Newtonian push (gamma = 1).",
        "seed": "Seed of the random-number generator (particle positions, thermal velocities). The same "
                "seed reproduces the same run.",
        "max_particles": "Safety limit on the number of macro-particles; the run stops with a message when "
                         "it is exceeded (protects memory when, e.g., emission runs away).",
    },
    "domain": {
        "z_min": "Lower end of the simulation box along z (the axial direction in RZ).",
        "z_max": "Upper end of the simulation box along z.",
        "nz": "Number of cells along z of the background (uniform) mesh; dz = (z max - z min) / nz. "
              "Mesh Refinement can add finer cells locally.",
        "y_max": "Upper end of the box along y (the radius r in RZ).",
        "ny": "Number of cells along y / r of the background mesh.",
    },
    "boundaries": {
        "voltage": "Potential of this side when it is a conductor (V). May depend on time t, e.g. "
                   "V0*min(t/1e-9,1) for a 1 ns ramp.",
        "particles": "absorb: particles leaving through this side are removed (and counted as current). "
                     "reflect: specular reflection. periodic: they re-enter at the opposite side.",
        "absorber_cells": "Thickness (in cells) of the graded absorbing layer of an open EM boundary; "
                          "16-32 is typical.",
    },
    "diagnostics": {
        "history_every": "How often (in steps) currents, energies, probes and powers are written to the "
                         "history (History plot and history.csv).",
        "field_every": "How often (in steps) full field maps (phi, rho, E, B) are saved for the Results tab.",
        "particle_every": "How often (in steps) particle snapshots (positions, momenta) are saved.",
        "max_dump_particles": "Maximum number of particles stored per snapshot (a random subset is saved "
                              "when there are more).",
        "live_every": "How often (in steps) the Live monitor is refreshed while the run proceeds.",
    },
    "parallel": {
        "ranks": "Number of MPI processes started by Run (mpiexec -n ranks). Particles are divided among "
                 "them; every rank solves the fields.",
    },
    "sweep": {
        "enabled": "Run the model several times, once per value of the chosen parameter.",
        "parameter": "Name of a global parameter (from Parameters) to vary, e.g. Jn or V0.",
        "values": "Values for the sweep: a list [1, 2, 3] or an expression such as linspace(0.6, 1.3, 8).",
        "workers": "Number of sweep runs executed at the same time.",
    },
    "mesh_refinements": {
        "name": "Label of this refinement region.",
        "enabled": "Untick to keep the region in the model but not use it.",
        "start": "Where the refined band begins (z or y/r, see Refine along).",
        "end": "Where the refined band ends.",
        "size": "Target cell size inside the band (m), e.g. 1/10 of the emitter width.",
    },
    "objects": {
        "name": "Label of the object (used for current diagnostics I_<name> and in emitters on objects).",
        "shape": "Geometric shape. rectangle: z0..z1 x y0..y1. circle / annulus / ellipse: centre and "
                 "radii. polygon: list of corner points. expression: inside where the expression is true.",
        "z0": "Lower z corner of the rectangle.",
        "z1": "Upper z corner of the rectangle.",
        "y0": "Lower y (r) corner of the rectangle.",
        "y1": "Upper y (r) corner of the rectangle.",
        "zc": "Centre z of the circle / annulus / ellipse.",
        "yc": "Centre y (r) of the circle / annulus / ellipse.",
        "radius": "Radius of the circle (outer radius of the annulus).",
        "radius_inner": "Inner radius of the annulus (the hole).",
        "a": "Semi-axis of the ellipse along z.",
        "b": "Semi-axis of the ellipse along y.",
        "points": "Polygon corners as 'z1,y1; z2,y2; ...' (expressions allowed).",
        "expression": "Logical expression of z and y (r) that is true inside the object, e.g. "
                      "(z-1e-3)**2 + y**2 < (5e-4)**2.",
        "voltage": "Potential of a conductor object (V); may depend on time t.",
        "eps_r": "Relative permittivity of a dielectric object.",
        "Q": "Target loaded quality factor of the resonator due to this lossy load (Q specification).",
        "frequency": "Frequency of the mode for which the loaded Q is specified (Hz).",
        "sigma": "Electrical conductivity of the lossy load (S/m), when the loss is given directly.",
        "cal_period": "Period of the slow-wave structure for the Q calibration (optional): the cold test then "
                      "drives every period with the mode phase, so only the wanted mode is excited.",
        "cal_phase": "Phase advance per period of the calibrated mode (pi for the pi mode).",
    },
    "species": {
        "name": "Label of the species, used by Particle Loading and Emission.",
        "preset": "Particle type with known charge and mass (electron, proton, ions...). custom: give the "
                  "charge and mass yourself.",
        "charge": "Charge in units of the elementary charge e (electron = -1).",
        "mass": "Mass in kg (constants me, mp, amu may be used).",
    },
    "loaders": {
        "name": "Label of this initial particle load.",
        "species": "Which species is loaded.",
        "z0": "Lower z of the loaded region.",
        "z1": "Upper z of the loaded region.",
        "y0": "Lower y (r) of the loaded region.",
        "y1": "Upper y (r) of the loaded region.",
        "ppc": "Macro-particles per cell. More particles = less noise, slower run.",
        "temperature": "Thermal energy kT of the loaded particles (eV); 0 = cold.",
        "quiet_start": "Place particles on a regular sub-grid (and, with a temperature and >= 16 per "
                       "cell, on exact Maxwellian quantiles) for very low initial noise.",
        "perturbation": "Optional small sinusoidal perturbation to seed a wave or instability: of the "
                        "density or of the z velocity.",
        "pert_mode": "Number of wavelengths of the perturbation across the loaded region along z.",
    },
    "emitters": {
        "name": "Label of the emitter (current diagnostic Iemit_<name>).",
        "species": "Species of the emitted particles (usually electrons).",
        "object": "Name of the geometry object whose whole surface emits.",
        "z0": "z of the first end of the emitting segment.",
        "y0": "y (r) of the first end of the emitting segment.",
        "z1": "z of the second end of the emitting segment.",
        "y1": "y (r) of the second end of the emitting segment.",
        "normal": "Direction in which particles are emitted. auto: into the vacuum side; or force +z, -z, "
                  "+y, -y.",
        "current_density": "Prescribed emitted current density (A/m^2) for the beam and photo models; "
                           "may depend on time t. Above the space-charge limit a virtual cathode forms.",
        "energy": "beam: kinetic energy of every injected particle (eV). photo: maximum excess energy "
                  "(uniform 0..E). 0 = emitted at rest.",
        "temperature": "Thermal spread kT of the emission velocities (eV); 0 = cold emission.",
        "work_function": "Work function of the cathode material (eV), used by Fowler-Nordheim and "
                         "thermionic emission.",
        "beta": "Local field enhancement (Fowler-Nordheim): the surface field is multiplied by beta "
                "(tips, roughness).",
        "cathode_temperature": "Cathode temperature for thermionic (Richardson-Dushman) emission (K).",
        "richardson": "Richardson constant A_R (A/m^2/K^2); 1.2e6 is the theoretical value.",
        "schottky": "Include Schottky barrier lowering by the surface field in thermionic emission.",
        "relax": "Fraction of the Gauss-law charge emitted per step by the space-charge-limited model "
                 "(1 = full; lower values damp oscillations of the emitted current).",
        "near_cathode_correction": "Off: Gauss-law emission, whose current is a little too high on a coarse mesh. "
                                   "On: adds the charge that the mesh misses right next to the cathode, so that the "
                                   "current is close to the Child-Langmuir law with few cells across the gap. "
                                   "For flat cathodes along z or y (r), also the inner or outer "
                                   "cylinder of a coaxial diode in RZ. Round or tilted cathodes stop with a message.",
        "particles_per_cell": "Macro-particles created per surface panel (cell) and per time step.",
        "t_start": "Emission starts at this time (s).",
        "t_stop": "Emission stops at this time (s).",
    },
    "external_fields": {
        "name": "Label of this applied field.",
        "type": "uniform: constant E and B. expression: E(z,y,t), B(z,y,t) formulas. coil: one current "
                "loop. solenoid: finite solenoid of current loops.",
        "E": "Constant applied electric field [z, y, x] components (V/m); in RZ [z, r, theta].",
        "B": "Constant applied magnetic field [z, y, x] components (T); in RZ [z, r, theta]. An axial "
             "field is [Bz, 0, 0].",
        "Ez": "Applied E_z as an expression of z, y (r) and t (V/m).",
        "Ey": "Applied E_y (E_r in RZ) as an expression (V/m).",
        "Ex": "Applied E_x (E_theta in RZ) as an expression (V/m).",
        "Bz": "Applied B_z as an expression of z, y (r) and t (T).",
        "By": "Applied B_y (B_r in RZ) as an expression (T).",
        "Bx": "Applied B_x (B_theta in RZ) as an expression (T).",
        "zc": "Axial position of the coil (start of the solenoid).",
        "z_end": "Axial end of the solenoid.",
        "radius": "Radius of the coil / solenoid windings.",
        "ampere_turns": "Current times number of turns (A-turns) of the coil or solenoid.",
        "time_factor": "Multiplies the whole applied field: f(t), e.g. 1 or sin(2*pi*1e9*t).",
    },
    "sources": {
        "name": "Label of the EM source.",
        "z_position": "Axial plane where the antenna radiates (a few cells inside an absorbing "
                      "boundary).",
        "direction": "Direction of propagation of the launched wave.",
        "wavelength": "Vacuum wavelength of the laser / wave (m).",
        "a0": "Normalized vector potential a0 = e E / (m c w); 1 is relativistic intensity.",
        "duration": "Pulse length, full width at half maximum of the intensity (s). For WarpX's 1/e "
                    "field duration divide by 1.177.",
        "t_peak": "Time at which the pulse peak passes the antenna (s).",
        "waist": "Gaussian beam waist w0 (m); 0 = transversely uniform plane wave.",
        "y_center": "Transverse position of the beam axis (y or r).",
        "focus_z": "Axial position of the focal plane.",
        "ramp": "Rise time of a continuous wave / port voltage (s).",
        "voltage": "TEM port driving voltage V(t) (V).",
        "inner": "Inner conductor radius (RZ coax) or start of the gap (ZY) of the TEM port.",
        "outer": "Outer conductor radius (RZ coax) or end of the gap (ZY).",
    },
    "probes": {
        "name": "Label of the probe; its history column is probe_<name>.",
        "z": "z position of the probe point.",
        "y": "y (r) position of the probe point.",
    },
    "line_probes": {
        "name": "Label; history columns probe_<name>_avg (line average), probe_<name>_min / _zmin "
                "(and _max / _zmax).",
        "y": "y (r) of the line when it runs along z.",
        "z": "z of the line when it runs along y.",
        "start": "Start of the line (z or y).",
        "end": "End of the line (z or y).",
    },
    "power_lines": {
        "name": "Label; the Poynting power through the line is the history column P_<name>.",
        "orientation": "z: a line of constant z (power flowing along z). y: a line of constant y.",
        "position": "The constant coordinate of the line.",
        "start": "Start of the line along the other coordinate.",
        "end": "End of the line along the other coordinate.",
    },
}


def _apply_descriptions():
    secs = dict(SINGLE_SECTIONS)
    secs.update(LIST_SECTIONS)
    secs["boundaries"] = BOUNDARY
    for sec, d in DESCRIPTIONS.items():
        for f in secs.get(sec, []):
            if not f.help and f.name in d:
                f.help = d[f.name]


_apply_descriptions()
