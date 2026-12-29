"""The PIC simulation engine: builds every component from a model and runs the loop.

Electrostatic cycle (per step)
    gather E(x^n) + applied fields -> Boris push -> particle boundaries ->
    emission -> charge deposit -> FEM Poisson solve (scikit-fem) -> E^{n+1}

Electromagnetic cycle (per step)
    gather E^n, B^n -> Boris push -> boundaries (clip) -> emission ->
    Esirkepov current deposit -> antennas -> B^{n+1/2} -> E^{n+1} -> B^{n+1}
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from ..compat import trapezoid

from .. import constants as C
from ..diagnostics.output import Output
from ..fields.external import ExternalFields
from ..fields import fdtd_kernels as FK
from ..fields.fdtd import Yee1D, Yee2D, binomial_filter
from ..fields.poisson import PoissonFEM, electrode_field, gradient_field
from ..mesh.grid import CONDUCTOR, DIELECTRIC, Grid, Materials, grid_from_model
from ..model.model import complete, evaluator
from ..particles import kernels as K
from ..particles.species import Species
from ..sources.emitters import Emitter
from ..sources.em_sources import WaveSource
from ..sources.loaders import load_particles
from .parallel import configure_threads, get_comm

PBC = {"absorb": 0, "reflect": 1, "periodic": 2}
COMP_NAMES = {"1D-Z": ("z", "y", "x"), "2D-ZY": ("z", "y", "x"), "2D-RZ": ("z", "r", "theta")}
GUARD = 2


def decimate_minmax(H, nbins=2000):
    """Reduce a (n, ncol) time series to about 2*nbins rows while keeping, for every column, the
    minimum and maximum inside each bin (so oscillation envelopes and spikes stay visible)."""
    n = len(H)
    if n <= 2 * nbins or H.ndim != 2:
        return H
    edges = np.linspace(0, n, nbins + 1).astype(int)
    lo = np.minimum.reduceat(H, edges[:-1], axis=0)
    hi = np.maximum.reduceat(H, edges[:-1], axis=0)
    first, last = H[edges[:-1]], H[edges[1:] - 1]
    out = np.empty((2 * nbins, H.shape[1]))
    out[0::2], out[1::2] = lo, hi
    out[0::2, :2], out[1::2, :2] = first[:, :2], last[:, :2]      # step, t: bin start / end
    return out


class Simulation:
    def __init__(self, model, out_dir=None, comm=None, log=None, write_output=True,
                 base_dir=None, backend=None):
        self.model = m = complete(model)
        from .work_centered import validate as validate_coupling
        validate_coupling(m)  # reject before any output folder is touched
        self.work_centered = m['simulation'].get('em_coupling','legacy') == 'work-centered'
        if m['diagnostics'].get('energy_enabled', False):
            # Reject unsupported diagnostics before Output can touch a folder.
            from ..diagnostics.energy import EnergyDiagnostics
            EnergyDiagnostics.validate(m)
        self.ev = ev = evaluator(m)
        from ..fields import wall_treatment
        self.wall_treatment = wall_treatment.resolve(m, ev)
        errors = wall_treatment.problems(m, ev)
        if errors:
            raise ValueError("\n".join(errors))
        self.log_fn = log
        self.comm = comm if comm is not None else get_comm(m["parallel"]["mode"])
        self.rank, self.size = self.comm.rank, self.comm.size
        self.nchunk = configure_threads(m["parallel"]["mode"], int(m["parallel"].get("threads", 0) or 0),
                                        self.comm)
        # Explicit run options override the model; old projects inherit the environment.
        from ..gpu import select as select_backend
        if backend is None:
            configured = m["parallel"].get("backend", "default")
            backend = None if configured == "default" else configured
        if self.wall_treatment != "staircase":
            from ..gpu import requested
            if requested(backend) != "cpu":
                self.log("WARNING: this wall treatment runs on the CPU only; the GPU setting is ignored.")
            backend = "cpu"
        self.gpu = select_backend(backend, self.rank, self.log)
        self.K = self.gpu.kernels() if self.gpu is not None else K
        sim, dom = m["simulation"], m["domain"]
        self.geometry = sim["geometry"]
        self.em = sim["solver"] == "electromagnetic"
        # This is a global EM field/circuit choice, independent of device geometry.
        # Preserve the legacy held/floating behavior for existing project files.
        self.em_conductors = str(sim.get("em_conductors", "held at their potentials"))
        allowed_em_conductors = {
            "held at their potentials", "floating", "rf-compatible dc bias", "pec only"
        }
        if self.em and self.em_conductors not in allowed_em_conductors:
            raise ValueError(f"Unsupported EM conductor/bias model: {self.em_conductors!r}")
        self.rel = bool(sim["relativistic"])
        self.smooth = int(sim.get("smoothing", 0) or 0)
        self.j_filter = int(sim.get("current_filter", 0) or 0)
        g = self.grid = grid_from_model(m, ev, axis_correction=bool(sim.get("axis_correction", True)))
        if self.em and not g.uniform:
            raise ValueError("Mesh refinement is available for the electrostatic solver only "
                             "(the Yee FDTD solver needs a uniform grid). Disable the refinement regions.")
        bnd = m["boundaries"]
        if g.rz and g.on_axis:
            bnd["y_min"]["field"] = "axis"
        self.bnd = bnd
        if any(o.get("material") == "macroscopic" for o in m["objects"]):
            if not self.em or self.geometry != "2D-ZY":
                raise ValueError("Macroscopic materials currently require the planar 2D electromagnetic solver.")
        self.mats = Materials(g, m["objects"], bnd, ev)
        self.pz = bnd["z_min"]["field"] == "periodic"
        self.py = g.dim == 2 and bnd["y_min"]["field"] == "periodic"
        self.hand = 1.0 if g.rz else -1.0
        self.comp = COMP_NAMES[self.geometry]
        # particle boundary codes
        pb = []
        for side in ("z_min", "z_max", "y_min", "y_max"):
            b = bnd[side]
            if b["field"] == "periodic":
                pb.append(2)
            elif b["field"] == "axis":
                pb.append(3)
            else:
                pb.append(PBC.get(b["particles"], 0))
        self.pbc = np.array(pb, dtype=np.int64)
        self.species = [Species(s, ev, i) for i, s in enumerate(m["species"])]
        self.sp_by_name = {s.name: s for s in self.species}
        self.vfuncs = [ev.func_t(cnd["voltage"]) for cnd in self.mats.conductors]
        self.v_td = any(ev.is_time_dependent(cnd["voltage"]) for cnd in self.mats.conductors)
        if self.em and self.em_conductors == "rf-compatible dc bias" and self.v_td:
            raise ValueError(
                "'DC bias, RF free' requires time-independent electrode voltages. "
                "Use an explicit electromagnetic source or a validated circuit model for time-dependent bias."
            )
        self.log(g.info())
        t0 = time.time()
        self.local_es = None
        if hasattr(g, "local_mesh"):
            from ..fields.local_es import LocalElectrostatics
            self.local_es = LocalElectrostatics(g, self.mats, m, ev)
            self.poisson = self.local_es
            self.log(f"Fixed local mesh: {len(g.local_mesh.points):,} nodes, "
                     f"{len(g.local_mesh.triangles):,} P1 triangles")
        else:
            self.poisson = PoissonFEM(g, self.mats, self.pz, self.py)
        if self.local_es is not None:
            self.log(f"Local P1 Poisson operator assembled and factorized "
                     f"({len(g.local_mesh.points):,} nodes, {len(self.mats.conductors)} conductors) "
                     f"in {time.time() - t0:.2f} s")
        else:
            self.log(f"scikit-fem Poisson operator assembled and factorized ({g.nnodes} nodes, "
                     f"{len(self.mats.conductors)} conductors) in {time.time() - t0:.2f} s")
        self.ext = ExternalFields(m["external_fields"], g, ev)
        self.has_obj = bool((self.mats.cell_obj >= 0).any())
        self.obj_names = [o.get("name", f"obj{i}") for i, o in enumerate(m["objects"])]
        # Object histories are opt-in; these flags never affect material physics.
        self.obj_cur = [i for i, o in enumerate(m["objects"])
                        if o.get("record_current", False)
                        and o.get("material", "conductor") in ("conductor", "surface_impedance", "dielectric", "absorber")]
        self.obj_cur_slot = np.full(len(m["objects"]), -1, dtype=int)
        self.obj_cur_slot[self.obj_cur] = np.arange(len(self.obj_cur))
        self.voltage_history = [i for i, cnd in enumerate(self.mats.conductors)
                                if cnd['source'] == 'boundary'
                                or m['objects'][cnd['object']].get('record_voltage', False)]
        self.obj_mat = [o.get("material", "conductor") for o in m["objects"]]
        self.obj_collect = [bool(o.get("collect_charge", True)) for o in m["objects"]]
        self.rng = np.random.default_rng(int(sim.get("seed", 12345)) + 7919 * self.rank)
        self.conformal_cavity = None
        self.aligned_wall = None
        if self.wall_treatment != "staircase":
            if self.size != 1:
                raise ValueError("Conformal and grid-aligned wall treatments run in a single process (no MPI).")
            self.log(f"Wall treatment: {wall_treatment.LABELS[self.wall_treatment]}")
        if self.wall_treatment == "aligned":
            from ..particles.aligned_wall import AlignedWall
            self.aligned_wall = AlignedWall(g, self.mats, m)
        elif self.wall_treatment == "conformal":
            from ..fields.open_conformal import from_model as open_solver
            self.conformal_cavity = open_solver(g, self.mats, bnd, m["objects"], ev)
            if self.conformal_cavity.wall_trajectory.slivers:
                self.log(f"  {self.conformal_cavity.wall_trajectory.slivers} wall slivers below the mesh "
                         "resolution were smoothed")
        elif self.wall_treatment != "staircase":
            from ..fields.conformal_cavity import ConformalCavity2D
            enclosure = self.mats.shapes[0]
            if (enclosure.p[0] > g.z_min or enclosure.p[1] < g.z_max or
                    enclosure.p[2] > g.y_min or enclosure.p[3] < g.y_max):
                raise ValueError("The conformal cavity metal enclosure must fill the grid.")
            wall = m["objects"][0]
            sigma = ev.num(wall["surface_sigma"]) if wall["material"]=="surface_impedance" else None
            if sigma is not None and (not np.isfinite(sigma) or sigma<=0):
                raise ValueError("Conformal wall conductivity must be positive and finite.")
            self.conformal_cavity = ConformalCavity2D(
                g, self.mats, bnd, sigma, offgrid_grating=self.wall_treatment == "conformal grating cavity")
        # true metal shape, only for the plots
        self.metal_shape = {} if self.conformal_cavity is None else wall_treatment.metal_outline(self.conformal_cavity)
        self.open_cut = self.conformal_cavity if self.wall_treatment == "conformal" else None
        self.wall_impact = None         # surface normals of this step's wall hits (conformal walls)
        self.statics = self.wall_charge = None
        self.bias_phi = None            # potential of the electrode voltages (set here with conformal walls)
        if self.open_cut is not None:
            self._conformal_statics(m)
        # time step -------------------------------------------------------------
        self.t_end = ev.num(sim["t_end"])
        self.dt = self._choose_dt()
        ns = sim.get("n_steps", "")
        self.n_steps = int(ev.num(ns)) if str(ns).strip() not in ("", "None") else \
            int(math.ceil(self.t_end / self.dt - 1e-9))
        self.t = 0.0
        self.step_count = 0
        # particles -----------------------------------------------------------------
        for ld in m["loaders"]:
            sp = self.sp_by_name[ld["species"]]
            if self.local_es is not None:
                from ..fields.local_es import load_local_particles
                n = load_local_particles(ld, sp, self.local_es, ev, self.rng, self.rank, self.size)
            else:
                vacuum = None
                if self.conformal_cavity is not None:
                    vacuum = self.conformal_cavity.vacuum
                n = load_particles(ld, sp, g, self.mats, ev, self.rng, self.rank, self.size, vacuum=vacuum)
            self.log(f"Loaded {self.comm.allsum(n)} macro-particles of '{sp.name}' ({ld['name']})")
        if self.local_es is not None:
            from ..fields.local_es import LocalEmitter
            self.emitters = [LocalEmitter(self.local_es, e, self.sp_by_name[e["species"]],
                              g, self.mats, ev, sim["solver"], objects=m["objects"])
                             for e in m["emitters"]]
        else:
            self.emitters = [Emitter(e, self.sp_by_name[e["species"]], g, self.mats, ev, sim["solver"],
                                     objects=m["objects"], walls=self.wall_charge) for e in m["emitters"]]
        for e in self.emitters:
            self.log(f"Emitter '{e.name}' ({e.model}): {e.npanel} panels"
                     f"{', reaction surface field' if e.react_idx and not self.em else ''}")
            if e.model == "scl" and not self.em and not e.react_idx:
                self.log(f"  WARNING: emitter '{e.name}' is not aligned with conductor nodes; the Gauss-law "
                         f"emission falls back to a finite-difference surface field (less stable). Use an "
                         f"axis-aligned segment on a conductor or 'surface = object'.")
        # fields --------------------------------------------------------------------
        self.F = np.zeros((6,) + g.shape)
        self.F_gather = np.zeros_like(self.F)      # fields gathered at nodes (energy-conserving mode)
        self.pusher = {"boris": 0, "vay": 1, "higuera": 2}.get(str(sim.get("particle_pusher", "boris")), 0)
        fg = str(sim.get("field_gathering", "auto"))
        self.gather_ec = (fg == "energy-conserving") or (fg == "auto" and self.em)
        if self.local_es is not None and fg == "auto":
            self.gather_ec = True
            self.log("Local P1 mesh: auto gathers E directly from the triangle potential gradient.")
        if self.gather_ec and self.em and self.smooth:
            self.gather_ec = False
            self.log("  note: smoothing of the gathered fields requires momentum-conserving gathering; "
                     "using it for this run")
        for e in self.emitters:
            e.set_gathering(self.gather_ec)
        self.ic2 = K.INV_C2 if self.rel else 0.0
        self.phi = np.zeros(g.shape)
        self.rho = np.zeros(g.shape)
        self.static_rhs = np.zeros(g.shape)       # charge stuck on dielectrics (ES)
        self.Bself = None
        self.vol_density = g.node_volume.copy()
        if self.pz:
            self.vol_density[0] *= 2
            self.vol_density[-1] *= 2
        if self.py:
            self.vol_density[:, 0] *= 2
            self.vol_density[:, -1] *= 2
        if self.em:
            if self.conformal_cavity is not None:
                self.yee = self.conformal_cavity
            elif g.dim == 1:
                self.yee = Yee1D(g, self.mats, bnd)
            elif self.gpu is not None:
                from ..gpu.fdtd import GPUYee2D
                self.yee = GPUYee2D(g, self.mats, bnd)
            else:
                self.yee = Yee2D(g, self.mats, bnd)
            self.axis_factor = 3.0 if (g.rz and g.axis_correction) else 4.0
            self.sources = [WaveSource(s, g, self.yee, ev) for s in m["sources"]]
            self.static_E = None
            self._static_nodal = None
            self._j_dirty = True
            self._deposited = False
            self._smooth_mask = (self.mats.node_cond < 0).astype(float)
            self._smooth_den = None
            self._smooth_work = np.empty((2,) + g.shape) if self.smooth and g.dim == 2 else None
            self._per_axes = tuple(a for a, p in ((0, self.pz), (1, self.py)) if p)
            # electrode + applied fields of the last step (see _add_prescribed)
            self._prescribed = self._prescribed_electrodes = self._static_V = self._unit_field = None
            self._has_prescribed = False
            self.circuit = None
            if self.open_cut is not None:
                self.circuit = getattr(self, "conformal_circuit", None)
            elif self.em_conductors == "held at their potentials" and self.mats.conductors:
                from ..fields.circuit import ConductorCircuit
                self.circuit = ConductorCircuit(self.yee, g, self.mats, self.pz, self.py)
                if not self.circuit.active:
                    self.circuit = None
        else:
            self.circuit = None
        # diagnostics config -----------------------------------------------------------
        d = m["diagnostics"]
        self.h_every = max(1, int(ev.num(d["history_every"])))
        self.f_every = max(1, int(ev.num(d["field_every"])))
        self.p_every = max(1, int(ev.num(d["particle_every"])))
        self.live_every = max(1, int(ev.num(d["live_every"])))
        self.max_dump = int(ev.num(d["max_dump_particles"]))
        try:
            self.max_particles = float(ev.num(sim.get("max_particles", "2e7") or 0))
        except Exception:  # noqa: BLE001
            self.max_particles = 0.0
        self.probes = [(p["name"], p["quantity"], ev.num(p["z"]), ev.num(p["y"])) for p in m["probes"]]
        # line probes: (name, qty, along, z0, y0, z1, y1, record_min, record_max)
        self.line_probes = []
        for p in m.get("line_probes", []):
            along = p.get("along", "z")
            a, b = ev.num(p.get("start", "0")), ev.num(p.get("end", "0"))
            if along == "y" and g.dim == 2:
                zc = ev.num(p.get("z", "0"))
                z0, y0, z1, y1 = zc, a, zc, b
            else:
                along = "z"
                yc = ev.num(p.get("y", "0")) if g.dim == 2 else 0.0
                z0, y0, z1, y1 = a, yc, b, yc
            ext = p.get("extremum", "min")
            self.line_probes.append((p["name"], p["quantity"], along, z0, y0, z1, y1,
                                     ext in ("min", "min and max"), ext in ("max", "min and max")))
        from ..diagnostics.spectral_power import SpectralPower, settings as spectral_settings
        spectral_config = spectral_settings(m, ev)
        # Validate line geometry on every rank, but only rank 0 records data.
        spectral = SpectralPower(self, spectral_config) if spectral_config else None
        self.spectral_power = spectral if self.rank == 0 and write_output else None
        self.plines = [p for p in m["power_lines"] if p.get("mode") != "spectral"]
        if out_dir is None:
            base = base_dir or (os.path.dirname(m["_path"]) if m.get("_path") else os.getcwd())
            out_dir = os.path.join(base, d["output_dir"] or "output")
        self.out_dir = out_dir
        self.out = Output(out_dir, enabled=write_output and self.rank == 0)
        self.coll_side = np.zeros(5)
        self.coll_obj = np.zeros(len(self.obj_cur))
        self.emit_acc = np.zeros(max(1, len(self.emitters)))
        self.hist_t0 = 0.0
        self.history_rows = []
        self._flux = self._flux_work = self._unused_flux = None
        self.timers = {"push": 0.0, "deposit": 0.0, "field": 0.0, "emit": 0.0, "diag": 0.0}
        self._initial_fields()
        self.energy_diag = None
        if d.get('energy_enabled', False):
            from ..diagnostics.energy import EnergyDiagnostics
            self.energy_diag = EnergyDiagnostics(self, write_output=write_output)
        # Monte Carlo collisions with a neutral gas (electrostatic_mcc solver only)
        self.mcc = None
        if sim["solver"] == "electrostatic_mcc":
            from ..mcc import MonteCarloCollisions
            self.mcc = MonteCarloCollisions(self)
            self.timers["mcc"] = 0.0
        # secondary electron emission from walls and objects (opt-in per surface)
        from ..particles.see import SecondaryEmission
        see = SecondaryEmission(self)
        self.see = see if see.active else None
        self._see_stick = []
        if self.see is not None:
            self.log("Secondary electron emission on: " + ", ".join(self.see.names))

    def _conformal_statics(self, m):
        """Potential solver and surface field on the cut cells, only where a run needs them."""
        bias = self.em_conductors != "pec only"
        held = self.em_conductors == "held at their potentials"
        initial = m["simulation"].get("initial_field", "poisson") == "poisson" and bool(m["loaders"])
        surfaces = bool(m["emitters"])
        self.conformal_circuit = None
        if not (bias or initial or surfaces):
            return
        from ..fields.conformal_static import ConformalCircuit, ConformalStatics, SurfaceField
        yee = self.open_cut
        self.statics = ConformalStatics(yee, self.mats)
        self.wall_charge = SurfaceField(yee, self.statics)
        if bias:
            V = self.voltages(0.0)
            if any(v != 0 for v in V):
                self._set_electrodes(V)
            if held:
                circuit = ConformalCircuit(yee, self.mats)
                self.conformal_circuit = circuit if circuit.active else None

    def _set_electrodes(self, V):
        """Static field of the electrode voltages on the open edges, for the particles and emitters."""
        yee = self.open_cut
        yee.static0, yee.static1, self.bias_phi = self.statics.solve(V)
        self._static_nodal = None

    # ==========================================================================
    def log(self, msg):
        if self.rank != 0:
            return
        if self.log_fn:
            self.log_fn(msg)
        else:
            print(msg, flush=True)

    def _kern(self, kernel, n):
        if self.nchunk == 1 or n < K.SERIAL_THRESHOLD:
            return kernel.serial, 1
        return kernel, self.nchunk

    def voltages(self, t):
        return [f(t) for f in self.vfuncs]

    def _choose_dt(self):
        m, ev, g = self.model, self.ev, self.grid
        sim = m["simulation"]
        cfl = ev.num(sim.get("cfl", 0.95))
        if self.conformal_cavity is not None:
            if not 0<cfl<=1:
                raise ValueError("Conformal cut-cell CFL fraction must lie in (0, 1].")
            limit = cfl*self.conformal_cavity.dt_limit
            if str(sim.get("dt","auto")).strip().lower() in ("auto",""):
                return limit
            dt = ev.num(sim["dt"])
            if not 0<dt<=limit*(1+1e-12):
                raise ValueError(f"Time step {dt:.4g} s exceeds the conformal cut-cell limit {limit:.4g} s "
                                 "(use dt = auto or a smaller step).")
            return dt
        if self.mats.macro_cell.any():
            # Bound the staggered update using the maximum neighboring B permeability
            # and the averaged E permittivity, including mixed-material interfaces.
            ep = np.pad(self.mats.eps_cell,1,mode="edge")
            mu = np.pad(1/self.mats.mu_cell,1,mode="edge")
            ratio = 1.0
            for axis in (0,1):
                if axis == 0:
                    ea,eb = ep[:-1,1:-1],ep[1:,1:-1]
                    ma,mb = mu[:-1,1:-1],mu[1:,1:-1]
                else:
                    ea,eb = ep[1:-1,:-1],ep[1:-1,1:]
                    ma,mb = mu[1:-1,:-1],mu[1:-1,1:]
                ratio = max(ratio,float(np.max(2*np.maximum(ma,mb)/(ea+eb))))
            limit = cfl/(C.c*math.sqrt(ratio*(1/g.dz**2+1/g.dy**2)))
            if str(sim.get("dt","auto")).strip().lower() in ("auto",""):
                return limit
            dt = ev.num(sim["dt"])
            if dt > limit*(1+1e-12):
                raise ValueError(f"Time step exceeds macroscopic Yee CFL limit ({limit:g} s).")
            return dt
        if str(sim.get("dt", "auto")).strip().lower() not in ("auto", ""):
            return ev.num(sim["dt"])
        h = g.hmin
        if self.em:
            if g.dim == 1:
                return cfl * g.dz / C.c
            if g.rz:
                # stability limit of the cylindrical Yee grid (m = 0): the on-axis update tightens the
                # radial term by the factor 1.2105 (a numerical value found by R. Lehe)
                return cfl / (C.c * math.sqrt(1.2105 / g.dy ** 2 + 1 / g.dz ** 2))
            return cfl / (C.c * math.sqrt(1 / g.dz ** 2 + 1 / g.dy ** 2))
        vmax = 0.0
        ts = np.linspace(0, self.t_end, 7)
        Vmax = max([0.0] + [abs(f(t)) for f in self.vfuncs for t in ts])
        for sp in self.species:
            gam = 1 + abs(sp.q) * Vmax / (sp.m * C.c ** 2)
            vmax = max(vmax, C.c * math.sqrt(1 - 1 / gam ** 2))
        wp2 = 0.0
        for ld in m["loaders"]:
            sp = self.sp_by_name.get(ld["species"])
            if sp is None:
                continue
            zz = np.linspace(ev.num(ld["z0"]), ev.num(ld["z1"]), 11)
            yy = np.linspace(ev.num(ld["y0"]), ev.num(ld["y1"]), 11) if g.dim == 2 else np.zeros(1)
            Z, Y = np.meshgrid(zz, yy)
            n = np.max(np.abs(np.broadcast_to(ev.value(ld["density"], z=Z, y=Y, r=Y, t=0.0), Z.shape)))
            wp2 += n * sp.q ** 2 / (C.eps0 * sp.m)
            T = ev.num(ld.get("temperature", 0))
            dr = np.abs([ev.num(v) for v in ld.get("drift", [0, 0, 0])]).max()
            vmax = max(vmax, dr + 4 * math.sqrt(max(T, 0) * C.e / sp.m))
        for em in m["emitters"]:
            sp = self.sp_by_name.get(em["species"])
            if sp is None:
                continue
            E = ev.num(str(em.get("energy", "")).strip() or "0") + 4 * ev.num(str(em.get("temperature", "")).strip() or "0")
            gam = 1 + E * C.e / (sp.m * C.c ** 2)
            vmax = max(vmax, C.c * math.sqrt(1 - 1 / gam ** 2))
        cands = []
        if vmax > 0:
            cands.append(0.5 * cfl * h / vmax)
        if wp2 > 0:
            cands.append(0.2 / math.sqrt(wp2))
        Bm = self.ext.max_B()
        gyro = [sp for sp in self.species if not (sp.z_only or sp.y_only)]   # infinite B: no gyration
        if Bm > 0 and gyro:
            wc = max(abs(sp.q) * Bm / sp.m for sp in gyro)
            cands.append(0.25 / wc)                 # Boris push resolves the cyclotron motion (w_c dt <= 0.25)
        if not cands:
            return self.t_end / 1000
        return min(cands)

    # ==========================================================================
    def _deposit_charge(self):
        g = self.grid
        Q = np.zeros(g.shape)
        per = {}
        for sp in self.species:
            if sp.n == 0:
                q = np.zeros(g.shape)
            elif not g.uniform:            # refined mesh: bilinear weights in logical coordinates
                zl, yl = self._logical(sp._z[:sp.n], sp._y[:sp.n])
                if g.dim == 1:
                    kd, nc = self._kern(self.K.deposit_1d, sp.n)
                    q = kd(zl, sp._w, sp.n, sp.q, 0.0, 1.0, g.nz, nc)
                else:
                    kd, nc = self._kern(self.K.deposit_2d, sp.n)
                    q = kd(zl, yl, sp._w, sp.n, sp.q, 0.0, 0.0, 1.0, 1.0, g.nz, g.ny, nc)
            elif g.dim == 1:
                kd, nc = self._kern(self.K.deposit_1d, sp.n)
                q = kd(sp._z, sp._w, sp.n, sp.q, g.z_min, g.dz, g.nz, nc)
            else:
                kd, nc = self._kern(self.K.deposit_2d, sp.n)
                q = kd(sp._z, sp._y, sp._w, sp.n, sp.q, g.z_min, g.y_min, g.dz, g.dy,
                       g.nz, g.ny, nc)
            per[sp.name] = q
            Q += q
        if self.size > 1:
            Q = self.comm.allreduce(Q)
        return Q, per

    def _logical(self, z, y=None):
        g = self.grid
        zl = np.ascontiguousarray(g.lz(z))
        yl = np.ascontiguousarray(g.ly(y)) if (g.dim == 2 and y is not None) else zl
        return zl, yl

    def density(self, Q):
        """Charge density from raw node charges (periodic duplicates folded)."""
        Qf = self._fold_periodic(Q.copy())
        return Qf / self.vol_density

    def _fold_periodic(self, Q):
        if self.pz:
            if Q.ndim == 1:
                Q[0] += Q[-1]
                Q[-1] = Q[0]
            else:
                Q[0, :] += Q[-1, :]
                Q[-1, :] = Q[0, :]
        if self.py:
            Q[:, 0] += Q[:, -1]
            Q[:, -1] = Q[:, 0]
        return Q

    def _es_solve(self, t):
        if self.local_es is not None:
            self.local_es.update(self, t)
            return
        g = self.grid
        Q, per = self._deposit_charge()
        Q = Q + self.static_rhs
        if self.smooth:
            Q = binomial_filter(Q, self.smooth)
        self.rho = self.density(Q)
        rhs = Q / (2 * np.pi) if g.rz else Q
        self.rhs_fem = rhs
        self.phi = self.poisson.solve(rhs, self.voltages(t))
        E = gradient_field(self.phi, g, self.pz, self.py)
        self.F[:] = 0.0
        for c_, Ec in enumerate(E):
            self.F[c_] = Ec
        # relativistic beam self magnetic field
        for sp in self.species:
            if not sp.beam_self_B or g.dim == 1:
                continue
            qs = per[sp.name]
            if self.size > 1:
                qs = self.comm.allreduce(qs)
            ws = self.comm.allsum(float(sp.w.sum())) if sp.n or self.size > 1 else 0.0
            if ws == 0:
                continue
            gam = sp.gamma(self.rel)
            beta = self.comm.allsum(float((sp.w * sp.u0 / gam).sum())) / ws / C.c
            rhs_s = qs / (2 * np.pi) if g.rz else qs
            phis = self.poisson.solve(rhs_s, None)
            Es = gradient_field(phis, g, self.pz, self.py)
            if g.rz:
                self.F[5] += beta * Es[1] / C.c        # B_theta = beta E_r / c
            else:
                self.F[5] += -beta * Es[1] / C.c       # B_x = -beta E_y / c
        ext = self.ext.nodal(t)
        if ext is not None:
            self.F += ext
        if self.gather_ec:
            self.F_gather[:] = self.F
            for c_, Ec in enumerate(E):
                self.F_gather[c_] -= Ec

    def _em_fields(self, t):
        g = self.grid
        self.yee.nodal(self.F)
        if self.smooth:
            self._smooth_fields()
        # PEC-only keeps the Maxwell field and its PEC masks, but deliberately
        # ignores electrode voltage expressions. All other modes preserve the
        # prescribed Laplace field seen by particles; only the legacy "held"
        # mode additionally clamps the evolving Yee field after each step.
        if self.open_cut is not None and self.v_td and self.em_conductors != "pec only":
            self._set_electrodes(self.voltages(t))
        if self.open_cut is not None and self.open_cut.static0 is not None:
            # already in the edge fields that the particles and emitters use: for the output only
            self.phi = self.bias_phi
            if self._static_nodal is None:
                yee, E = self.yee, (self.yee.E0, self.yee.E1)
                part = np.zeros_like(self.F)
                yee.E0, yee.E1 = yee.static0, yee.static1
                yee.nodal(part)
                yee.E0, yee.E1 = E
                self._static_nodal = part[:2]
            self.F[:2] += self._static_nodal
        electrodes = None
        if self.open_cut is None and self.vfuncs and self.em_conductors != "pec only":
            V = self.voltages(t)
            if any(v != 0 for v in V):
                if self.static_E is None or (self.v_td and V != self._static_V):
                    phiL = self.poisson.laplace_field(V)
                    self.phi = phiL
                    self.bias_phi = phiL.copy()
                    self.static_E = self._electrode_field(V, phiL)
                    self._static_V = V
                electrodes = self.static_E
        self._add_prescribed(electrodes, t)

    def _electrode_field(self, V, phi):
        """``electrode_field`` of the voltages V.  While all of them keep their ratios (one supply
        that ramps, for instance) the field only scales with them."""
        if self._unit_field is not None:
            V0, E0 = self._unit_field
            k = int(np.argmax(np.abs(V0)))
            scale = V[k] / V0[k]
            if np.allclose(V, scale * V0, rtol=0.0, atol=1e-15 * np.abs(V).max()):
                return [scale * E for E in E0]
        E = electrode_field(phi, self.grid, self.mats.node_cond >= 0, self.pz, self.py)
        self._unit_field = np.array(V, dtype=float), E
        return E

    def _smooth_fields(self):
        """Smooth the fields seen by the particles (not J, which keeps the current deposition
        exactly charge conserving).  Conductor nodes are excluded."""
        m = self._smooth_mask
        if self._smooth_den is None:
            den = binomial_filter(m, self.smooth, periodic=self._per_axes)
            self._smooth_den = np.where(den > 0, den, 1.0)
        for A in self.F:
            if A.ndim == 1:
                A[:] = binomial_filter(A * m, self.smooth, periodic=self._per_axes) / self._smooth_den * m + A * (1 - m)
                continue
            a, b = self._smooth_work
            FK.masked(A, m, a)
            for _ in range(self.smooth):
                FK.smooth_2d(a, b, True, True, int(self.pz), int(self.py))
                a, b = b, a
            FK.replace_masked(A, m, a, self._smooth_den)

    def _add_prescribed(self, electrodes, t):
        """Add the electrode and applied fields to F.  They are also kept separately, for the
        emitters (F_static) and for the energy-conserving gather (F_gather), and are rebuilt only
        when they change."""
        moving = self.ext.any and self.ext.time_dependent
        if moving or self._prescribed is None or self._prescribed_electrodes is not electrodes:
            ext = self.ext.nodal(t)
            S, changed = self._prescribed, slice(0, len(electrodes or ()))
            if S is None or electrodes is None or moving:
                S, changed = np.zeros_like(self.F), slice(None)
                if ext is not None:
                    S += ext
            for c_, Ec in enumerate(electrodes or ()):
                S[c_] = Ec if ext is None else Ec + ext[c_]
            self._prescribed, self._prescribed_electrodes = S, electrodes
            self._has_prescribed = electrodes is not None or bool(S.any())
            if self.gather_ec:
                self.F_gather[changed] = S[changed]
        S = self._prescribed
        if self._has_prescribed:
            if S.ndim == 3:
                FK.add_fields(self.F, S)
            else:
                self.F += S
        self.F_static = S[:2] if self.emitters else None

    def _initial_fields(self):
        g = self.grid
        if not self.em:
            self._es_solve(0.0)
        else:
            Q, _ = self._deposit_charge()
            if np.abs(Q).max() > 0 and self.model["simulation"].get("initial_field", "poisson") == "poisson":
                if self.statics is not None:
                    q = self.wall_charge.charge(self.species)[:g.nnodes].reshape(g.shape)
                    E0, E1, phi0 = self.statics.solve(None, q)
                    self.yee.E0[self.yee.edge0] = E0[self.yee.edge0]
                    self.yee.E1[self.yee.edge1] = E1[self.yee.edge1]
                elif self.circuit is not None and self.circuit.active:
                    phi0 = self.circuit.grounded_potential(Q)     # exact discrete Gauss law on the Yee grid
                else:
                    rhs = Q / (2 * np.pi) if g.rz else Q
                    phi0 = self.poisson.solve(rhs, None)
                if self.statics is None:
                    self.yee.set_from_potential(phi0)
            self.rho = self.density(Q)
            self._em_fields(0.0)
        if self.work_centered:
            return  # work-centered momenta/positions are synchronized, not leapfrogged
        # leapfrog: push the momenta back by half a step with the full Lorentz force
        for sp in self.species:
            if sp.n == 0:
                continue
            P = self._gather(sp)
            z, y, u0, u1, u2, w = sp.arrays()
            if g.dim == 1:
                self.K.push_fields_1d(z, u0, u1, u2, sp.n, P, sp.qm, -0.5 * self.dt, self.hand, self.ic2,
                                 self.pusher, False)
            else:
                self.K.push_fields_2d(z, y, u0, u1, u2, sp.n, P, sp.qm, -0.5 * self.dt, self.hand, g.rz,
                                 self.ic2, self.pusher, False)
            if sp.z_only:
                u1[:] = 0.0
                u2[:] = 0.0
            elif sp.y_only:
                u0[:] = 0.0
                u2[:] = 0.0

    def _gpu_gather_inputs(self):
        """(gathered nodal grid, energy-conserving part) for the GPU gather kernels."""
        g = self.grid
        Fg = self.F_gather if self.gather_ec else self.F
        ec = None
        if self.gather_ec:
            if not self.em:
                ec = ("es", self.phi, g.hz) if g.dim == 1 else ("es", self.phi, g.hz, g.hy)
            else:
                y_ = self.yee
                fields = y_.device_fields() if hasattr(y_, "device_fields") else (
                    (y_.E0, y_.E1, y_.E2, y_.E0, y_.B1, y_.B2) if g.dim == 1 else
                    (y_.E0, y_.E1, y_.E2, y_.B0, y_.B1, y_.B2))
                ec = ("yee",) + tuple(fields)
        return Fg, ec

    def _gather(self, sp):
        """Fields at the particles (6, n): nodal part + (energy-conserving) self field."""
        g = self.grid
        n = sp.n
        if self.local_es is not None:
            return self.local_es.gather(self, sp)
        zl = np.ascontiguousarray(g.lz(sp._z[:n]))
        yl = np.ascontiguousarray(g.ly(sp._y[:n])) if g.dim == 2 else zl
        Fg = self.F_gather if self.gather_ec else self.F
        if self.gpu is not None:
            Fg, ec = self._gpu_gather_inputs()
            return self.gpu.gather(g.dim, Fg, zl, yl, n, g.nz, g.ny if g.dim == 2 else 0, ec)
        P = np.empty((6, n))
        if g.dim == 1:
            K.gather_nodal_1d(Fg, zl, n, g.nz, P)
        else:
            K.gather_nodal_2d(Fg, zl, yl, n, g.nz, g.ny, P)
        if self.gather_ec:
            if not self.em:
                if g.dim == 1:
                    K.gather_ec_es_1d(self.phi, zl, g.hz, n, g.nz, P)
                else:
                    K.gather_ec_es_2d(self.phi, zl, yl, g.hz, g.hy, n, g.nz, g.ny, P)
            else:
                y_ = self.yee
                if g.dim == 1:
                    K.gather_ec_yee_1d(y_.E0, y_.E1, y_.E2, y_.B1, y_.B2, zl, n, g.nz, P)
                else:
                    E0, E1 = y_.fields_on_edges() if self.open_cut is not None else (y_.E0, y_.E1)
                    K.gather_ec_yee_2d(E0, E1, y_.E2, y_.B0, y_.B1, y_.B2, zl, yl, n, g.nz, g.ny, P)
        if self.open_cut is not None:
            y_ = self.yee
            near = np.flatnonzero(~y_.interior(sp.z, sp.y))
            if len(near):
                self_field = np.zeros((6, len(near)))
                E0, E1 = y_.fields_on_edges()
                K.gather_ec_yee_2d(E0, E1, y_.E2, y_.B0, y_.B1, y_.B2, zl[near], yl[near], len(near),
                                   g.nz, g.ny, self_field)
                P[:2, near] += y_.gather_near(sp.z[near], sp.y[near]) - self_field[:2]
        elif self.conformal_cavity is not None:
            y_ = self.yee
            near = np.flatnonzero(~y_.interior(sp.z,sp.y))
            if len(near):
                self_field = np.zeros((6,len(near)))
                K.gather_ec_yee_2d(y_.E0,y_.E1,y_.E2,y_.B0,y_.B1,y_.B2,
                                   zl[near],yl[near],len(near),g.nz,g.ny,self_field)
                for k,i in enumerate(near):
                    field = y_.wall_trajectory.gather(np.array([sp.z[i],sp.y[i]]),y_.edge_voltage)
                    if field is not None:
                        P[:2,i] += field-self_field[:2,k]
        return P

    def _interp(self, A, z, y):
        if self.local_es is not None:
            return self.local_es.interp(self, A, z, y)
        g = self.grid
        if not g.uniform:
            return g.interp(A, z, y)
        if g.dim == 1:
            return K.interp_1d(A, np.ascontiguousarray(z), g.z_min, g.dz, g.nz)
        return K.interp_2d(A, np.ascontiguousarray(z), np.ascontiguousarray(y), g.z_min, g.y_min,
                           g.dz, g.dy, g.nz, g.ny)

    # ==========================================================================
    def _push(self, sp):
        g = self.grid
        z, y, u0, u1, u2, w = sp.arrays()
        if sp.z_only:                 # infinite axial B: no transverse motion
            u1[:] = 0.0
            u2[:] = 0.0
            y_old = y.copy() if g.dim == 2 else None
        elif sp.y_only:               # infinite B along y: motion along y only
            u0[:] = 0.0
            u2[:] = 0.0
            z_old = z.copy()
        diag = self.energy_diag
        if self.gpu is not None and diag is None and self.local_es is None and g.uniform:
            # Same gather and push, with the particles sent to the GPU once per step.
            Fg, ec = self._gpu_gather_inputs()
            self.gpu.gather_push(g.dim, z, y, u0, u1, u2, sp.n, g.z_min, g.y_min, g.dz, g.dy,
                                 g.nz, g.ny if g.dim == 2 else 0, Fg, ec, sp.qm, self.dt, self.hand,
                                 g.rz, self.ic2, self.pusher)
            pushed = None
        elif (diag is None and g.uniform and self.local_es is None and self.open_cut is None
              and self.conformal_cavity is None):
            self._gather_push(sp)
            pushed = None
        elif diag is None and g.uniform and self.open_cut is not None and self.gather_ec:
            self._push_conformal(sp)
            pushed = None
        else:
            pushed = self._push_host_P(sp, g, z, y, u0, u1, u2, diag)
        if sp.z_only:
            u1[:] = 0.0
            u2[:] = 0.0
            if y_old is not None:
                y[:] = y_old
        elif sp.y_only:
            u0[:] = 0.0
            u2[:] = 0.0
            z[:] = z_old
        if pushed is not None:
            diag.pushed(sp, *pushed)

    def _gather_push(self, sp):
        """``_gather`` and push in one pass over the particles (uniform grid, regular cells)."""
        g = self.grid
        z, y, u0, u1, u2, w = sp.arrays()
        F, nodal, source = self.F, True, 0
        none = np.zeros((1,) * g.dim)
        phi, Yee = none, (none,) * 6
        if self.gather_ec:
            F = self.F_gather
            if self.em:
                source, nodal, y_ = 2, self._has_prescribed, self.yee
                Yee = (y_.E0, y_.E1, y_.E2, y_.E0 if g.dim == 1 else y_.B0, y_.B1, y_.B2)
                if self.open_cut is not None:
                    Yee = (*y_.fields_on_edges(), *Yee[2:])
            else:
                source, phi = 1, self.phi
        if g.dim == 1:
            K.gather_push_1d(z, u0, u1, u2, sp.n, g.z_min, g.dz, g.nz, nodal, F, source, phi, g.hz,
                             *Yee[:3], *Yee[4:], sp.qm, self.dt, self.hand, self.ic2, self.pusher)
        else:
            K.gather_push_2d(z, y, u0, u1, u2, sp.n, g.z_min, g.y_min, g.dz, g.dy, g.nz, g.ny, nodal, F,
                             source, phi, g.hz, g.hy, *Yee, sp.qm, self.dt, self.hand, g.rz, self.ic2,
                             self.pusher)

    def _push_conformal(self, sp):
        """``_gather_push`` for all particles, then again with the cut-cell field for those beside a wall."""
        g, yee = self.grid, self.open_cut
        near = np.flatnonzero(~yee.interior(sp.z, sp.y))
        state = [a[near] for a in sp.arrays()[:5]]
        self._gather_push(sp)
        n = len(near)
        if n == 0:
            return
        P = np.empty((6, n))
        zl, yl = np.ascontiguousarray(g.lz(state[0])), np.ascontiguousarray(g.ly(state[1]))
        K.gather_nodal_2d(self.F_gather, zl, yl, n, g.nz, g.ny, P)
        regular = np.zeros((6, n))
        K.gather_ec_yee_2d(*yee.fields_on_edges(), yee.E2, yee.B0, yee.B1, yee.B2, zl, yl, n, g.nz, g.ny, regular)
        P[2:] += regular[2:]
        P[:2] += yee.gather_near(state[0], state[1])
        self.K.push_fields_2d(*state, n, P, sp.qm, self.dt, self.hand, g.rz, self.ic2, self.pusher, True)
        for a, b in zip(sp.arrays(), state):
            a[near] = b

    def _push_host_P(self, sp, g, z, y, u0, u1, u2, diag):
        P = self._gather(sp)
        if diag is not None:
            old_u = np.array([sp.u0, sp.u1, sp.u2])
            old_z, old_y = sp.z.copy(), sp.y.copy()
            reference, applied = diag.gather_reference(sp), diag.applied_at(sp)
        if g.dim == 1:
            self.K.push_fields_1d(z, u0, u1, u2, sp.n, P, sp.qm, self.dt, self.hand, self.ic2, self.pusher, True)
        else:
            self.K.push_fields_2d(z, y, u0, u1, u2, sp.n, P, sp.qm, self.dt, self.hand, g.rz, self.ic2,
                             self.pusher, True)
        if diag is not None:
            return old_u, old_z, old_y, P, reference, applied
        return None

    def _boundaries(self, sp, wrap=True):
        g = self.grid
        z, y, u0, u1, u2, w = sp.arrays()
        flag = np.zeros(sp.n, dtype=np.int32)
        if self.local_es is not None:
            # Reuse the existing physical wall/periodic rules. Material hits
            # are looked up on the actual triangles, not the display grid.
            K.boundary_2d(z, y, u0, u1, sp.n, g.z_min, g.z_max, g.y_min, g.y_max,
                          self.pbc, wrap, self.mats.cell_obj, g.dz, g.dy, g.nz, g.ny, False, flag)
            return self.local_es.boundary_objects(z[:sp.n], y[:sp.n], flag)
        if not g.uniform:            # refined mesh: apply the walls in logical coordinates
            n = sp.n
            zl, yl = self._logical(z[:n], y[:n])
            zl, yl = zl.copy(), yl.copy()
            if g.dim == 1:
                K.boundary_1d(zl, u0, n, 0.0, float(g.nz), self.pbc[0], self.pbc[1], wrap, flag)
                if self.has_obj:
                    ic = np.floor(zl).astype(np.int64)
                    ok = (flag == 0) & (ic >= 0) & (ic < g.nz)
                    obj = np.full(n, -1)
                    obj[ok] = self.mats.cell_obj[ic[ok]]
                    hit = obj >= 0
                    flag[hit] = 10 + obj[hit]
            else:
                K.boundary_2d(zl, yl, u0, u1, n, 0.0, float(g.nz), 0.0, float(g.ny), self.pbc, wrap,
                              self.mats.cell_obj, 1.0, 1.0, g.nz, g.ny, self.has_obj, flag)
                y[:n] = g.py(yl)
            z[:n] = g.pz(zl)
            return flag
        if g.dim == 1:
            K.boundary_1d(z, u0, sp.n, g.z_min, g.z_max, self.pbc[0], self.pbc[1], wrap, flag)
            if self.has_obj:
                ic = ((sp.z - g.z_min) / g.dz).astype(np.int64)
                ok = (flag == 0) & (ic >= 0) & (ic < g.nz)
                obj = np.full(sp.n, -1)
                obj[ok] = self.mats.cell_obj[ic[ok]]
                hit = obj >= 0
                flag[hit] = 10 + obj[hit]
        else:
            K.boundary_2d(z, y, u0, u1, sp.n, g.z_min, g.z_max, g.y_min, g.y_max, self.pbc, wrap,
                          self.mats.cell_obj, g.dz, g.dy, g.nz, g.ny, self.has_obj, flag)
        return flag

    def _account(self, sp, flag):
        if self.energy_diag is not None:
            self.energy_diag.impact(sp, flag)
        lost = flag != 0
        if not lost.any():
            return
        f = flag[lost]
        qw = sp.q * sp.w[lost]
        side = f < 10
        if side.any():
            self.coll_side += np.bincount(f[side], weights=qw[side], minlength=5)[:5]
        obj = ~side
        if obj.any():
            k = f[obj] - 10
            slots = self.obj_cur_slot[k]
            enabled = slots >= 0
            if enabled.any():
                self.coll_obj += np.bincount(slots[enabled], weights=qw[obj][enabled],
                                             minlength=len(self.coll_obj))
            if not self.em:
                # charge stays on dielectric surfaces
                for oi in np.unique(k):
                    if self.obj_mat[oi] == "dielectric" and self.obj_collect[oi]:
                        sel = np.nonzero(lost)[0][obj][k == oi]
                        self._stick_charge(sp, sel)

    def _stick_charge(self, sp, idx):
        self._stick_at(sp.z[idx], sp.y[idx], sp.w[idx], sp.q)

    def _stick_at(self, z, y, w, charge):
        """Leave charge ``charge * w`` at (z, y) on a dielectric surface (electrostatic runs).
        Collective under MPI: every rank calls it (with empty arrays if it has nothing)."""
        if self.local_es is not None:
            if len(z):
                q = self.local_es.mesh.deposit(z, y, charge*w)
            else:
                q = np.zeros(len(self.local_es.mesh.points))
            if self.size > 1:
                q = self.comm.allreduce(q)
            self.local_es.stuck += q
            return
        g = self.grid
        z = np.ascontiguousarray(z)
        w = np.ascontiguousarray(w)
        if g.dim == 1:
            if not g.uniform:
                q = K.deposit_1d.serial(np.ascontiguousarray(g.lz(z)), w, len(z), charge, 0.0, 1.0, g.nz, 1)
            else:
                q = K.deposit_1d.serial(z, w, len(z), charge, g.z_min, g.dz, g.nz, 1)
        else:
            y = np.ascontiguousarray(y)
            if not g.uniform:
                q = K.deposit_2d.serial(np.ascontiguousarray(g.lz(z)), np.ascontiguousarray(g.ly(y)), w,
                                        len(z), charge, 0.0, 0.0, 1.0, 1.0, g.nz, g.ny, 1)
            else:
                q = K.deposit_2d.serial(z, y, w, len(z), charge, g.z_min, g.y_min, g.dz, g.dy, g.nz, g.ny, 1)
        if self.size > 1:
            q = self.comm.allreduce(q)
        self.static_rhs += q

    def _see_births(self, sp, flag, zo, yo):
        """Secondaries of the particles of ``sp`` absorbed this step, with electrode accounting."""
        new = []
        for tgt, out, f in self.see.process(sp, flag, zo, yo):
            qw = tgt.q * out["w"]
            if f < 10:
                self.coll_side[f] -= qw.sum()
            else:
                k = f - 10
                slot = self.obj_cur_slot[k]
                if slot >= 0:
                    self.coll_obj[slot] -= qw.sum()
                if not self.em and self.obj_mat[k] == "dielectric" and self.obj_collect[k]:
                    self._see_stick.append((out["z_birth"], out["y_birth"], -tgt.q * out["w"]))
            if self.energy_diag is not None:
                self.energy_diag.inserted(tgt, out)
            new.append((tgt, out, f))
        return new

    def _emit(self, t_emit):
        new = []
        efield = None
        reaction = None
        yee = static = qn = None
        if self.em:
            efield = self.F[:2] if self.grid.dim == 2 else self.F[:1]
            yee = self.yee
            static = self.F_static
            if self.wall_charge is not None:
                if any(em.model not in ("beam", "photo") for em in self.emitters):
                    qn = self.wall_charge.charge(self.species)
            elif any(em.model == "scl" for em in self.emitters):
                # free charge on the nodes (folded across periodic seams) for the surface field
                qn, _ = self._deposit_charge()
                qn = qn.copy()
                if self.pz:
                    qn[0] += qn[-1]
                    qn[-1] = qn[0]
                if self.py and self.grid.dim == 2:
                    qn[:, 0] += qn[:, -1]
                    qn[:, -1] = qn[:, 0]
        elif self.emitters and self.local_es is None:
            reaction = self.poisson.reaction(self.phi, self.rhs_fem)
        for k, em in enumerate(self.emitters):
            out = em.emit(t_emit, self.dt, self.rng, self.step_count, self.rank, self.size,
                          phi=None if self.em else self.phi, efield=efield, reaction=reaction,
                          yee=yee, static_E=static, qnodes=qn, work_centered=self.work_centered)
            if out is None:
                continue
            self.emit_acc[k] += em.sp.q * out["w"].sum()
            if self.energy_diag is not None:
                self.energy_diag.inserted(em.sp, out)
            new.append((em.sp, out))
        return new

    # ==========================================================================
    def _add_local_emitted(self, sp, out):
        """Apply existing wall rules to births that leave the local mesh.

        Emission includes a fractional-step drift. A birth near a transverse
        wall can therefore cross it before the first Poisson deposit. Handle
        that crossing just as for pushed particles, including collected charge.
        Interior births and every other mesh/solver keep their existing path.
        """
        g = self.grid
        outside = ((out["z"] < g.z_min) | (out["z"] >= g.z_max) |
                   (out["y"] < g.y_min) | (out["y"] >= g.y_max))
        if outside.any():
            births = Species(sp.spec, self.ev, sp.index, capacity=len(out["z"]))
            births.add(*(out[key] for key in ("z", "y", "u0", "u1", "u2", "w")))
            flag = self._boundaries(births, wrap=True)
            self._account(births, flag)
            births.keep(flag == 0)
            sp.add(births.z, births.y, births.u0, births.u1, births.u2, births.w)
        else:
            sp.add(out["z"], out["y"], out["u0"], out["u1"], out["u2"], out["w"])

    def _add_births(self, sp, out):
        """Add secondaries (ES); those whose free-flight sub-step leaves the vacuum are absorbed."""
        births = Species(sp.spec, self.ev, sp.index, capacity=len(out["z"]))
        births.add(*(out[key] for key in ("z", "y", "u0", "u1", "u2", "w")))
        flag = self._boundaries(births, wrap=True)
        self._account(births, flag)
        births.keep(flag == 0)
        sp.add(births.z, births.y, births.u0, births.u1, births.u2, births.w)

    def step(self):
        g = self.grid
        dt = self.dt
        t = self.t
        tm = time.perf_counter()
        if self.energy_diag is not None:
            self.energy_diag.begin_step()
        if not self.em:
            old = {}
            for sp in self.species:
                if sp.n:
                    if self.see is not None:
                        old[sp.name] = (sp.z.copy(), sp.y.copy())
                    self._push(sp)
            self.timers["push"] += time.perf_counter() - tm
            births = []
            for sp in self.species:
                if sp.n:
                    flag = self._boundaries(sp, wrap=True)
                    self._account(sp, flag)
                    if self.see is not None:
                        births += self._see_births(sp, flag, *old[sp.name])
                    sp.keep(flag == 0)
            for tgt, out, _ in births:
                self._add_births(tgt, out)
            if self.see is not None and self.see.dielectric:
                # charge carried off charged dielectric surfaces by the secondaries (one collective call)
                st, self._see_stick = self._see_stick, []
                cat = lambda i: np.concatenate([a[i] for a in st]) if st else np.zeros(0)  # noqa: E731
                self._stick_at(cat(0), cat(1), cat(2), 1.0)
            if self.mcc is not None:
                tc = time.perf_counter()
                self.mcc.collide()
                self.timers["mcc"] += time.perf_counter() - tc
            te = time.perf_counter()
            for sp, out in self._emit(t):
                if self.local_es is not None:
                    self._add_local_emitted(sp, out)
                else:
                    sp.add(out["z"], out["y"], out["u0"], out["u1"], out["u2"], out["w"])
            self.timers["emit"] += time.perf_counter() - te
            tf = time.perf_counter()
            self._es_solve(t + dt)
            self.timers["field"] += time.perf_counter() - tf
        else:
            self._em_step(t, dt)
        self.t = t + dt
        self.step_count += 1
        if self.energy_diag is not None:
            self.energy_diag.finish_step()

    def _cut_tracks(self, zo, yo, z, y, charge, index, Fz, Fy):
        """Charge deposit of the tracks next to conformal walls, in pieces across periodic box sides.
        z[index], y[index] move to the end of each track.  Returns (flags, travelled fraction, normals)."""
        g, yee = self.grid, self.open_cut
        n = len(index)
        start = np.array([zo, yo], dtype=float)
        end = np.array([z[index], y[index]], dtype=float)
        flags, normals = np.zeros(n, dtype=np.int64), np.zeros((n, 2))
        travelled, left = np.zeros(n), np.ones(n)
        lo, hi = (g.z_min, g.y_min), (g.z_max, g.y_max)
        todo = np.arange(n)
        for _ in range(4):
            a, b = start[:, todo], end[:, todo].copy()
            t, axis, step = np.ones(len(todo)), np.full(len(todo), -1), np.zeros(len(todo))
            for k, periodic in enumerate((self.pz, self.py)):
                if not periodic:
                    continue
                for out, side, shift in ((b[k] < lo[k], lo[k], hi[k] - lo[k]), (b[k] >= hi[k], hi[k], lo[k] - hi[k])):
                    m = np.flatnonzero(out)
                    s = (side - a[k, m]) / np.where(b[k, m] == a[k, m], 1.0, b[k, m] - a[k, m])
                    first = s < t[m]
                    m, s = m[first], s[first]
                    t[m], axis[m], step[m] = np.maximum(s, 0.0), k, shift
            seam = axis >= 0
            stop = a + t * (b - a)
            for k in (0, 1):
                m = axis == k
                stop[k, m] = np.where(step[m] > 0, lo[k], hi[k])
            f, part, normal = yee.deposit_near(a[0], a[1], stop[0], stop[1], charge[todo], Fz, Fy, GUARD)
            travelled[todo] += left[todo] * t * part
            left[todo] *= 1 - t
            flags[todo], normals[todo] = f, normal
            done = (f != 0) | ~seam
            end[:, todo[done]] = np.where(f[done] != 0, stop[:, done], b[:, done])
            more = np.flatnonzero(~done)
            todo_next = todo[more]
            for k in (0, 1):
                m = axis[more] == k
                stop[k, more[m]] += step[more[m]]
                end[k, todo_next[m]] += step[more[m]]
            start[:, todo_next] = stop[:, more]
            todo = todo_next
            if not len(todo):
                break
        z[index], y[index] = end
        return flags, travelled, normals

    def _em_step(self, t, dt):
        if self.work_centered:
            from .work_centered import step
            step(self, t, dt)
            return
        g = self.grid
        yee = self.yee
        tm = time.perf_counter()
        old = {}
        for sp in self.species:
            if sp.n:
                old[sp.name] = (sp.z.copy(), sp.y.copy())
                if self.conformal_cavity is not None:
                    yee.check_particles(sp)
                self._push(sp)
                if self.conformal_cavity is not None:
                    yee.check_particles(sp, old[sp.name])
        self.timers["push"] += time.perf_counter() - tm
        td = time.perf_counter()
        if g.dim == 1:
            NZ = g.nz + 1 + 2 * GUARD
            Fz = np.zeros(NZ)
            Q1 = np.zeros(NZ)
            Q2 = np.zeros(NZ)
        else:
            NZ, NY = g.nz + 1 + 2 * GUARD, g.ny + 1 + 2 * GUARD
        # GPU: deposit straight into device buffers and form J there (no copies), whenever
        # the host-side folding/reduction is not needed (non-periodic, single process).
        jdev = None
        if (self.gpu is not None and g.dim == 2 and hasattr(yee, "set_J_device")
                and not (self.pz or self.py) and self.size == 1):
            jdev = self.gpu.current_buffers(NZ, NY)
        elif g.dim == 2:
            if self._flux is None:                    # charge fluxes of a step, reused
                self._flux = tuple(np.empty((NZ, NY)) for _ in range(3))
                self._flux_work = [np.empty((k, 3, NZ, NY)) for k in sorted({1, self.nchunk})]
            Fz, Fy, Q2 = self._flux
            for A in self._flux:
                FK.clear(A)
        flags = {}
        self._deposited = False

        def dep(zo, yo, zn, yn, u0, u1, u2, w, n, q):
            if n == 0:
                return
            self._deposited = True
            if jdev is not None:
                self.gpu.esirkepov_2d_into(jdev, zo, yo, zn, yn, u0, u1, u2, w, n, q, g.z_min,
                                           g.y_min, g.dz, g.dy, NZ, NY, GUARD, self.rel)
                return
            if g.dim == 1:
                ke, nc = self._kern(self.K.esirkepov_1d, n)
                a, b, c_ = ke(zo, zn, u0, u1, u2, w, n, q, g.z_min, g.dz, NZ, GUARD, nc, self.rel)
                Fz[:] += a
                Q1[:] += b
                Q2[:] += c_
            elif self.gpu is None:
                ke, nc = self._kern(K.esirkepov_2d_add, n)
                ke(*(np.ascontiguousarray(a) for a in (zo, yo, zn, yn, u0, u1, u2, w)), n, q,
                   g.z_min, g.y_min, g.dz, g.dy, GUARD, self.rel, Fz, Fy, Q2, self._flux_work[nc > 1])
            else:
                ke, nc = self._kern(self.K.esirkepov_2d, n)
                a, b, c_ = ke(zo, yo, zn, yn, u0, u1, u2, w, n, q, g.z_min, g.y_min, g.dz,
                              g.dy, NZ, NY, GUARD, nc, self.rel)
                Fz[:] += a
                Fy[:] += b
                Q2[:] += c_

        open_cut = self.open_cut is not None
        reference = "deposit_cut" in vars(yee)      # a benchmark that records every wall trajectory
        self.wall_impact = {} if open_cut else None

        def open_deposit(zo,yo,z,y,u0,u1,u2,w,q):
            if 1 in self.pbc:           # reflecting box sides mirror the end of the track
                K.boundary_2d(z,y,u0,u1,len(z),g.z_min,g.z_max,g.y_min,g.y_max,self.pbc,False,
                              self.mats.cell_obj,g.dz,g.dy,g.nz,g.ny,False,np.zeros(len(z),dtype=np.int32))
            interior = yee.regular_tracks(zo,yo,z,y)
            flag = np.zeros(len(z),dtype=np.int32)
            dep(zo[interior],yo[interior],z[interior],y[interior],
                u0[interior],u1[interior],u2[interior],w[interior],int(interior.sum()),q)
            cut = np.flatnonzero(~interior)
            normals = np.zeros((len(z),2))
            outside = np.zeros(0,dtype=int)
            if len(cut):
                outside = cut[~yee.wall_trajectory.contains(zo[cut],yo[cut])]
            if len(outside):
                # Round-off can leave a grazing particle on the wall itself: the wall collects it.
                start = np.c_[zo[outside],yo[outside]]
                depth,obj,normal = yee.wall_trajectory.nearest_surface(start)
                if depth.max() > 1e-6*min(g.dz,g.dy):
                    raise ValueError("Open conformal trajectory starts outside the vacuum.")
                z[outside],y[outside] = start.T
                flag[outside],normals[outside] = 10+obj,normal
                cut = np.setdiff1d(cut,outside)
            residence = np.ones(len(cut))
            target = (z[cut].copy(),y[cut].copy())
            if len(cut) and not reference:
                flag[cut],residence,normals[cut] = self._cut_tracks(zo[cut],yo[cut],z,y,q*w[cut],cut,Fz,Fy)
                self._deposited = True
            for j,i in enumerate(cut if reference else ()):
                start = np.array([zo[i],yo[i]])
                end = np.array([z[i],y[i]])
                result = yee.deposit_cut(start,end,q*w[i],Fz,Fy,GUARD)
                self._deposited = True
                if result["collected"]:
                    z[i],y[i] = result["end"]
                    residence[j] = np.linalg.norm(result["end"]-start)/np.linalg.norm(end-start)
                    flag[i] = yee.wall_trajectory.collection_flag(result["end"],start,end)
            if len(cut) and np.any(u2[cut]):
                # The TE channel uses the native Yee moment on the clipped path.
                last = [a+residence*(b-a) for a,b in ((zo[cut],target[0]),(yo[cut],target[1]))]
                if self._unused_flux is None:       # the in-plane fluxes of these tracks are in Fz, Fy already
                    self._unused_flux = np.zeros((NZ,NY)),np.zeros((NZ,NY)),np.empty((1,3,1,1))
                spare_z,spare_y,work = self._unused_flux
                K.esirkepov_2d_add.serial(zo[cut],yo[cut],*last,u0[cut],u1[cut],u2[cut],w[cut]*residence,len(cut),
                                          q,g.z_min,g.y_min,g.dz,g.dy,GUARD,self.rel,spare_z,spare_y,Q2,work)
            side = np.flatnonzero((flag>0)&(flag<5))
            normals[side] = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]],dtype=float)[flag[side]]
            for periodic,v,lo,hi in ((self.pz,z,g.z_min,g.z_max),(self.py,y,g.y_min,g.y_max)):
                if periodic:
                    self._kern(K.wrap_periodic,len(v))[0](v,len(v),lo,hi)
            return flag,normals

        for sp in self.species:
            if not sp.n:
                continue
            zo, yo = old[sp.name]
            if open_cut:
                flags[sp.name],self.wall_impact[sp.name] = open_deposit(
                    zo,yo,*(a[:sp.n] for a in sp.arrays()),sp.q)
                continue
            if self.conformal_cavity is not None:
                z,y,u0,u1,u2,w = (a[:sp.n] for a in sp.arrays())
                interior = yee.interior(zo,yo) & yee.interior(z,y)
                flag = np.zeros(sp.n,dtype=np.int64)
                dep(zo[interior],yo[interior],z[interior],y[interior],
                    u0[interior],u1[interior],u2[interior],w[interior],int(interior.sum()),sp.q)
                for i in np.flatnonzero(~interior):
                    result=yee.deposit_cut((zo[i],yo[i]),(z[i],y[i]),sp.q*w[i],Fz,Fy,GUARD)
                    self._deposited = True
                    if result["collected"]:
                        z[i],y[i] = result["end"]
                        flag[i] = 10
                flags[sp.name] = flag
                continue
            if self.aligned_wall is not None:
                flag = self.aligned_wall.clip(zo, yo, sp.z, sp.y)
            else:
                flag = self._boundaries(sp, wrap=False)
            flags[sp.name] = flag
            z, y, u0, u1, u2, w = sp.arrays()
            if self.aligned_wall is None and (flag != 0).any() and ((flag >= 1) & (flag <= 4)).any():
                if g.dim == 1:
                    K.clip_to_box_1d(zo, z, flag, sp.n, g.z_min, g.z_max)
                else:
                    K.clip_to_box_2d(zo, yo, z, y, flag, sp.n, g.z_min, g.z_max, g.y_min, g.y_max)
            dep(zo, yo, z, y, u0, u1, u2, w, sp.n, sp.q)
        self.timers["deposit"] += time.perf_counter() - td
        # bookkeeping: remove absorbed, wrap periodic
        see_births = []
        for sp in self.species:
            if sp.name in flags:
                flag = flags[sp.name]
                self._account(sp, flag)
                if self.see is not None:
                    see_births += self._see_births(sp, flag, *old[sp.name])
                sp.keep(flag == 0)
                if self.pz:
                    self._kern(K.wrap_periodic, sp.n)[0](sp._z, sp.n, g.z_min, g.z_max)
                if self.py:
                    self._kern(K.wrap_periodic, sp.n)[0](sp._y, sp.n, g.y_min, g.y_max)
        # emission (deposit their current from the birth point)
        te = time.perf_counter()
        for sp, out in self._emit(t):
            n = len(out["w"])
            yb = out["y_birth"] if g.dim == 2 else out["z_birth"] * 0
            yy = out["y"] if g.dim == 2 else out["z"] * 0
            flag = None
            if open_cut:
                flag,_ = open_deposit(out["z_birth"],yb,out["z"],yy,out["u0"],out["u1"],
                                      out["u2"],out["w"],sp.q)
            else:
                if self.aligned_wall is not None:
                    flag = self.aligned_wall.clip(out["z_birth"], yb, out["z"], yy)
                dep(out["z_birth"], yb, out["z"], yy, out["u0"], out["u1"], out["u2"], out["w"], n, sp.q)
            if flag is not None and flag.any():
                newborn = Species(sp.spec, self.ev, sp.index, capacity=n)
                newborn.add(out["z"], out["y"], out["u0"], out["u1"], out["u2"], out["w"])
                self._account(newborn, flag)
                keep = flag == 0
                sp.add(*(out[key][keep] for key in ("z", "y", "u0", "u1", "u2", "w")))
            else:
                sp.add(out["z"], out["y"], out["u0"], out["u1"], out["u2"], out["w"])
        for sp, out, _ in see_births if open_cut else ():
            flag,_ = open_deposit(out["z_birth"],out["y_birth"],out["z"],out["y"],out["u0"],out["u1"],
                                  out["u2"],out["w"],sp.q)
            newborn = Species(sp.spec, self.ev, sp.index, capacity=len(flag))
            newborn.add(*(out[key] for key in ("z", "y", "u0", "u1", "u2", "w")))
            self._account(newborn, flag)
            newborn.keep(flag == 0)
            sp.add(newborn.z, newborn.y, newborn.u0, newborn.u1, newborn.u2, newborn.w)
        for sp, out, _ in () if open_cut else see_births:
            # secondaries whose free-flight sub-step would leave the vacuum start at the surface
            tmp = Species(sp.spec, self.ev, sp.index, capacity=len(out["z"]))
            tmp.add(out["z"], out["y"], out["u0"], out["u1"], out["u2"], out["w"])
            bad = self._boundaries(tmp, wrap=False) != 0
            out["z"] = np.where(bad, out["z_start"], out["z"])
            out["y"] = np.where(bad, out["y_start"], out["y"])
            n = len(out["w"])
            yb = out["y_birth"] if g.dim == 2 else out["z_birth"] * 0
            yy = out["y"] if g.dim == 2 else out["z"] * 0
            dep(out["z_birth"], yb, out["z"], yy, out["u0"], out["u1"], out["u2"], out["w"], n, sp.q)
            sp.add(out["z"], out["y"], out["u0"], out["u1"], out["u2"], out["w"])
        self.timers["emit"] += time.perf_counter() - te
        if self.size > 1:
            Fz = self.comm.allreduce(Fz)
            Q2 = self.comm.allreduce(Q2)
            if g.dim == 1:
                Q1 = self.comm.allreduce(Q1)
            else:
                Fy = self.comm.allreduce(Fy)
            # Every replicated Yee grid must use the global current, including
            # ranks with no local particles/emission during this step.
            self._deposited = self.comm.allsum(int(self._deposited)) > 0
        tf = time.perf_counter()
        if self._j_dirty or self._deposited:
            yee.zero_J()
            self._j_dirty = False
        if self._deposited:
            if jdev is not None:
                yee.set_J_device(*jdev, GUARD, dt)
            elif g.dim == 1:
                yee.set_J(Fz, Q1, Q2, GUARD, dt)
            else:
                yee.set_J(Fz, Fy, Q2, GUARD, dt)
            self._j_dirty = True
        if self.energy_diag is not None:
            self.energy_diag.record_particle_current()
        if self.sources:
            self._j_dirty = True
        for s in self.sources:
            s.apply(yee, t + 0.5 * dt)
            if self.open_cut is not None:
                yee.particle_current = True         # the cut-cell update has a current to apply
        if self.j_filter and self._j_dirty:
            from ..fields.fdtd import filter_current
            filter_current(yee, self.j_filter, (g.nz,) if g.dim == 1 else (g.nz, g.ny),
                           (self.pbc[0] == 2,) if g.dim == 1 else (self.pbc[0] == 2, self.pbc[2] == 2))
        if self.energy_diag is not None:
            self.energy_diag.before_B()
        yee.half_B(dt)
        if self.energy_diag is not None:
            self.energy_diag.after_B()
            self.energy_diag.before_E()
        if g.dim == 1:
            yee.full_E(dt)
        else:
            yee.full_E(dt, self.axis_factor)
        if self.energy_diag is not None:
            self.energy_diag.after_E()
            self.energy_diag.before_B()
        yee.half_B(dt)
        if self.energy_diag is not None:
            self.energy_diag.after_B()
        if self.circuit is not None:
            before = sum(self.energy_diag.field_energy()) if self.energy_diag is not None else 0.
            correction = self.circuit.apply()          # legacy ideal zero-impedance voltage clamp
            if self.energy_diag is not None:
                self.energy_diag.control(before, correction)
        self._em_fields(t + dt)
        self.timers["field"] += time.perf_counter() - tf

    # ==========================================================================
    # diagnostics
    # ==========================================================================
    def history_columns(self):
        cols = ["step", "t"]
        for sp in self.species:
            cols += [f"N_{sp.name}", f"KE_{sp.name}"]
        cols += ["W_field"]
        cols += [f"I_{(self.bnd[s].get('name') or '').strip() or s}".replace(" ", "_")
                 for s in self._current_sides()]
        cols += [f"I_{self.obj_names[i]}".replace(" ", "_") for i in self.obj_cur]
        cols += [f"Iemit_{e.name}".replace(" ", "_") for e in self.emitters]
        if self.see is not None:
            cols += self.see.history_columns()
        cols += [f"V_{self.mats.conductors[i]['name']}".replace(" ", "_") for i in self.voltage_history]
        cols += [f"probe_{p[0]}" for p in self.probes]
        for p in self.line_probes:
            cols += self._line_cols(p)
        cols += [f"P_{pl['name']}" for pl in self.plines]
        if self.energy_diag is not None:
            cols += list(self.energy_diag.names_units())
        return cols

    def history_units(self):
        """SI unit of every history column (per unit depth in ZY, per unit area in 1D)."""
        g = self.grid
        per = "" if g.rz else ("/m" if g.dim == 2 else "/m²")
        qu = {"E": "V/m", "B": "T", "phi": "V", "rho": "C/m³"}
        lpos, lval = set(), {}
        for lp in self.line_probes:
            cs = self._line_cols(lp)
            lval[cs[0]] = lp[1]                       # line average
            for vk, pk in zip(cs[1::2], cs[2::2]):
                lval[vk] = lp[1]
                lpos.add(pk)
        units = []
        for c_ in self.history_columns():
            if self.energy_diag is not None and c_ in self.energy_diag.names_units():
                u = self.energy_diag.names_units()[c_]
            elif c_ == "t":
                u = "s"
            elif c_.startswith("KE_") or c_ == "W_field":
                u = "J" + per
            elif c_.startswith(("I_", "Iemit_", "Isee_")):
                u = "A" + per
            elif c_.startswith("V_"):
                u = "V"
            elif c_.startswith("P_"):
                u = "W" + per
            elif c_ in lpos:
                u = "m"
            elif c_.startswith("probe_"):
                q = [p[1] for p in self.probes if f"probe_{p[0]}" == c_] + [qv for k, qv in lval.items() if k == c_]
                q = q[0] if q else ""
                u = qu.get(q, qu.get(q[:1], ""))
            else:
                u = ""
            units.append(u)
        return units

    def _current_sides(self):
        """Domain sides that can collect particles (periodic sides and the RZ axis are skipped)."""
        sides = ("z_min", "z_max") if self.grid.dim == 1 else ("z_min", "z_max", "y_min", "y_max")
        return [sd for k, sd in enumerate(sides) if self.pbc[k] not in (2, 3)]

    def field_energy(self):
        if self.em:
            return self.yee.energy()
        return self.poisson.energy(self.phi)

    @staticmethod
    def _line_cols(lp):
        name, along, cols = lp[0], lp[2], [f"probe_{lp[0]}_avg"]
        if lp[7]:
            cols += [f"probe_{name}_min", f"probe_{name}_{along}min"]
        if lp[8]:
            cols += [f"probe_{name}_max", f"probe_{name}_{along}max"]
        return cols

    def _line_profile(self, qty, z0, y0, z1, y1):
        """Samples of a field along the segment (z0,y0)-(z1,y1): (s in [0,1], z, y, values)."""
        g = self.grid
        names = {"Ez": 0, "Ey": 1, "Ex": 2, "Bz": 3, "By": 4, "Bx": 5}
        A = self.F[names[qty]] if qty in names else (self.phi if qty == "phi" else self.rho)
        L = math.hypot(z1 - z0, (y1 - y0) if g.dim == 2 else 0.0)
        ncell = max(L / g.hmin, 1.0)
        M = int(min(max(4 * ncell, 64), 20000))
        s_ = np.linspace(0.0, 1.0, M + 1)
        zs = z0 + s_ * (z1 - z0)
        ys = y0 + s_ * (y1 - y0) if g.dim == 2 else np.zeros_like(zs)
        v = np.asarray(self._interp(A, zs, ys) if g.dim == 2 else self._interp(A, zs, None), float)
        # samples inside a conductor (PEC: no field there) are excluded -> NaN
        if self.local_es is not None:
            ids, _ = self.local_es.mesh.locate(zs, ys)
            v = np.where(self.local_es.P.solid[ids], np.nan, v)
            return s_, zs, ys, v
        if not hasattr(self, "_interior_f"):
            from ..mesh.grid import conductor_interior_nodes
            self._interior_f = conductor_interior_nodes(self.mats.cell_mat).astype(float)
        if self._interior_f.any():
            sv = np.asarray(self._interp(self._interior_f, zs, ys) if g.dim == 2
                            else self._interp(self._interior_f, zs, None), float)
            v = np.where(sv > 0.999, np.nan, v)
        return s_, zs, ys, v

    @staticmethod
    def _extremum(s_, v, sgn):
        """(value, s) of the extremum, refined by a parabola through the three samples around it."""
        k = int(np.argmax(sgn * v))
        M = len(v) - 1
        if 0 < k < M:
            f0, f1, f2 = v[k - 1], v[k], v[k + 1]
            den = f0 - 2 * f1 + f2
            if np.isfinite(den) and den != 0:
                d = 0.5 * (f0 - f2) / den
                if abs(d) <= 1:
                    return f1 - 0.25 * (f0 - f2) * d, s_[k] + d * (s_[1] - s_[0])
        return v[k], s_[k]

    def _line_probe(self, lp):
        """History values of a line probe: [min, position of min][, max, position of max]."""
        _, qty, along, z0, y0, z1, y1, rmin, rmax = lp
        s_, zs, ys, v = self._line_profile(qty, z0, y0, z1, y1)
        ok = np.isfinite(v)                       # NaN = inside a conductor
        trap = trapezoid
        if not ok.any():
            nan = float("nan")
            return [nan] + [nan, nan] * (int(bool(rmin)) + int(bool(rmax)))
        den = trap(ok.astype(float), s_)
        avg = trap(np.where(ok, v, 0.0), s_) / den if den > 0 else float(v[ok].mean())
        out = [float(avg)]                                                # line average (vacuum part)
        for on, sgn in ((rmin, -1.0), (rmax, 1.0)):
            if on:
                val, sk = self._extremum(s_, np.where(ok, v, -sgn * np.inf), sgn)
                pos = (z0 + sk * (z1 - z0)) if along == "z" else (y0 + sk * (y1 - y0))
                out += [float(val), float(pos)]
        return out

    def _probe(self, qty, z, y):
        names = {"Ez": 0, "Ey": 1, "Ex": 2, "Bz": 3, "By": 4, "Bx": 5}
        if qty in names:
            A = self.F[names[qty]]
        elif qty == "phi":
            A = self.phi
        else:
            A = self.rho
        return float(self._interp(A, np.array([z]), np.array([y]))[0])

    def power_through(self, pl):
        """Poynting power through an axis-aligned line (W, per unit depth in ZY, per m^2 in 1D)."""
        g = self.grid
        F = self.F
        if self.em:
            # radiated power: self-consistent (Yee) fields only, applied static fields excluded
            F = np.zeros_like(self.F)
            self.yee.nodal(F)
            if getattr(self.yee,"macro",False):
                F[3:] *= self.yee.inv_mu_node  # μ0 H for the existing flux formulas
        ev = self.ev
        pos = ev.num(pl["position"])
        if g.dim == 1:
            i = int(round((pos - g.z_min) / g.dz))
            return float((F[2][i] * F[4][i] - F[1][i] * F[5][i]) / C.mu0)
        a, b = sorted((ev.num(pl["start"]), ev.num(pl["end"])))
        if pl["orientation"] == "z":
            i = min(max(int(round((pos - g.z_min) / g.dz)), 0), g.nz)
            ys = g.y
            sel = (ys >= a - 1e-12) & (ys <= b + 1e-12)
            if g.rz:
                Sz = F[1][i] * F[5][i] - F[2][i] * F[4][i]
                wgt = 2 * np.pi * ys
            else:
                Sz = F[2][i] * F[4][i] - F[1][i] * F[5][i]
                wgt = np.ones_like(ys)
            return float(trapezoid((Sz * wgt)[sel], ys[sel]) / C.mu0) if sel.sum() > 1 else 0.0
        j = min(max(int(round((pos - g.y_min) / g.dy)), 0), g.ny)
        zs = g.z
        sel = (zs >= a - 1e-12) & (zs <= b + 1e-12)
        if g.rz:
            Sy = F[2][:, j] * F[3][:, j] - F[0][:, j] * F[5][:, j]
            wgt = 2 * np.pi * g.y[j]
        else:
            Sy = F[0][:, j] * F[5][:, j] - F[2][:, j] * F[3][:, j]
            wgt = 1.0
        return float(trapezoid(Sy[sel] * wgt, zs[sel]) / C.mu0) if sel.sum() > 1 else 0.0

    def history_row(self):
        row = [self.step_count, self.t]
        for sp in self.species:
            n = self.comm.allsum(sp.n)
            ke = self._kern(K.kinetic_energy, sp.n)[0](sp._u0, sp._u1, sp._u2, sp._w, sp.n, sp.m, self.rel) if sp.n else 0.0
            ke = self.comm.allsum(ke)
            if self.grid.rz:
                pass  # weights already include 2*pi*r (real particles)
            row += [n, ke]
        row.append(self.field_energy())
        dtint = max(self.t - self.hist_t0, 1e-300)
        cs = self.comm.allreduce(self.coll_side.copy()) if self.size > 1 else self.coll_side
        co = (self.comm.allreduce(self.coll_obj.copy()) if self.size > 1 else self.coll_obj) if self.obj_cur else None
        ea = self.comm.allreduce(self.emit_acc.copy()) if self.size > 1 else self.emit_acc
        allsides = ("z_min", "z_max", "y_min", "y_max")
        row += [cs[1 + allsides.index(sd)] / dtint for sd in self._current_sides()]
        if self.obj_cur:
            row += list(co / dtint)
        row += list(ea[:len(self.emitters)] / dtint)
        if self.see is not None:
            row += self.see.history_values(dtint)
        row += [self.vfuncs[i](self.t) for i in self.voltage_history]
        row += [self._probe(q, z, y) for (_, q, z, y) in self.probes]
        for lp in self.line_probes:
            row += self._line_probe(lp)
        row += [self.power_through(pl) for pl in self.plines]
        if self.energy_diag is not None:
            row += self.energy_diag.history_values()
        self.coll_side[:] = 0
        self.coll_obj[:] = 0
        self.emit_acc[:] = 0
        self.hist_t0 = self.t
        return row

    def field_snapshot(self):
        g = self.grid
        d = {"t": self.t, "step": self.step_count, "z": g.z, "y": g.y, "phi": self.phi,
             "rho": self.rho, "geometry": self.geometry,
             "cell_mat": self.mats.cell_mat.astype(np.int8)}     # lets the plots hide conductor interiors
        d.update(self.metal_shape)
        if not self.em and self.poisson is not None:
            # space-charge potential = total minus the applied (Laplace) part of the electrodes
            try:
                d["phi_sc"] = self.phi - self.poisson.laplace_field(self.voltages(self.t))
            except Exception:  # noqa: BLE001
                pass
        for c_, nm in enumerate(("E", "E", "E", "B", "B", "B")):
            d[f"{nm}{self.comp[c_ % 3]}"] = self.F[c_]
        if self.energy_diag is not None:
            d.update(self.energy_diag.current_snapshot())
        if self.local_es is not None:
            d.update(self.local_es.snapshot(self))
        elif self.em and len(self.species):
            Q, per = self._deposit_charge()
            d["rho"] = self.density(Q)
            for k, v in per.items():
                d[f"rho_{k}"] = self.density(self.comm.allreduce(v) if self.size > 1 else v)
        elif len(self.species) > 1:
            _, per = self._deposit_charge()
            for k, v in per.items():
                d[f"rho_{k}"] = self.density(self.comm.allreduce(v) if self.size > 1 else v)
        return d

    def particle_snapshot(self, nmax):
        d = {"t": self.t, "step": self.step_count}
        for sp in self.species:
            s = sp.snapshot(nmax, self.rng)
            for k, v in s.items():
                d[f"{sp.name}__{k}"] = v
        return d

    def geometry_data(self):
        g = self.grid
        data = {"z": g.z, "y": g.y, "node_cond": self.mats.node_cond, "cell_mat": self.mats.cell_mat,
                "cell_obj": self.mats.cell_obj, "eps_cell": self.mats.eps_cell, "geometry": self.geometry,
                **self.metal_shape}
        if self.local_es is not None:
            data.update(local_points=g.local_mesh.points, local_triangles=g.local_mesh.triangles,
                        local_cell_mat=self.local_es.P.cell_mat,
                        local_node_cond=self.local_es.P.node_cond, mesh_type="local P1 triangles (fixed)")
        return data

    # ==========================================================================
    def run(self, callback=None, should_stop=None):
        out = self.out
        cols = self.history_columns()
        out.start_history(cols)
        out.write_json("run_info.json", {
            "name": self.model.get("name"), "geometry": self.geometry,
            "solver": "electromagnetic" if self.em else self.model["simulation"]["solver"],
            "dt": self.dt, "n_steps": self.n_steps, "t_end": self.n_steps * self.dt,
            "grid": {"nz": self.grid.nz, "ny": self.grid.ny, "dz": self.grid.dz, "dy": self.grid.dy,
                     **({"mesh_type": "local P1 triangles (fixed)",
                         "local_nodes": len(self.local_es.mesh.points),
                         "local_triangles": len(self.local_es.mesh.triangles)}
                        if self.local_es is not None else {})},
            "species": [{"name": s.name, "q": s.q, "m": s.m} for s in self.species],
            "conductors": [c_["name"] for c_ in self.mats.conductors],
            "objects": self.obj_names, "components": self.comp,
            "mpi_ranks": self.size, "threads": self.nchunk,
            "em_coupling": self.model['simulation'].get('em_coupling','legacy'),
            "momentum_time_layout": "synchronized" if self.work_centered else "leapfrog",
            "history_units": dict(zip(cols, self.history_units())),
        })
        if out.enabled:
            from ..model.model import save
            save(self.model, os.path.join(self.out_dir, "model.pic.json"))
        out.save_npz("", "geometry.npz", self.geometry_data())
        self.log(f"dt = {self.dt:.4g} s, steps = {self.n_steps}, MPI ranks = {self.size}, "
                 f"threads = {self.nchunk}")
        self._diag(force=True)
        tstart = time.time()
        last_print = 0.0
        stopped = False
        ctrl_every = max(1, min(self.live_every, 20))
        while self.step_count < self.n_steps:
            self.step()
            self._diag()
            if self.step_count % ctrl_every == 0:
                # pause / resume: the GUI creates / removes the file PAUSE in the output folder
                paused = bool(self.comm.bcast(out.pause_requested()))
                if paused:
                    if self.rank == 0:
                        print(f"PAUSED {self.step_count} {self.n_steps} {self.t:.6e}", flush=True)
                    self._write_live()
                    tp = time.time()
                    while paused:
                        time.sleep(0.2)
                        paused = bool(self.comm.bcast(out.pause_requested() and not out.stop_requested()))
                    tstart += time.time() - tp           # paused time is not run time
                    if self.rank == 0:
                        print(f"RESUMED {self.step_count} {self.n_steps} {self.t:.6e}", flush=True)
                if bool(self.comm.bcast(out.stop_requested())):
                    self.log("Stop requested - finishing")
                    stopped = True
                    break
                ntot = sum(sp.n for sp in self.species)
                ntot = self.comm.allreduce(ntot) if self.size > 1 else ntot
                if self.max_particles > 0 and ntot > self.max_particles:
                    self.log(f"  WARNING: {ntot} macro-particles exceed the particle limit "
                             f"({self.max_particles:.3g}, Study / Solver) - run stopped. Raise the limit, "
                             f"lower the emitted current or the particles per cell.")
                    stopped = True
                    break
            if self.step_count % self.live_every == 0 or self.step_count == self.n_steps:
                stop = out.stop_requested() or (should_stop is not None and should_stop())
                stop = bool(self.comm.bcast(stop))
                if callback is not None:
                    callback(self)
                self._write_live()          # collective (charge deposit); rank 0 writes
                el = time.time() - tstart
                if self.rank == 0 and (el - last_print > 0.5 or self.step_count == self.n_steps):
                    last_print = el
                    npart = sum(sp.n for sp in self.species) * self.size
                    print(f"PROGRESS {self.step_count} {self.n_steps} {self.t:.6e} {npart} {el:.2f}",
                          flush=True)
                if stop:
                    stopped = True
                    self.log("Stop requested - finishing")
                    break
        self._diag(force=True)
        if self.spectral_power is not None:
            self.spectral_power.finish()
        if self.energy_diag is not None:
            self.energy_diag.close()
        if self.mcc is not None:
            self.mcc.finish()
        out.close()
        el = time.time() - tstart
        self.log(f"Finished {self.step_count} steps in {el:.2f} s "
                 f"({1e3 * el / max(self.step_count, 1):.2f} ms/step). Timers: " +
                 ", ".join(f"{k}={v:.2f}s" for k, v in self.timers.items()))
        return not stopped

    def _diag(self, force=False):
        t0 = time.perf_counter()
        s = self.step_count
        if self.spectral_power is not None:
            self.spectral_power.sample()
        if (force or s % self.h_every == 0) and (not self.history_rows or self.history_rows[-1][0] != s):
            row = self.history_row()
            self.history_rows.append(row)
            self.out.history(row)
            if len(self.history_rows) == 60 or (force and not getattr(self, "_refl_checked", False)):
                self._check_reflection()
        if force or s % self.f_every == 0:
            snap = self.field_snapshot()
            self.out.save_npz("fields", f"field_{s:07d}.npz", snap)
        if force or s % self.p_every == 0:
            self.out.save_npz("particles", f"part_{s:07d}.npz", self.particle_snapshot(self.max_dump))
        self.timers["diag"] += time.perf_counter() - t0

    def _check_reflection(self):
        """One-time warning when (almost) all emitted current returns to the emitting surface:
        the injected current exceeds the space-charge limit and a virtual cathode has formed."""
        if len(self.history_rows) < 15:
            return
        self._refl_checked = True
        try:
            cols = self.history_columns()
            H = np.array(self.history_rows[len(self.history_rows) // 3:])
            emit = sum(H[:, i].mean() for i, c_ in enumerate(cols) if c_.startswith("Iemit_"))
            if emit == 0:
                return
            coll = {c_: H[:, i].mean() for i, c_ in enumerate(cols) if c_.startswith("I_")}
            back = max(coll.items(), key=lambda kv: abs(kv[1]), default=(None, 0.0))
            n_alive = sum(self.comm.allsum(sp.n) for sp in self.species)
            if back[0] and abs(back[1]) > 0.95 * abs(emit) and n_alive < 5000:
                self.log(f"  WARNING: {abs(back[1] / emit) * 100:.0f} % of the emitted current returns to "
                         f"'{back[0][2:]}' - the injected current is above the space-charge limit and a "
                         "virtual cathode sits at the emitter. Lower the beam current density (about "
                         "J_CL = 2.33e-6 V^1.5/d^2 A/m^2 for a planar gap), raise its energy, or use the "
                         "'scl' emission model.")
        except Exception:  # noqa: BLE001
            pass

    def _write_live(self):
        if not self.out.enabled and self.size == 1:
            return
        d = self.field_snapshot()
        if self.rank != 0 or not self.out.enabled:
            return
        d.update(self.particle_snapshot(min(4000, self.max_dump)))
        d.update(self.line_snapshot())
        H = np.array(self.history_rows, dtype=float) if self.history_rows else np.zeros((0, 0))
        d["history"] = decimate_minmax(H, 2000)          # whole run, envelope-preserving
        d["history_tail"] = H[-4096:]                     # last raw samples (exact spectrum)
        d["history_columns"] = np.array(self.history_columns())
        d["history_units"] = np.array(self.history_units())
        d["progress"] = np.array([self.step_count, self.n_steps])
        d["t_end"] = self.n_steps * self.dt
        self.out.save_npz("", "live.npz", d, optional=True)

    def line_snapshot(self):
        """Profiles of the line probes for the live monitor: line_<name> (values), line_<name>_s
        (coordinate along the line) and line_probes (name|quantity|along|z0|y0|z1|y1|minmax)."""
        d, meta = {}, []
        for lp in self.line_probes:
            name, qty, along, z0, y0, z1, y1 = lp[:7]
            try:
                _, zs, ys, v = self._line_profile(qty, z0, y0, z1, y1)
            except Exception:  # noqa: BLE001
                continue
            d[f"line_{name}"] = v
            d[f"line_{name}_s"] = zs if along == "z" else ys
            ext = ("min" if lp[7] else "") + ("max" if lp[8] else "")
            meta.append(f"{name}|{qty}|{along}|{z0}|{y0}|{z1}|{y1}|{ext}")
        if meta:
            d["line_probes"] = np.array(meta)
        return d

    def history_array(self):
        return np.array(self.history_rows), self.history_columns()
