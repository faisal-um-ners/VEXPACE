"""WarpX 2D (x periodic) electrostatic crossed-field diode, matched to VEXPACE crossed_field_gas_diode_mcc_zy
(200 x 100 cells, Lx = 0.5 mm, d = 1 mm, V = 100 V, B = 1.2 B_H out of plane, J = 1e21 e A/m^2, 0.1 eV
half-Maxwellian flux emission, 1600 macro-electrons per step, dt = 2 ps, 100 ns).
p_mTorr = 0: vacuum. p_mTorr > 0: argon background with electron elastic / excitation / ionization and
Ar+ isotropic / backscatter MCC, using the cross-section tables in picstudio/mcc/gases/Ar.

usage: python warpx_crossed_field_2d.py '{"p_mTorr": 100, "out": "warpx_zy_gas.npz"}'"""
import sys, json, math, os, time
import numpy as np
from pywarpx import picmi, callbacks, fields, particle_containers

QE, ME = 1.602176634e-19, 9.1093837015e-31
cfg = dict(d=1e-3, Lx=0.5e-3, V=100.0, b_ratio=1.2, flux=1e21, T_emit=0.1, nz=200, nx=100, dt=2e-12,
           t_end=100e-9, inj_per_step=1600, n_hist=50, snap_ns=[2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100],
           max_grid_size=100, seed=1, p_mTorr=0.0, Tgas=300.0, out="warpx_zy.npz",
           xsdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "picstudio", "mcc", "gases", "Ar"))
if len(sys.argv) > 1:
    cfg.update(json.loads(sys.argv[1]))
d, V, dt, Lx = cfg["d"], cfg["V"], cfg["dt"], cfg["Lx"]
BH = math.sqrt(2 * ME * QE * V) / (QE * d)
nsteps = int(round(cfg["t_end"] / dt))
vt = math.sqrt(cfg["T_emit"] * QE / ME)

grid = picmi.Cartesian2DGrid(
    number_of_cells=[cfg["nx"], cfg["nz"]], lower_bound=[0.0, 0.0], upper_bound=[Lx, d],
    lower_boundary_conditions=["periodic", "dirichlet"], upper_boundary_conditions=["periodic", "dirichlet"],
    lower_boundary_conditions_particles=["periodic", "absorbing"],
    upper_boundary_conditions_particles=["periodic", "absorbing"],
    warpx_potential_lo_z=0.0, warpx_potential_hi_z=V, warpx_max_grid_size=cfg["max_grid_size"], warpx_blocking_factor=4)
solver = picmi.ElectrostaticSolver(grid=grid, method="Multigrid", required_precision=1e-7)
electrons = picmi.Species(particle_type="electron", name="electrons",
                          warpx_save_particles_at_zlo=True, warpx_save_particles_at_zhi=True)
GAS = cfg["p_mTorr"] > 0
colls = []
if GAS:
    KB, TORR = 1.380649e-23, 133.322368
    gi = json.load(open(os.path.join(cfg["xsdir"], "gas.json")))
    MAR = float(gi["M_amu"]) * 1.66053906660e-27
    ngas = cfg["p_mTorr"] * 1e-3 * TORR / (KB * cfg["Tgas"])
    xs = lambda f: os.path.join(cfg["xsdir"], f)
    ions = picmi.Species(name="ions", charge="q_e", mass=MAR,
                         warpx_save_particles_at_zlo=True, warpx_save_particles_at_zhi=True)
    eproc = {"elastic": {"cross_section": xs("electron_scattering.dat")},
             "ionization": {"cross_section": xs("ionization.dat"), "energy": float(gi["E_iz"]), "species": ions}}
    for k, ch in enumerate(gi["excitations"], 1):
        eproc[f"excitation{k}"] = {"cross_section": xs(ch["file"]), "energy": float(ch["E"])}
    colls = [
        picmi.MCCCollisions(name="coll_elec", species=electrons, background_density=ngas,
                            background_temperature=cfg["Tgas"], background_mass=MAR, scattering_processes=eproc),
        picmi.MCCCollisions(name="coll_ion", species=ions, background_density=ngas,
                            background_temperature=cfg["Tgas"],
                            scattering_processes={"elastic": {"cross_section": xs("ion_scattering.dat")},
                                                  "elastic_back": {"cross_section": xs("ion_back_scatter.dat"),
                                                           "scattering_angle_model": "backward"}})]

sim = picmi.Simulation(solver=solver, time_step_size=dt, max_steps=nsteps, verbose=0, warpx_use_filter=False,
                       warpx_collisions=colls or None)
sim.add_applied_field(picmi.ConstantAppliedField(By=cfg["b_ratio"] * BH))
sim.add_species(electrons, layout=None)
if GAS:
    sim.add_species(ions, layout=None)
buf = particle_containers.ParticleBoundaryBufferWrapper()
pc = None
rng = np.random.default_rng(cfg["seed"])
W = cfg["flux"] * Lx * dt / cfg["inj_per_step"]          # real electrons per macro (per m in y)
snaps = {int(round(t * 1e-9 / dt)) for t in cfg["snap_ns"]}
hist, out, t0 = [], {}, time.time()
acc = dict(lo=0.0, hi=0.0, inj=0.0)


def wsum(bd, sp="electrons"):
    if buf.get_particle_boundary_buffer_size(sp, bd) == 0:
        return 0.0
    return float(sum(np.sum(a) for a in buf.get_particle_boundary_buffer(sp, bd, "w", 0)))


def inject():
    if sim.extension.warpx.getistep(0) * dt >= cfg.get("t_stop", 1e9):
        return
    n = cfg["inj_per_step"]
    vz = vt * np.sqrt(-2 * np.log(1 - rng.random(n)))
    f = rng.random(n)
    if cfg.get("centered"):
        # leapfrog-consistent birth after the push: born tau before the end of the step, moved over tau
        # in the surface field, velocity at the half step (as the push expects)
        Ez0 = float(np.mean(np.array(fields.EzFPWrapper(0)[...])[:, 0]))
        a = -QE * Ez0 / ME
        tau = f * dt
        z = np.maximum(1e-12, vz * tau + 0.5 * a * tau ** 2)
        uz = vz + a * (tau - 0.5 * dt)
    else:
        z, uz = np.maximum(1e-12, vz * f * dt), vz
    particle_containers.ParticleContainerWrapper("electrons").add_particles(
        x=rng.random(n) * Lx, z=z, ux=vt * rng.standard_normal(n),
        uy=vt * rng.standard_normal(n), uz=uz, w=np.full(n, W))
    acc["inj"] += n * W


def diag():
    global pc
    step = sim.extension.warpx.getistep(0)
    if step % cfg["n_hist"] == 0:
        lo, hi = wsum("z_lo"), wsum("z_hi")
        ilo, ihi = (wsum("z_lo", "ions"), wsum("z_hi", "ions")) if GAS else (0.0, 0.0)
        buf.clear_buffer()
        span = cfg["n_hist"] * dt
        pc = pc or particle_containers.ParticleContainerWrapper("electrons")
        # current per unit length in y (A/m) through each electrode, averaged over the interval
        hist.append([step * dt, acc["inj"] * QE / span / 1.0, lo * QE / span, hi * QE / span,
                     pc.get_particle_count(), ilo * QE / span, ihi * QE / span,
                     particle_containers.ParticleContainerWrapper("ions").get_particle_count() if GAS else 0])
        acc["inj"] = 0.0
        if step % (cfg["n_hist"] * 100) == 0:
            print(f"step {step} t={step*dt*1e9:.1f} ns N={pc.get_particle_count()} ({time.time()-t0:.0f}s)",
                  flush=True)
    if step in snaps:
        pcw = particle_containers.ParticleContainerWrapper("electrons")
        x = np.concatenate(pcw.get_particle_x()); z = np.concatenate(pcw.get_particle_z())
        uz = np.concatenate(pcw.get_particle_uz())
        k = rng.choice(len(x), min(len(x), 60000), replace=False) if len(x) else []
        tag = f"{step*dt*1e9:.0f}"
        out[f"x_{tag}"], out[f"z_{tag}"], out[f"uz_{tag}"] = x[k], z[k], uz[k]
        out[f"phi_{tag}"] = np.array(fields.PhiFPWrapper(0)[...])
        out[f"Ex_{tag}"] = np.array(fields.ExFPWrapper(0)[...])
        out[f"Ez_{tag}"] = np.array(fields.EzFPWrapper(0)[...])


if cfg.get("centered"):
    def after():
        inject(); diag()
    callbacks.installafterstep(after)
else:
    callbacks.installbeforestep(inject)
    callbacks.installafterstep(diag)
sim.step(nsteps)
np.savez_compressed(cfg["out"], hist=np.array(hist), cfg=json.dumps(cfg), wall=time.time() - t0, **out)
print("done", time.time() - t0)
