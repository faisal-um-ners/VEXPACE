"""Monte Carlo collisions (MCC) of charged macro-particles with a uniform neutral background.

Used by the ``electrostatic_mcc`` field solver.  After every push and wall check the electrons
and ions are tested for a collision with probability P = 1 - exp(-n_g sigma_T(eps) v dt) and the
colliding ones are scattered:

electrons   elastic (isotropic in the centre-of-mass frame, with atom recoil), every excitation
            channel (energy loss from gas.json, isotropic), ionization (E_iz lost, the remainder
            shared equally by two isotropic electrons; a new ion with the gas temperature is born
            at the same point)
ions        isotropic scattering and backscattering (charge exchange for the parent ion) against a
            neutral drawn from the Maxwellian of the gas, centre-of-mass energy tables

The scattering is done in the local orthonormal velocity frame of each geometry: (z, x, y) in 1D-Z,
(z, y, x) in 2D-ZY and (z, r, theta) in 2D-RZ.  It is therefore the same for all three geometries.
New particles get the weight of the parent electron.

What WarpX and EDIPIC offer beyond this (Coulomb collisions, DSMC): docs/METHODS.md section 6.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .. import constants as C
from . import kernels as KM
from .gas import GasData, gas_dir

KB = 1.380649e-23
QE = 1.602176634e-19
PRESSURE_UNITS = {"Pa": 1.0, "mTorr": 133.322368e-3, "Torr": 133.322368, "mbar": 100.0}
MCC_SOLVER = "electrostatic_mcc"


def is_mcc(model) -> bool:
    return model["simulation"].get("solver") == MCC_SOLVER


def settings(model, ev, base_dir=""):
    """Evaluated MCC settings of a (completed) model."""
    sim = model["simulation"]
    unit = sim.get("mcc_pressure_unit", "mTorr")
    p = ev.num(sim.get("mcc_pressure", "10")) * PRESSURE_UNITS[unit]
    T = ev.num(sim.get("mcc_temperature", "300"))
    gas = sim.get("mcc_gas", "Ar")
    return dict(
        gas=gas, folder=gas_dir(gas, sim.get("mcc_gas_dir", ""), base_dir),
        pressure=p, temperature=T, n_gas=p / (KB * T),
        electron_species=str(sim.get("mcc_electron_species", "") or "").strip(),
        ion_species=str(sim.get("mcc_ion_species", "") or "").strip(),
        elastic=bool(sim.get("mcc_elastic", True)), excitation=bool(sim.get("mcc_excitation", True)),
        ionization=bool(sim.get("mcc_ionization", True)),
        ion_isotropic=bool(sim.get("mcc_ion_isotropic", True)),
        ion_backscatter=bool(sim.get("mcc_ion_backscatter", True)),
        seed=int(ev.num(sim.get("mcc_seed", "1"))),
    )


def validate(model, ev, base_dir=""):
    """(level, message) list for the MCC settings; empty when the solver is not electrostatic_mcc."""
    if not is_mcc(model):
        return []
    msgs = []
    try:
        s = settings(model, ev, base_dir)
    except Exception as exc:   # noqa: BLE001 - report any bad input as a model error
        return [("error", f"MCC: {exc}")]
    if not (s["pressure"] > 0 and s["temperature"] > 0):
        msgs.append(("error", "MCC: gas pressure and temperature must be positive"))
    if not os.path.isfile(os.path.join(s["folder"], "gas.json")):
        msgs.append(("error", f"MCC: no gas.json in {s['folder']}"))
    names = [sp.get("name") for sp in model.get("species", [])]
    if s["electron_species"] and s["electron_species"] not in names:
        msgs.append(("error", f"MCC: electron species '{s['electron_species']}' is not defined"))
    if s["ion_species"] and s["ion_species"] not in names:
        msgs.append(("error", f"MCC: ion species '{s['ion_species']}' is not defined"))
    if not s["electron_species"] and not s["ion_species"]:
        msgs.append(("warning", "MCC: no electron or ion species selected - nothing collides"))
    if s["ionization"] and s["electron_species"] and not s["ion_species"]:
        msgs.append(("warning", "MCC: ionization without an ion species creates electrons only "
                                "(the ion charge is not kept)"))
    return msgs


class MonteCarloCollisions:
    def __init__(self, sim):
        self.sim = sim
        base = os.path.dirname(sim.model["_path"]) if sim.model.get("_path") else os.getcwd()
        self.cfg = cfg = settings(sim.model, sim.ev, base)
        self.gas = GasData(cfg["folder"])
        self.n_gas = cfg["n_gas"]
        self.rng = np.random.default_rng(cfg["seed"] + 7919 * sim.rank + 104729)
        self.ele = sim.sp_by_name.get(cfg["electron_species"]) if cfg["electron_species"] else None
        self.ion = sim.sp_by_name.get(cfg["ion_species"]) if cfg["ion_species"] else None
        if cfg["electron_species"] and self.ele is None:
            raise ValueError(f"MCC: electron species '{cfg['electron_species']}' is not defined")
        if cfg["ion_species"] and self.ion is None:
            raise ValueError(f"MCC: ion species '{cfg['ion_species']}' is not defined")
        g = self.gas
        self.s_exc = np.ascontiguousarray(g.exc if cfg["excitation"] else np.zeros((0, g.egrid.size)))
        self.exc_loss = g.exc_loss if cfg["excitation"] else np.zeros(0)
        tot = np.zeros_like(g.egrid)
        if cfg["elastic"]:
            tot += g.ela
        if cfg["excitation"] and len(g.exc):
            tot += g.exc.sum(axis=0)
        if cfg["ionization"]:
            tot += g.iz
        self.s_tot = tot
        self.vth = np.sqrt(KB * cfg["temperature"] / g.M)
        self.ic2 = sim.ic2
        self.cnt_e = np.zeros(3, dtype=np.int64)
        self.cnt_i = np.zeros(3, dtype=np.int64)
        self.wcnt_e = np.zeros(3)
        self.wcnt_i = np.zeros(2)
        self.eloss = np.zeros(3)
        self.n_births = 0
        self._env_e = None
        self._env_i = None
        sim.log(f"MCC: {g.name} at {cfg['pressure']:.4g} Pa ({cfg['pressure'] / 133.322368e-3:.4g} mTorr), "
                f"T = {cfg['temperature']:.4g} K, n_gas = {self.n_gas:.4g} m^-3; electrons: "
                f"{cfg['electron_species'] or '-'}, ions: {cfg['ion_species'] or '-'}")
        if self.ion is not None and abs(self.ion.m / g.M - 1.0) > 0.02:
            sim.log(f"  MCC note: ion mass {self.ion.m / C.amu:.4g} u differs from the {g.name} mass "
                    f"{g.M / C.amu:.4g} u; backscattering is then not resonant charge exchange")
        if self.ion is not None and not g.has_ions:
            sim.log("  MCC note: this gas folder has no ion-neutral tables; ions do not collide")
        self._check_dt()

    # ------------------------------------------------------------------
    def _check_dt(self):
        sim = self.sim
        vmax = 0.0
        try:
            vmax = max(abs(sim.ev.num(c["voltage"]) if not sim.ev.is_time_dependent(c["voltage"]) else 0.0)
                       for c in sim.mats.conductors) if sim.mats.conductors else 0.0
        except Exception:   # noqa: BLE001
            vmax = 0.0
        emax = max(2.0 * vmax, 100.0)
        nu = self.gas.max_electron_rate(self.n_gas, C.me, emax) if self.ele is not None else 0.0
        if nu > 0:
            pmax = 1.0 - np.exp(-nu * sim.dt)
            sim.log(f"  MCC: max electron collision frequency {nu:.3g} 1/s (up to {emax:.3g} eV), "
                    f"nu*dt = {nu * sim.dt:.3g}")
            if pmax > 0.1:
                sim.log(f"  WARNING: MCC collision probability per step reaches {pmax:.2f}; "
                        f"use dt <= {0.05 / nu:.3g} s so that at most ~5% of electrons collide per step")

    def _envelope_e(self, m):
        g = self.gas
        v = np.sqrt(2.0 * g.egrid * QE / m)
        return np.maximum.accumulate(self.n_gas * self.s_tot * v)

    def _envelope_i(self, mu):
        g = self.gas
        st = np.zeros_like(g.egrid)
        if self.cfg["ion_isotropic"]:
            st += g.ion_iso
        if self.cfg["ion_backscatter"]:
            st += g.ion_bs
        return np.maximum.accumulate(self.n_gas * st * np.sqrt(2.0 * g.egrid * QE / mu)), st[-1]

    def _nu_max(self, env, last_sigma, eps_max, mass):
        """Upper bound of the collision frequency for energies <= eps_max (eV).

        The envelope is the running maximum of n sigma v on the grid nodes; between two nodes the
        interpolated sigma times v can exceed both nodes by ~1e-8 relative, hence the 1e-3 margin
        (a larger bound only adds rejected candidates, the collision probability stays exact)."""
        g = self.gas
        k = int(np.searchsorted(g.egrid, eps_max))
        if k + 1 < env.size:
            return 1.001 * float(env[k + 1])
        return 1.001 * max(float(env[-1]), self.n_gas * last_sigma * np.sqrt(2.0 * eps_max * QE / mass))

    def _candidates(self, n, nu_max):
        """Null-collision candidates: each particle is a candidate with P_max = 1 - exp(-nu_max dt)."""
        pmax = -np.expm1(-nu_max * self.sim.dt)
        if pmax <= 0.0 or n == 0:
            return pmax, np.zeros(0, dtype=np.int64)
        k = self.rng.binomial(n, pmax)
        return pmax, np.sort(self.rng.choice(n, k, replace=False)).astype(np.int64)

    def collide(self):
        g = self.gas
        cfg = self.cfg
        dt = self.sim.dt
        if self.ele is not None and self.ele.n:
            sp = self.ele
            n = sp.n
            if self._env_e is None:
                self._env_e = self._envelope_e(sp.m)
            u2max = KM.max_u2(sp.u0, sp.u1, sp.u2, n)
            eps_max = sp.m * u2max / (np.sqrt(1.0 + u2max * self.ic2) + 1.0) / QE
            nu = self._nu_max(self._env_e, self.s_tot[-1], eps_max * 1.0001, sp.m)
            pmax, cand = self._candidates(n, nu)
            if cand.size:
                acc = np.empty(cand.size, dtype=np.int64)
                na = KM.electron_accept(cand, self.rng.random(cand.size), sp.u0, sp.u1, sp.u2, sp.m,
                                        self.ic2, self.n_gas, dt, g.x0, g.dx, self.s_tot, pmax, acc)
                idx = acc[:na]
                if na:
                    rnd = self.rng.random((na, 5))
                    new_idx = np.zeros(na, dtype=np.int64)
                    new_u = np.zeros((na, 3))
                    nn = KM.electron_collide(idx, rnd, sp.u0, sp.u1, sp.u2, sp.w, sp.m, self.ic2, g.M,
                                             g.x0, g.dx, g.ela, self.s_exc, self.exc_loss, g.iz, g.E_iz,
                                             cfg["elastic"], cfg["excitation"], cfg["ionization"],
                                             new_idx, new_u, self.cnt_e, self.wcnt_e, self.eloss)
                    if nn:
                        self._births(sp, new_idx[:nn], new_u[:nn])
        if self.ion is not None and self.ion.n and g.has_ions and (cfg["ion_isotropic"] or cfg["ion_backscatter"]):
            sp = self.ion
            n = sp.n
            mu = sp.m * g.M / (sp.m + g.M)
            if self._env_i is None:
                self._env_i = self._envelope_i(mu)
            env, last = self._env_i
            u2max = KM.max_u2(sp.u0, sp.u1, sp.u2, n)
            gmax = np.sqrt(u2max) + 8.0 * self.vth
            nu = self._nu_max(env, last, 0.5 * mu * gmax * gmax / QE * 1.0001, mu)
            pmax, cand = self._candidates(n, nu)
            if cand.size:
                KM.ion_collide(cand, sp.u0, sp.u1, sp.u2, sp.w, sp.m, self.ic2, g.M, self.n_gas, dt, self.vth,
                               g.x0, g.dx, g.ion_iso, g.ion_bs, cfg["ion_isotropic"], cfg["ion_backscatter"],
                               pmax, self.rng.standard_normal((cand.size, 3)), self.rng.random((cand.size, 4)),
                               self.cnt_i, self.wcnt_i)

    def _births(self, sp, parent, u):
        z, y, w = sp.z[parent].copy(), sp.y[parent].copy(), sp.w[parent].copy()
        k = parent.size
        sp.add(z, y, u[:, 0].copy(), u[:, 1].copy(), u[:, 2].copy(), w)
        self.n_births += k
        if self.ion is not None:
            v = self.vth * self.rng.standard_normal((k, 3))   # gamma = 1 at thermal speeds
            self.ion.add(z, y, v[:, 0], v[:, 1], v[:, 2], w)
            if self.ion.z_only:
                self.ion.u1[-k:] = 0.0
                self.ion.u2[-k:] = 0.0

    # ------------------------------------------------------------------
    def summary(self):
        sim = self.sim
        ce, ci, el = self.cnt_e.copy(), self.cnt_i.copy(), self.eloss.copy()
        we, wi = self.wcnt_e.copy(), self.wcnt_i.copy()
        nb = self.n_births
        if sim.size > 1:
            ce = sim.comm.allreduce(ce)
            ci = sim.comm.allreduce(ci)
            el = sim.comm.allreduce(el)
            we = sim.comm.allreduce(we)
            wi = sim.comm.allreduce(wi)
            nb = sim.comm.allreduce(nb)
        return {
            "gas": self.gas.name, "gas_folder": self.gas.folder, "source": self.gas.sources(),
            "pressure_Pa": self.cfg["pressure"], "temperature_K": self.cfg["temperature"],
            "n_gas_m3": self.n_gas,
            "electron_species": self.cfg["electron_species"], "ion_species": self.cfg["ion_species"],
            "macro_events": {"elastic": int(ce[0]), "excitation": int(ce[1]), "ionization": int(ce[2]),
                             "ion_isotropic": int(ci[0]), "ion_backscatter": int(ci[1])},
            "ion_bound_exceeded": int(ci[2]),
            "real_events": {"elastic": float(we[0]), "excitation": float(we[1]), "ionization": float(we[2]),
                            "ion_isotropic": float(wi[0]), "ion_backscatter": float(wi[1])},
            "ionization_births": int(nb),
            "energy_lost_J": {"elastic_recoil": float(el[0]), "excitation": float(el[1]),
                              "ionization": float(el[2])},
        }

    def finish(self):
        s = self.summary()
        ev_ = s["macro_events"]
        self.sim.log("MCC events: " + ", ".join(f"{k}={v}" for k, v in ev_.items()))
        out = self.sim.out
        if out.enabled:
            with open(os.path.join(self.sim.out_dir, "mcc_summary.json"), "w") as f:
                json.dump(s, f, indent=1)
