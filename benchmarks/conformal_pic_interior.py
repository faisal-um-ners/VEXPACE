"""Beam-on validation for regular cells of the staged planar conformal solver."""
import json

import numpy as np

from conformal_cavity import cavity_model
from conformal_wall_trajectories import continuity
from picstudio.constants import c, e, eps0, me
from picstudio.core.simulation import Simulation


def prepare(positions, weights):
    model, _ = cavity_model("lossy_disk")
    model["objects"][0]["record_current"] = True
    model["species"] = [{"name": "beam", "preset": "electron"}]
    model["simulation"].update(relativistic=True, field_gathering="energy-conserving")
    sim = Simulation(model, backend="cpu", write_output=False, log=lambda _:None)
    gamma = 1 + 50e3*e/(me*c*c)
    u = c*np.sqrt(gamma**2-1)
    z,y = positions.T
    zero = np.zeros_like(z)
    sim.species[0].add(z,y,np.full_like(z,u),zero,zero,weights)
    return sim


def node_divergence(fz,fy):
    out = np.zeros((fz.shape[0]+1,fz.shape[1]))
    out[:-1] += fz
    out[1:] -= fz
    out[:,:-1] += fy
    out[:,1:] -= fy
    return out


def check_gather(sim):
    g,yee = sim.grid,sim.yee
    beam = sim.species[0]
    z,y = beam.z,beam.y
    # Affine test fields evaluated independently of the Yee gathering kernels.
    yee.E0[:] = 3e4 + 4e7*g.y
    yee.E1[:] = 2e4 - 5e7*g.z[:,None]
    yee.B2[:] = .015
    sim._em_fields(0)
    exact = np.zeros((6,beam.n))
    exact[0] = 3e4+4e7*y
    exact[1] = 2e4-5e7*z
    exact[5] = .015
    got = sim._gather(beam)
    scale = np.maximum(abs(exact),1e-12)
    error = np.max(abs(got-exact)/scale)
    np.testing.assert_allclose(got,exact,rtol=1e-12,atol=1e-12)
    for field in (yee.E0,yee.E1,yee.B2):
        field.fill(0)
    sim._em_fields(0)
    return float(error)


def interior():
    rng = np.random.default_rng(81)
    n = 1024
    length = 40e-6
    gamma = 1 + 50e3*e/(me*c*c)
    speed = c*np.sqrt(1-gamma**-2)
    positions = rng.uniform([-length/2,-5e-6],[length/2,5e-6],size=(n,2))
    weights = np.full(n,1000.*length/(speed*n*e))
    sim = prepare(positions,weights)
    gather_error = check_gather(sim)
    g,yee = sim.grid,sim.yee
    vacuum_nodes = (abs(g.z[:,None])<.45e-3) & (abs(g.y)<.45e-3)
    q0,_ = sim._deposit_charge()
    q = q0.copy()
    normalizer = np.sum(abs(q))
    continuity = gauss = current = 0.
    for _ in range(120):
        sim.step()
        after,_ = sim._deposit_charge()
        flux = node_divergence(yee.J0*g.dy,yee.J1*g.dz)
        continuity = max(continuity,np.max(abs(after-q+sim.dt*flux))/normalizer)
        electric_charge = eps0*node_divergence(yee.E0*g.dy,yee.E1*g.dz)
        gauss = max(gauss,np.max(abs((electric_charge-after+q0)[vacuum_nodes]))/normalizer)
        current = max(current,np.max(abs(yee.J0)))
        q = after
    assert continuity<1e-12 and gauss<1e-10 and current>0
    assert sim.species[0].n==n and np.isfinite(yee.B2).all()
    return dict(mesh_um=g.dz*1e6,beam_keV=50,initial_line_current_Am=1000,
                particles=n,steps=120,gather_relative_error=gather_error,
                continuity_relative_residual=continuity,gauss_drift_relative=gauss)


def wall_crossing(azimuth, incidence):
    theta=np.deg2rad(azimuth)
    direction=np.deg2rad(azimuth+incidence)
    k=np.array([np.cos(direction),np.sin(direction)])
    hit=1e-3*np.array([np.cos(theta),np.sin(theta)])
    gamma=1+50e3*e/(me*c*c)
    speed=c*np.sqrt(1-gamma**-2)
    # One of 32 macroparticles per axial cell at 1000 A/m.
    weight=1000.*10e-6/(32*speed*e)
    sim = prepare(np.array([hit-.10e-3*k]),np.array([weight]))
    beam=sim.species[0]
    speed=beam.u0[0]
    beam.u0[0]=speed*k[0]
    beam.u1[0]=speed*k[1]
    trajectory_residuals=[]
    deposit=sim.yee.deposit_cut

    def recorded_deposit(old,new,charge,Fz,Fy,guard):
        result=deposit(old,new,charge,Fz,Fy,guard)
        trajectory_residuals.append(continuity(result,charge))
        return result

    sim.yee.deposit_cut=recorded_deposit
    if not sim.yee.cavity_shape.contains(beam.z,beam.y).all():
        raise AssertionError("Beam must start in vacuum")
    for _ in range(200):
        sim.step()
        if not beam.n:
            collected=sum(sim.yee.collected_surface_charge.values())
            expected_charge=beam.q*weight
            assert np.isclose(collected,expected_charge,rtol=1e-10,atol=0)
            collector=sim.coll_obj[sim.obj_cur_slot[0]]
            assert np.isclose(collector,expected_charge,rtol=1e-12,atol=0)
            assert np.isfinite(sim.yee.B2).all()
            ledger=sim.yee.collected_surface_charge
            wall_nodes=np.array([n for n,q in ledger.items() if abs(q)>1e-9*abs(collected)])*1e-13
            error=np.abs(np.linalg.norm(wall_nodes,axis=1)-1e-3).max()
            assert error<1e-9 and max(trajectory_residuals)<1e-8
            return dict(azimuth_deg=azimuth, incidence_deg=incidence, steps=sim.step_count,
                        collected_charge_C=collected, collector_charge_C=collector,
                        wall_node_radial_error_m=error,
                        max_cut_trajectory_continuity_residual=max(trajectory_residuals))
    raise AssertionError("Wall-directed electron was not collected.")


def bunch_collection():
    gamma=1+50e3*e/(me*c*c)
    v=c*np.sqrt(1-gamma**-2)
    count=32
    weight=1000.*10e-6/(count*v*e)
    positions=np.column_stack((np.linspace(.890e-3,.899e-3,count),
                               np.linspace(-4.8e-6,4.8e-6,count)))
    sim=prepare(positions,np.full(count,weight))
    beam=sim.species[0]
    expected=float(beam.q*beam.w.sum())
    for _ in range(180):
        sim.step()
        if not beam.n:
            charge=sum(sim.yee.collected_surface_charge.values())
            reported=float(sim.coll_obj[sim.obj_cur_slot[0]])
            assert np.isclose(charge,expected,rtol=1e-9,atol=0)
            assert np.isclose(reported,expected,rtol=1e-12,atol=0)
            assert np.isfinite(sim.yee.energy())
            return dict(initial_particles=count, remaining_particles=beam.n,
                        steps=sim.step_count, collected_charge_C=charge,
                        expected_charge_C=expected, collector_charge_C=reported)
    raise AssertionError("Wall collection test retained particles after the flight time")


if __name__=="__main__":
    cases=[(0.,0.),(27.,0.),(63.,0.),(17.,37.),(53.,60.)]
    print(json.dumps({"interior":interior(),"wall":[wall_crossing(a,b) for a,b in cases],
                      "bunch_collection":bunch_collection()},
                     allow_nan=False),flush=True)
