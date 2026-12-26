"""Run the experimental time-domain cavity option through Simulation."""
import argparse
import json

import numpy as np
from scipy.signal import find_peaks
from scipy.special import j0, jn_zeros

from picstudio.constants import c, mu0
from picstudio.core.simulation import Simulation
from picstudio.model.model import new_model
from picstudio.fields.conformal_cavity import ConformalCavity2D


def cavity_model(case, mesh_um=10.):
    lossy = case == "lossy_disk"
    domain_half = .0015
    dz = mesh_um*1e-6
    cells = round(2*domain_half/dz)
    dz = 2*domain_half/cells
    z0, y0 = -domain_half+.27*dz, -domain_half-.19*dz
    model = new_model("2D-ZY", "electromagnetic")
    model["species"] = []
    model["simulation"].update(conformal_cavity=True, initial_field="none", em_conductors="pec only",
                               cfl="0.85", em_coupling="legacy")
    model["parallel"].update(mode="serial",threads=1)
    model["domain"].update(z_min=z0,z_max=z0+cells*dz,nz=cells,y_min=y0,y_max=y0+cells*dz,ny=cells)
    for v in model["boundaries"].values():
        v["field"] = "conductor"
    conductivity = 1e6
    metal = dict(name="Metal",shape="rectangle",z0=z0,z1=z0+cells*dz,y0=y0,y1=y0+cells*dz,
                 material="surface_impedance" if lossy else "conductor",surface_sigma=conductivity)
    if case=="tilted_pec_rectangle":
        angle = np.deg2rad(27.)
        rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        corners = np.array([[-1,-.7],[1,-.7],[1,.7],[-1,.7]])*1e-3 @ rotation.T
        cavity = dict(shape="polygon",points="; ".join(f"{z:.16g},{y:.16g}" for z,y in corners))
        reference = c/.004
    else:
        radius = .001
        cavity = dict(shape="circle",zc=0.,yc=0.,radius=radius)
        root = jn_zeros(1,1)[0]
        reference = c*root/(2*np.pi*radius)
    model["objects"] = [metal,dict(cavity,name="Vacuum cavity",material="vacuum")]
    return model, reference


def benchmark(case, mesh_um=10., stress=False):
    model, reference = cavity_model(case, mesh_um)
    lossy = case=="lossy_disk"
    radius = .001
    root = jn_zeros(1,1)[0]
    angle = np.deg2rad(27.)
    conductivity = 1e6
    sim = Simulation(model,backend="cpu",write_output=False,log=lambda _:None)
    yee,grid = sim.yee,sim.grid
    assert isinstance(yee,ConformalCavity2D)
    z,y = np.meshgrid((grid.z[:-1]+grid.z[1:])/2,(grid.y[:-1]+grid.y[1:])/2,indexing="ij")
    if case=="tilted_pec_rectangle":
        mode = np.sin(np.pi*(z*np.cos(angle)+y*np.sin(angle))/.002)
    else:
        mode = j0(root*np.hypot(z,y)/radius)
    area = yee._initial_area
    initial = mode[yee.active]
    initial -= np.average(initial,weights=area)
    if stress:
        rng = np.random.default_rng(131)
        yee.B2[yee.active] = rng.standard_normal(initial.size)
        yee.E0[yee.edge0] = c*rng.standard_normal(np.count_nonzero(yee.edge0))
        yee.E1[yee.edge1] = c*rng.standard_normal(np.count_nonzero(yee.edge1))
        energy = yee.energy()
        largest = energy
        dt = sim.dt
        for step in range(6000):
            yee.half_B(dt)
            yee.full_E(dt)
            yee.half_B(dt)
            if step%10==0:
                current = yee.energy()
                if not np.isfinite(current):
                    raise AssertionError("Non-finite field energy")
                largest = max(largest,current)
        return dict(case=case, mesh_um=grid.dz*1e6, dt_fs=dt*1e15, noise_steps=6000,
                    peak_energy_ratio=largest/energy, end_energy_ratio=yee.energy()/energy)
    yee.B2[yee.active] = initial
    weighted = initial*area/(area @ (initial*initial))
    dt = sim.dt
    period = 1/reference
    trace = np.empty(round(45*period/dt))
    # One real Simulation step exercises the selected field solver entry point.
    sim.step()
    for i in range(len(trace)):
        yee.half_B(dt)
        yee.full_E(dt)
        yee.half_B(dt)
        trace[i] = yee.B2[yee.active] @ weighted
    peaks,_ = find_peaks(trace,distance=.72*period/dt)
    peaks = peaks[(peaks*dt>6*period)&(peaks+1<len(trace))]
    left,mid,right = trace[peaks-1],trace[peaks],trace[peaks+1]
    offset = .5*(left-right)/(left-2*mid+right)
    time = (peaks+offset)*dt
    amp = mid-.25*(left-right)*offset
    frequency = 1/np.polyfit(np.arange(len(time)),time,1)[0]
    stable = bool(np.isfinite(trace).all() and np.max(abs(trace))<1.03 and
                  len(peaks)>20 and np.max(amp[-6:])<=1.002*np.max(amp[:6]))
    result = dict(case=case, mesh_um=grid.dz*1e6, dt_fs=dt*1e15, steps=len(trace), stable=stable,
                  frequency_GHz=frequency/1e9, reference_PEC_GHz=reference/1e9)
    if lossy:
        omega = 2*np.pi*reference
        rs = np.sqrt(omega*mu0/(2*conductivity))
        expected_q = omega*mu0*radius/(2*rs)
        q = -np.pi*frequency/np.polyfit(time,np.log(amp),1)[0]
        result.update(q=q,reference_q=expected_q)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("tilted_pec_rectangle","pec_disk","lossy_disk"))
    parser.add_argument("--stress",action="store_true",help="Seed broadband noise to exercise small cells.")
    args = parser.parse_args()
    for case in [args.case] if args.case else ("tilted_pec_rectangle","pec_disk","lossy_disk"):
        result = benchmark(case,stress=args.stress)
        print(json.dumps(result,allow_nan=False),flush=True)
        if args.stress:
            assert result["peak_energy_ratio"] < 1.25
            continue
        assert result["stable"] and abs(result["frequency_GHz"]/result["reference_PEC_GHz"]-1)<.002
        if "q" in result:
            assert abs(result["q"]/result["reference_q"]-1)<.02
