"""Normal-incidence copper flat-wall check for the planar macroscopic Yee update."""
import numpy as np

from picstudio.constants import c, eps0, mu0
from picstudio.expr import Evaluator
from picstudio.fields.fdtd import Yee2D
from picstudio.mesh.grid import Grid, Materials
from picstudio.model.model import default_boundaries


def benchmark(dx):
    omega = 2*np.pi*656.1e9
    interface = .0005
    g = Grid("2D-ZY", 0, .0008, round(.0008/dx), 0, 4*dx, 4)
    boundaries = default_boundaries("2D-ZY")
    for side in ("y_min","y_max"):
        boundaries[side]["field"] = "periodic"
    for side in ("z_min","z_max"):
        boundaries[side].update(field="absorbing",absorber_cells=round(80e-6/dx))
    sigma, epsilon, mu = 630940., 8.1393341e-10, 1.3670038e-8
    wall = dict(name="Copper",shape="rectangle",z0=interface,z1=g.z_max,
                y0=0,y1=g.y_max,material="macroscopic",macro_sigma=sigma,
                eps_r=epsilon/eps0,mu_r=mu/mu0)
    materials = Materials(g,[wall],boundaries,Evaluator())
    yee = Yee2D(g,materials,boundaries)
    plane = round(.0002/dx)
    wall_index = round(interface/dx)
    sample = wall_index+np.arange(1,7)
    dt = .42*dx/c
    periods = 48
    electric = np.zeros(len(sample),complex)
    magnetic = np.zeros(len(sample),complex)
    for i in range(round(periods*2*np.pi/omega/dt)):
        t = (i+1)*dt
        yee.half_B(dt)
        yee.full_E(dt)
        yee.E2[plane,:] = min(1.,t*omega/(16*np.pi))*np.sin(omega*t)
        yee.half_B(dt)
        if t > (periods-12)*2*np.pi/omega:
            phase = np.exp(1j*omega*t)
            electric += phase*(yee.E2[sample,1]+yee.E2[sample+1,1])/2
            magnetic += phase*yee.B1[sample,1]/mu
    impedance = np.mean(electric/magnetic)
    expected = np.sqrt(-1j*omega*mu/(sigma-1j*omega*epsilon))
    k = np.sqrt(omega**2*mu*epsilon+1j*omega*mu*sigma)
    depth = -1/np.polyfit(g.z[sample],np.log(abs(magnetic)),1)[0]
    target = 1/k.imag
    z_error = abs(impedance/expected-1)
    depth_error = abs(depth/target-1)
    print(f"{dx*1e6:g} um: Z={impedance:.6g} ohm, target={expected:.6g}, error={z_error:.2%}")
    print(f"           depth={depth*1e6:.4f} um, target={target*1e6:.4f}, error={depth_error:.2%}")
    return z_error,depth_error


if __name__ == "__main__":
    coarse=benchmark(2.5e-6)
    fine=benchmark(1.25e-6)
    assert max(coarse)<.12 and max(fine)<max(coarse), (coarse,fine)
