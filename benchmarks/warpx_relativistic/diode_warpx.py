"""Relativistic coaxial diode in WarpX (RZ, Yee, embedded cathode stalk and anode): the VEXPACE example
relativistic_diode_rz_em. Only the physical numbers are shared. The Gauss-law emitter and the port are Python
callbacks, because WarpX does not have them.

    python diode_warpx.py DT STEPS SEED OUT.npy [REFINEMENT]

VEXPACE prints DT and STEPS for each refinement (run_vexpace.py diode)."""
import sys,numpy as np
from pywarpx import picmi, callbacks, particle_containers as PC
c,eps0,qe,me=299792458.,8.8541878188e-12,1.602176634e-19,9.1093837139e-31
R=int(sys.argv[5]) if len(sys.argv)>5 else 1; nr,na,nz=60*R,200*R,200*R+8; rout,Lz,rin,gap,V0=3e-2,.1,1e-2,1e-2,300e3; dr,dz=rout/nr,Lz/na; zc=Lz-gap
dt=float(sys.argv[1]); steps=int(sys.argv[2]); seed=int(sys.argv[3]); out=sys.argv[4]; npc=4
rng=np.random.default_rng(seed); d=-1e-3*dz   # body a hair smaller, so that the first vacuum cell stays open; see port()
grid=picmi.CylindricalGrid(number_of_cells=[nr,nz],n_azimuthal_modes=1,lower_bound=[0,0],upper_bound=[rout,nz*dz],
  lower_boundary_conditions=["none","absorbing_silver_mueller"],upper_boundary_conditions=["dirichlet","dirichlet"],
  lower_boundary_conditions_particles=["none","absorbing"],upper_boundary_conditions_particles=["absorbing","absorbing"],
  warpx_max_grid_size=1024,warpx_blocking_factor=4)
solver=picmi.ElectromagneticSolver(grid=grid,method="Yee",cfl=.9)
el=picmi.Species(particle_type="electron",name="electrons",warpx_save_particles_at_zhi=1,warpx_save_particles_at_eb=1,warpx_save_particles_at_xhi=1)
sim=picmi.Simulation(solver=solver,max_steps=steps,time_step_size=dt,verbose=0,particle_shape=1,
  warpx_embedded_boundary=picmi.EmbeddedBoundary(implicit_function=f"max(min({rin}+{d}-x,{zc}+{d}-z),z-({Lz}-({d})))"),
  warpx_current_deposition_algo="esirkepov",warpx_field_gathering_algo="energy-conserving",warpx_use_filter=False)
sim.add_species(el,layout=None)
sim.initialize_inputs(); sim.initialize_warpx()
F=lambda n,dd: sim.fields.get(n,dir=dd,level=0)
Er,Ez=F("Efield_fp","r"),F("Efield_fp","z")
pc=PC.ParticleContainerWrapper("electrons"); buf=PC.ParticleBoundaryBufferWrapper()
kc=int(round(zc/dz)); jr=int(round(rin/dr)); ks=int(round(.012/dz)); rn=np.arange(nr+1)*dr; rh=(np.arange(nr)+.5)*dr
A=np.pi*(rn[1:jr+1]**2-rn[:jr]**2); prof=np.where((rh>=rin),1/(rh*np.log(rout/rin)),0.)
E0=lambda a: np.array(a[...]).squeeze()
hist=[]; acc=dict(inj=0.)
def cat(l): return np.concatenate([np.asarray(a) for a in l]) if len(l) else np.zeros(0)
def before():
    n=sim.extension.warpx.getistep(0); t=n*dt
    e=E0(Ez); eh=e[:,kc][:jr+1]                      # E_z half a cell in front of the cathode
    q=np.zeros(jr)
    if pc.nps:
        z=cat(pc.get_particle_z()); r=cat(pc.get_particle_real_arrays("r",0)); w=cat(pc.get_particle_weight())
        m=(z<zc+dz)&(r<rin); q=np.bincount((r[m]/dr).astype(int),w[m]*(1-(z[m]-zc)/dz),jr)*-qe
    Es=.5*(eh[1:]+eh[:-1])-q/(eps0*A)
    Q=np.where(Es<0,-eps0*Es*A,0.); j=np.repeat(np.nonzero(Q)[0],npc)
    if len(j):
        rr=(j+rng.random(len(j)))*dr; w=Q[j]/qe/npc*rr/rh[j]; a=-qe/me*Es[j]
        th=2*np.pi*rng.random(len(j)); z=np.full(len(j),zc)
        pc.add_particles(x=rr*np.cos(th),y=rr*np.sin(th),z=z,ux=0*z,uy=0*z,uz=a*(rng.random(len(j))-1)*dt,w=w)
        acc['inj']+=w.sum()*qe
def port():                                       # current sheet that launches V(t) toward the diode
    n=sim.extension.warpx.getistep(0); V=-V0*min((n+.5)*dt/1e-9,1.)
    a=E0(Er); a=a[:,ks]+dt*2*c*V*prof/dz
    Er[:,ks]=a.reshape(np.array(Er[:,ks]).shape)
    Er[:jr,kc]=0.*np.array(Er[:jr,kc]); Ez[jr,:kc]=0.*np.array(Ez[jr,:kc])    # tangential E on the metal surface
    Er[:,na]=0.*np.array(Er[:,na])
def ws(b):
    if buf.get_particle_boundary_buffer_size("electrons",b)==0: return 0.
    return float(sum(np.sum(x) for x in buf.get_particle_boundary_buffer("electrons",b,"w",0)))*qe
def anode(side):
    if buf.get_particle_boundary_buffer_size("electrons","eb")==0: return 0.
    w=cat(buf.get_particle_boundary_buffer("electrons","eb","w",0)); z=cat(buf.get_particle_boundary_buffer("electrons","eb","z",0))
    return float(w[(z>.5*(zc+Lz))==bool(side)].sum())*qe
def after():
    n=sim.extension.warpx.getistep(0)
    if n%20==0:
        e=E0(Er); ez=E0(Ez); w=cat(pc.get_particle_weight()) if pc.nps else np.zeros(0)
        hist.append((n*dt,-e[jr:,100*R].sum()*dr,-ez[0,kc:na].sum()*dz,len(w),w.sum()*qe,acc['inj']/(20*dt),anode(1)/(20*dt),anode(0)/(20*dt),ws("x_hi")/(20*dt))); acc['inj']=0.; buf.clear_buffer()
        if n%400==0: print('%.2f ns line %.0f kV gap %.0f kV N %d Q %.3g inj %.0f A anode %.0f eb %.0f wall %.0f'%((n*dt*1e9,hist[-1][1]/1e3,hist[-1][2]/1e3)+hist[-1][3:]),flush=True)
callbacks.installbeforestep(before); callbacks.installafterEsolve(port); callbacks.installafterstep(after)
sim.step(steps); np.save(out,np.array(hist))
