"""Planar magnetron in WarpX (2D, Yee): the VEXPACE example planar_magnetron_em without field smoothing.
The supply that holds the electrode voltage is not a WarpX feature; it is done here from Python,
and so is the Gauss-law emitter.

    python magnetron_masks.py; python magnetron_warpx.py STEPS SEED OUT.npy"""
import os,sys,numpy as np
from pywarpx import picmi, callbacks, particle_containers as PC
c,eps0,qe,me=299792458.,8.8541878188e-12,1.602176634e-19,9.1093837139e-31
nx,lo,nz,h=240,8,104,.25e-3; dt=5.30697225768679e-13; steps=int(sys.argv[1]); seed=int(sys.argv[2]); out=sys.argv[3]
V0,B0,npc=170e3,.16,2; rng=np.random.default_rng(seed); G=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'magnetron_masks.npz')); d=1e-3*h; L=nx*h
grid=picmi.Cartesian2DGrid(number_of_cells=[nx,nz],lower_bound=[0,-lo*h],upper_bound=[L,(nz-lo)*h],
  lower_boundary_conditions=["periodic","dirichlet"],upper_boundary_conditions=["periodic","dirichlet"],
  lower_boundary_conditions_particles=["periodic","absorbing"],upper_boundary_conditions_particles=["periodic","absorbing"],
  warpx_max_grid_size=1024,warpx_blocking_factor=8)
el=picmi.Species(particle_type="electron",name="electrons",warpx_save_particles_at_eb=1)
s="(x-0.01*floor(x/0.01))"                    # position in one cavity period
body=f"max({-d}-z,min(z-{1e-2+d},max(z-{2e-2+d},max({.25e-2-d}-{s},{s}-{.75e-2+d}))))"
sim=picmi.Simulation(solver=picmi.ElectromagneticSolver(grid=grid,method="Yee",cfl=.9),max_steps=steps,time_step_size=dt,verbose=0,
  particle_shape=1,warpx_embedded_boundary=picmi.EmbeddedBoundary(implicit_function=body),warpx_current_deposition_algo="esirkepov",
  warpx_field_gathering_algo="energy-conserving",warpx_use_filter=False)
sim.add_species(el,layout=None); sim.add_applied_field(picmi.ConstantAppliedField(By=B0))
sim.initialize_inputs(); sim.initialize_warpx()
F=lambda n,a: sim.fields.get(n,dir=a,level=0)
Ex,Ez,By=F("Efield_fp","x"),F("Efield_fp","z"),F("Bfield_fp","y")
pc=PC.ParticleContainerWrapper("electrons"); buf=PC.ParticleBoundaryBufferWrapper()
A=lambda f: np.array(f[...]).squeeze()
def put(f,a): f[...]=a.reshape(np.array(f[...]).shape)
cat=lambda l: np.concatenate([np.asarray(a) for a in l]) if len(l) else np.zeros(0)
wx=np.ones((nx,nz+1)); wz=np.ones((nx+1,nz)); wz[0]=wz[-1]=.5
ex1,ez1=G['ex'],G['ez']; norm=(wx*ex1**2).sum()+(wz*ez1**2).sum()
fx,fz=np.exp(-G['sx']*dt/eps0)*G['mx'],np.exp(-G['sz']*dt/eps0)*G['mz']
hist=[]; acc=[0.]; amp=[0.]
def step(): return sim.extension.warpx.getistep(0)
def supply():
    a,b=A(Ex),A(Ez); V=-V0*min((step()+1)*dt/1e-9,1.)
    p=(wx*a*ex1).sum()+(wz*b*ez1).sum(); p/=norm; amp[0]=p
    n1,n2=a*fx,b*fz
    q=((wx*n1*ex1).sum()+(wz*n2*ez1).sum())/norm; n1+=(V-q)*ex1; n2+=(V-q)*ez1
    da,db=n1-a,n2-b                          # B has already seen half a step of the uncorrected E
    put(By,A(By)-.5*dt*((da[:,1:]-da[:,:-1])/h-(db[1:]-db[:-1])/h)); put(Ex,n1); put(Ez,n2)
def before():
    t=step()*dt
    if t+.5*dt<.3e-9: return
    e=A(Ez)[:,lo]; q=np.zeros(nx)
    if pc.nps:
        z=cat(pc.get_particle_z()); m=z<h; x=cat(pc.get_particle_x())[m]; w=cat(pc.get_particle_weight())[m]
        q=-qe*np.bincount((x/h).astype(int)%nx,w*(1-z[m]/h),nx)
    Es=.5*(e[1:]+e[:-1])-q/(eps0*h); Q=np.where(Es<0,-eps0*Es*h,0.); j=np.repeat(np.nonzero(Q)[0],npc)
    if len(j):
        w=Q[j]/qe/npc; a=-qe/me*Es[j]; pc.add_particles(x=(j+rng.random(len(j)))*h,y=0*w,z=0*w,ux=0*w,uy=0*w,uz=a*(rng.random(len(j))-1)*dt,w=w)
        acc[0]+=w.sum()*qe
def after():
    n=step()
    if n%20: return
    an=ca=0.
    if buf.get_particle_boundary_buffer_size("electrons","eb"):
        w=cat(buf.get_particle_boundary_buffer("electrons","eb","w",0)); z=cat(buf.get_particle_boundary_buffer("electrons","eb","z",0)); an=w[z>.5e-2].sum()*qe; ca=w[z<=.5e-2].sum()*qe
    a,b=A(Ex),A(Ez); w=cat(pc.get_particle_weight()) if pc.nps else np.zeros(1)
    hist.append((n*dt,len(w),w.sum()*qe,acc[0]/(20*dt),an/(20*dt),ca/(20*dt),.5*(a[59,lo+60]+a[60,lo+60]),b[60,lo+32],amp[0])); acc[0]=0.; buf.clear_buffer()
    if n%1000==0: print('MAG %.2f ns N %d Q %.4g emit %.0f anode %.0f cath %.0f cavE %.3g'%((n*dt*1e9,)+hist[-1][1:7]),flush=True); np.save(out,np.array(hist))
callbacks.installbeforestep(before); callbacks.installafterEsolve(supply); callbacks.installafterstep(after)
sim.step(steps); np.save(out,np.array(hist))
