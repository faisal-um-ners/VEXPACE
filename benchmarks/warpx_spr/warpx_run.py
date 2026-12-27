"""WarpX side (2D Cartesian, ECT conformal solver, embedded boundary, PML); needs pywarpx.

    python warpx_run.py MESH_UM CURRENT_A_PER_M TIME_PS TIME_STEP_S OUT.npz

"python vexpace_run.py MESH CURRENT 0 -" prints the time step.  WarpX x is VEXPACE z, WarpX z is VEXPACE y; B_y is
then VEXPACE B_x.  All walls are moved into the vacuum by 1e-3 of a cell: a wall that lies exactly on a grid line, or
a hair behind it, leaves slivers of open cells and shifts the wave frequency by up to 4 %."""
import sys,time,numpy as np
from pywarpx import picmi, callbacks, particle_containers as PC
h=float(eval(sys.argv[1]));I=float(sys.argv[2]);T=float(sys.argv[3])*1e-12;dt=float(sys.argv[4]);out=sys.argv[5]
bc=sys.argv[6] if len(sys.argv)>6 else 'open'; seed=int(sys.argv[7]) if len(sys.argv)>7 else 1; method=sys.argv[8] if len(sys.argv)>8 else 'ECT'
c,qe,me=299792458.,1.602176634e-19,9.1093837139e-31
u=1e-6; X0,X1,Y0,Y1=-300.,5040.,-40.,560.; nx,ny=round((X1-X0)/h),round((Y1-Y0)/h); d=-1e-3*h
s="if(abs(X-2370)<2100,abs(X-330-120*floor((X-330)/120+0.5)),60)"
g=f"min(min(Y,30-{s}),(18*(30-{s})-10.6451612903226*(Y-42))/20.912)"
v="min(Y-60,max(Y-110,min(min(X-250+CATH,4490-X),max(100-Y,min(X-300,4440-X)))))"
e=1e-5*h   # the cathode face is only e behind its grid line, and electrons start 2e in front of it, so that they are not removed
wall=f"-(max({g},{v})+{d})".replace("CATH",f"{-d-e:.12g}").replace("X","(x*1e6)").replace("Y","(z*1e6)")
grid=picmi.Cartesian2DGrid(number_of_cells=[nx,ny],lower_bound=[X0*u,Y0*u],upper_bound=[X1*u,Y1*u],
  lower_boundary_conditions=[bc,"dirichlet"],upper_boundary_conditions=[bc,bc],
  lower_boundary_conditions_particles=["absorbing"]*2,upper_boundary_conditions_particles=["absorbing"]*2,
  warpx_max_grid_size=4096,warpx_blocking_factor=2)
solver=picmi.ElectromagneticSolver(grid=grid,method=method,cfl=.9,**({} if bc!='open' else dict(warpx_pml_ncell=16)))
el=picmi.Species(particle_type="electron",name="electrons")
steps=int(np.ceil(T/dt))
sim=picmi.Simulation(solver=solver,max_steps=steps,time_step_size=dt,verbose=0,particle_shape=1,
  warpx_embedded_boundary=picmi.EmbeddedBoundary(implicit_function=wall),
  warpx_current_deposition_algo="esirkepov",warpx_field_gathering_algo="energy-conserving",warpx_use_filter=False)
sim.add_species(el,layout=None); sim.add_applied_field(picmi.ConstantAppliedField(Bx=100.))
sim.initialize_inputs(); sim.initialize_warpx()
B=sim.fields.get("Bfield_fp",dir="y",level=0); pc=PC.ParticleContainerWrapper("electrons")
n=16; rng=np.random.default_rng(seed); ga=1+50e3*qe/(me*c*c); U=c*np.sqrt(ga*ga-1)
w=np.full(n,I*dt/qe/n); o=np.zeros(n)
def inject():
    y=(70+10*(np.arange(n)+rng.random(n))/n)*u
    pc.add_particles(x=o+(250+2*e)*u,y=o,z=y,ux=o+U,uy=o,uz=o,w=w)
callbacks.installbeforestep(inject)
px=[300+round(f*4140/40)*40 for f in(.1,.3,.5,.7,.9)]; ix=np.array([round((a-X0)/h) for a in px]); j=round((120-Y0)/h)
tr=np.empty((steps,5),np.float32); t0=time.time()
i0=ix.min()-1;
for k in range(steps):
    sim.step(1)
    b=np.asarray(B[i0:ix.max()+1,j-1:j+1]).squeeze(); q=ix-i0
    tr[k]=.25*(b[q-1,0]+b[q,0]+b[q-1,1]+b[q,1])
    if k%2000==0: np.savez(out+'.part.npz',trace=tr[:k+1],dt=dt); print(k,abs(tr[k]).max(),pc.nps,round(time.time()-t0),flush=True)
np.savez(out,trace=tr,dt=dt,N=pc.nps); print(out,'done',round(time.time()-t0),'s N',pc.nps,flush=True)
