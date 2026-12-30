"""Final power of the straight-groove SPR (35 grooves 60 um deep, 50 keV, 1,000 A/m), WarpX side; needs pywarpx.

    python h60_warpx.py MESH_UM TIME_PS TIME_STEP_S OUT.npz copper|pec|ect trim

TIME_STEP_S: 2.0176e-15 times the mesh in um.  Without "trim" the domain is that of the example file (5 mm of vacuum).
WarpX x is VEXPACE z, WarpX z is VEXPACE y, WarpX B_y is VEXPACE B_x.

copper  Yee solver.  WarpX has no surface impedance, so its macroscopic medium is used: the outer cell of the metal
        gets the conductivity 1/(R h) and mu_r = 2R/(w0 mu0 h).  Seen from the vacuum the wall is then R(1+j), that of
        copper at 685 GHz.  The cells behind it are practically perfect metal.  All walls lie on grid lines.
pec     the same with perfect metal.
ect     conformal solver with an embedded boundary, perfect metal.
"""
import sys,time,numpy as np
from pywarpx import picmi, callbacks, particle_containers as PC
h=float(eval(sys.argv[1]));T=float(sys.argv[2])*1e-12;dt=float(sys.argv[3]);out=sys.argv[4];mode=sys.argv[5];I=1000.
qe,me,c,mu0=1.602176634e-19,9.1093837139e-31,299792458.,4e-7*np.pi
trim="trim" in sys.argv; u=1e-6; X0,X1,Y0,Y1=(-630.,5370.,-40.,1560.) if trim else (-2630.,7370.,-40.,5060.); nx,ny=round((X1-X0)/h),round((Y1-Y0)/h); assert abs(nx*h-X1+X0)<1e-6
def metal(X,Y):   # on cell centres, in um
    k=np.floor((X-300)/120); groove=(X>300)&(X<4440)&(X-300-120*k<60)
    return (Y<0)|((Y<60)&~groove)|((Y<110)&((X<250)|(X>4490)))|((Y>100)&(Y<110)&((X<300)|(X>4440)))
kw=dict(warpx_max_grid_size=256,warpx_blocking_factor=2)
grid=picmi.Cartesian2DGrid(number_of_cells=[nx,ny],lower_bound=[X0*u,Y0*u],upper_bound=[X1*u,Y1*u],
  lower_boundary_conditions=["open","dirichlet"],upper_boundary_conditions=["open","open"],
  lower_boundary_conditions_particles=["absorbing"]*2,upper_boundary_conditions_particles=["absorbing"]*2,**kw)
solver=picmi.ElectromagneticSolver(grid=grid,method="ECT" if mode=="ect" else "Yee",cfl=.9,warpx_pml_ncell=16)
e=1e-5*h; d=-1e-3*h; ebk={}
g="min(Y,30-if(abs(X-2370)<2100,abs(X-330-120*floor((X-330)/120+0.5)),60))"
v="min(Y-60,max(Y-110,min(min(X-250+CATH,4490-X),max(100-Y,min(X-300,4440-X)))))"
if mode=="ect":
    wall=f"-(max({g},{v})+{d})".replace("CATH",f"{-d-e:.12g}").replace("X","(x*1e6)").replace("Y","(z*1e6)")
    ebk=dict(warpx_embedded_boundary=picmi.EmbeddedBoundary(implicit_function=wall))
steps=int(np.ceil(T/dt)); el=picmi.Species(particle_type="electron",name="electrons")
sim=picmi.Simulation(solver=solver,max_steps=steps,time_step_size=dt,verbose=0,particle_shape=1,
  warpx_current_deposition_algo="esirkepov",warpx_field_gathering_algo="energy-conserving",warpx_use_filter=False,**ebk)
if mode!="ect":
    # metal as nested logical expressions in um; "inner" = metal whose 8 neighbours are all metal
    def M(X,Y):
        gr=f"(({X}>300)*({X}<4440)*(({X}-300-120*floor(({X}-300)/120))<60))"
        return f"min(1,({Y}<0)+({Y}<60)*(1-{gr})+({Y}<110)*(({X}<250)+({X}>4490))+({Y}>100)*({Y}<110)*(({X}<300)+({X}>4440)))"
    X,Y="(x*1e6)","(z*1e6)"; m=M(X,Y)
    if mode=="copper":
        f0=685e9; w0=2*np.pi*f0; R=np.sqrt(w0*mu0/2/5.8e7); G=1/(2*R); hm=h*u
        inner="*".join(M(f"({X}+{a*h:.12g})",f"({Y}+{b*h:.12g})") for a,b in((1,0),(-1,0),(0,1),(0,-1)))
        sig=f"({m})*({2*G/hm:.10g}+({inner})*1e10)"; mur=f"1+({m})*(1-{inner})*({2*R/(w0*mu0*hm):.10g}-1)"
        print("copper wall: R",R,"sigma",2*G/hm,"mu_r",2*R/(w0*mu0*hm),flush=True)
    else: sig=f"({m})*1e10"; mur=None
    sim.add_macroscopic_property(picmi.MacroscopicProperty(name="sigma",implicit_function=sig,method="backwardeuler"))
    sim.add_macroscopic_property(picmi.MacroscopicProperty(name="epsilon",value=picmi.constants.ep0))
    sim.add_macroscopic_property(picmi.MacroscopicProperty(name="mu",**({"implicit_function":f"({mur})*{mu0:.12g}"} if mur else {"value":mu0})))
sim.add_species(el,layout=None); sim.add_applied_field(picmi.ConstantAppliedField(Bx=100.))
sim.initialize_inputs(); sim.initialize_warpx()
F=lambda n,a: sim.fields.get(n,dir=a,level=0)
By,Ex,Ez=F("Bfield_fp","y"),F("Efield_fp","x"),F("Efield_fp","z"); pc=PC.ParticleContainerWrapper("electrons")
n=16; rng=np.random.default_rng(1); ga=1+50e3*qe/(me*c*c); U=c*np.sqrt(ga*ga-1)
w=np.full(n,I*dt/qe/n); o=np.zeros(n)
def inject():
    y=(70+10*(np.arange(n)+rng.random(n))/n)*u
    pc.add_particles(x=o+(250+2*e)*u,y=o,z=y,ux=o+U,uy=o,uz=o,w=w)
    if mode!="ect":     # the collector: electrons two cells inside the metal are removed from the calculation
        for x,ww in zip(pc.get_particle_x(copy_to_host=False),pc.get_particle_weight(copy_to_host=False)): ww[x>(4490+2*h)*u]=0
callbacks.installbeforestep(inject)
iu,idn,im=[round((a-X0)/h) for a in(X0+240,X1-240,2370)]; ir=idn; j0,jt=round(-Y0/h),round((Y1-240-Y0)/h)
a2=lambda A,*s: np.asarray(A[s]).squeeze()
def side(i):    # S_z(VEXPACE) = -Ey Bx/mu0 on a node plane
    b=a2(By,slice(i-1,i+1),slice(j0,jt)); return -(a2(Ez,slice(i,i+1),slice(j0,jt))*b.mean(0)).sum()*h*u/mu0
def top():      # S_y(VEXPACE) = Ez Bx/mu0
    b=a2(By,slice(iu,idn),slice(jt-1,jt+1)); return (a2(Ex,slice(iu,idn),slice(jt,jt+1))*b.mean(1)).sum()*h*u/mu0
def pr(i): return a2(Ez,slice(i,i+1),slice(jt-1,jt+1)).mean(),a2(By,slice(i-1,i+1),slice(jt-1,jt+1)).mean()
rows=[]; t0=time.time()
for k in range(1,steps+1):
    sim.step(1)
    if k%4==0: rows.append((k*dt,side(iu),side(idn),top(),*pr(im),*pr(ir)))
    if k%5000==0 or k==steps:
        np.savez(out,**dict(zip(("t","P_upstream","P_downstream","P_top","probe_middle_Ey","probe_middle_Bx","probe_right_Ey","probe_right_Bx"),np.array(rows).T)),wall=time.time()-t0,steps=k,Bmap=np.asarray(By[...]).squeeze()[::2,::2].astype(np.float32))
        r=np.array(rows[-400:]); print(k,f"t={k*dt*1e9:.3f} ns P={(r[:,2]-r[:,1]+r[:,3]).mean()/1e6:.4f} MW/m N={pc.nps} {time.time()-t0:.0f} s",flush=True)
print("finished",round(time.time()-t0),"s",flush=True)
