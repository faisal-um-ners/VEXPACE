"""VEXPACE side: the reentrant SPR of bench_spr_mesh.py with PEC metal instead of copper.

    python vexpace_run.py MESH_UM CURRENT_A_PER_M TIME_PS OUT.npz [conformal|staircase|plain|cut]

"plain": conformal walls without the sharp-corner correction (docs/THEORY.md section 5).  "cut": the same, and half a
cell is cut off each groove-bottom corner, as in WarpX.
"""
import copy,os,sys,time,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import bench_spr_mesh as b
from picstudio.core.simulation import Simulation
from picstudio.fields import metal_corners
h=float(eval(sys.argv[1]));h={3.33:10/3}.get(round(h,2),h);I=float(sys.argv[2]);T=float(sys.argv[3])*1e-12;out=sys.argv[4];walls=sys.argv[5] if len(sys.argv)>5 else 'conformal'
m=b.model(h,'conformal' if walls in ('plain','cut') else walls,I,time=T)
if walls in ('plain','cut'): metal_corners.SHARP=np.inf
if walls=='cut':
    tooth=next(o for o in m['objects'] if o['name'].startswith('Tooth'))
    for k in range(b.TEETH+1):
        for a,s in ((b.ENTRANCE+k*b.PERIOD,1),(b.ENTRANCE+k*b.PERIOD+b.WIDTH,-1)):
            p=[(a-s*b.PAD,-b.PAD),(a+s*h,-b.PAD),(a+s*h,0),(a,h),(a-s*b.PAD,h)]
            m['objects'].append(dict(copy.deepcopy(tooth),name=f'Cut {k} {s}',points='; '.join(f'{z*1e-6:.16g},{y*1e-6:.16g}' for z,y in p)))
for o in m['objects']: o['material']='conductor'
m['boundaries']['y_min']['field']='conductor'
s=Simulation(m,backend='cpu',write_output=False,log=lambda *_:0);g=s.grid
if T==0: print(repr(s.dt)); sys.exit()
ix=np.array([round((300+round(f*4140/40)*40+300)/h) for f in(.1,.3,.5,.7,.9)]); j=round(160/h)
n=int(np.ceil(T/s.dt)); tr=np.empty((n,5),np.float32); t0=time.time()
for k in range(n):
    s.step(); q=s.yee.B2; tr[k]=.25*(q[ix-1,j-1]+q[ix,j-1]+q[ix-1,j]+q[ix,j])
np.savez(out,trace=tr,dt=s.dt,N=s.species[0].n); print(out,'done',round(time.time()-t0),'s N',s.species[0].n,flush=True)
