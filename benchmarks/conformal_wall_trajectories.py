"""Check cut-cell continuity for trajectories that reach a wall on a 10 µm grid."""
from collections import defaultdict
import json

import numpy as np

from picstudio.particles.conformal_wall import WallTrajectory


def continuity(result, q):
    residual = defaultdict(float)
    for node,charge in result["start_charge"].items():
        residual[node] -= charge
    for node,charge in result["end_charge"].items():
        residual[node] += charge
    for (a,b),charge in result["flux"].items():
        residual[a] += charge
        residual[b] -= charge
    return max(abs(charge) for charge in residual.values())/abs(q)


def benchmark():
    spacing=10e-6
    radius=1e-3
    grid=(np.arange(301)-150)*spacing
    theta=2*np.pi*np.arange(4096)/4096
    circle=radius*np.column_stack((np.cos(theta),np.sin(theta)))
    tilted_angle=np.deg2rad(27.)
    rotation=np.array([[np.cos(tilted_angle),-np.sin(tilted_angle)],
                       [np.sin(tilted_angle),np.cos(tilted_angle)]])
    rectangle=np.array([[-1,-.7],[1,-.7],[1,.7],[-1,.7]])*1e-3 @ rotation.T
    results=[]
    # Three incident angles and three angular positions exercise different sets
    # of crossed faces. Each proposed step is shorter than one grid cell.
    for name, outline in (("disk",circle),("tilted_rectangle",rectangle)):
        tracker=WallTrajectory(grid+.27*spacing,grid-.19*spacing,outline)
        for face in (0,len(outline)//3,len(outline)//2):
            a,b=outline[face],outline[(face+1)%len(outline)]
            middle=(a+b)/2
            normal=tracker.normals[face]
            tangent=(b-a)/np.linalg.norm(b-a)
            for angle in (0.,37.,75.):
                direction=np.cos(np.deg2rad(angle))*normal+np.sin(np.deg2rad(angle))*tangent
                start=middle-3e-6*direction
                end=middle+4e-6*direction
                q=-1.6e-15
                result=tracker.deposit(start,end,q)
                err=continuity(result,q)
                assert err<1e-8 and result["collected"], (name,face,angle,err)
                charge=sum(result["end_charge"].values())
                hit_error=np.linalg.norm(result["end"]-middle)
                assert abs(charge/q-1)<1e-9 and hit_error<1e-12
                results.append(dict(shape=name,face=face,incident_angle_deg=angle,
                                    mesh_um=10.,charge_C=charge,hit_position_error_m=hit_error,
                                    relative_continuity_residual=err))
    # Exercise a regular-to-cut-cell transition and an edge crossing without loss.
    for start,end,collect in (([.984e-3,.044e-3],[1.003e-3,.05e-3],True),
                              ([.972e-3,.045e-3],[.979e-3,.047e-3],False)):
        q=-1.6e-15
        result=WallTrajectory(grid+.27*spacing,grid-.19*spacing,circle).deposit(start,end,q)
        err=continuity(result,q)
        assert err<1e-8 and result["collected"]==collect, err
        results.append(dict(shape="disk_transition",mesh_um=10.,collected=collect,
                            relative_continuity_residual=err))
    return results


if __name__=="__main__":
    print(json.dumps(benchmark(),indent=2,allow_nan=False))
