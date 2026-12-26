"""Grid masks and the unit electrode field (cathode 1 V, anode 0 V) on the Yee edges, for the WarpX run."""
import os
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
nx,ny,lo,nz=240,90,8,104; h=.25e-3
x=np.arange(nx+1)*h; y=(np.arange(nz+1)-lo)*h; X,Y=np.meshgrid(x,y,indexing='ij'); t=1e-9
cav=np.zeros(X.shape,bool)
for c in range(6): x0=(c+.25)*1e-2; cav|=(X>x0+t)&(X<x0+.5e-2-t)&(Y<2e-2-t)
anode=(Y>1e-2-t)&~cav; cath=Y<t; metal=anode|cath
N=(nx)*(nz+1); idx=lambda i,k:(i%nx)*(nz+1)+k
I,K=np.meshgrid(np.arange(nx),np.arange(1,nz),indexing='ij'); f=~metal[:nx,1:nz]; I,K=I[f],K[f]; n=idx(I,K)
r=np.r_[n,n,n,n,n]; c=np.r_[n,idx(I+1,K),idx(I-1,K),idx(I,K+1),idx(I,K-1)]; v=np.r_[4*np.ones(len(n)),-np.ones(4*len(n))]
o=np.setdiff1d(np.arange(N),n); A=sp.csr_matrix((np.r_[v,np.ones(len(o))],(np.r_[r,o],np.r_[c,o])),(N,N)).tocsc()
phi=sl.spsolve(A,cath[:nx].ravel().astype(float)).reshape(nx,nz+1); phi=np.vstack([phi,phi[:1]])
ex=-(phi[1:]-phi[:-1])/h; ez=-(phi[:,1:]-phi[:,:-1])/h
mx=~(metal[1:]&metal[:-1]); mz=~(metal[:,1:]&metal[:,:-1])
sig=np.zeros((nx,nz)); sig[10:30,lo+60:lo+80]=0.08825767
sx=np.zeros((nx,nz+1)); sx[:,1:nz]=.5*(sig[:,1:]+sig[:,:-1]); s2=np.vstack([sig[-1:],sig,sig[:1]]); sz=.5*(s2[1:]+s2[:-1])
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),'magnetron_masks.npz'),ex=ex*mx,ez=ez*mz,mx=mx,mz=mz,sx=sx,sz=sz,metal=metal)
