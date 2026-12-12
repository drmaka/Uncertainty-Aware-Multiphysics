import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigs,splu,LinearOperator
from scipy.optimize import brentq
import json
# 1D invariant TE slab reduction, Dirichlet walls, interface fitted.
def slab(n, pml=0, contrast=1.25):
 x=np.linspace(-1,1,n+1); A=lil_matrix((n+1,n+1),dtype=complex); B=A.copy()
 for i in range(n):
  h=x[i+1]-x[i]; c=(x[i]+x[i+1])/2; e=1+contrast*(abs(c)<.5); s=1+1j*pml*(abs(c)>.5)
  m=h*np.array([[2,1],[1,2]])/6; k=np.array([[1,-1],[-1,1]])/h
  A[i:i+2,i:i+2]+=49*e*s*m-k/s; B[i:i+2,i:i+2]+=s*m
 A=A.tocsc()[1:-1,1:-1]; B=B.tocsc()[1:-1,1:-1]; shift=100; lu=splu(A-shift*B); op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex); z,V=eigs(op,k=4,which='LM',v0=np.ones(n-1)); z=shift+1/z
 return x[1:-1],A,B,z,V
# even TE: q tan(q a)=gamma coth(gamma b)
def exact(c):
 return brentq(lambda z:np.sqrt(49*(1+c)-z)*np.tan(.5*np.sqrt(49*(1+c)-z))-np.sqrt(z-49)/np.tanh(.5*np.sqrt(z-49)),max(49+1e-8,49*(1+c)-np.pi**2+1e-8),49*(1+c)-1e-8)
def run():
 out=[]
 for n in (40,80,160,320):
  x,A,B,z,V=slab(n); t=exact(1.25); i=np.argmin(abs(z-t)); v=V[:,i]; out.append(dict(n=n,exact=t,beta2=z[i].real,error=abs(z[i]-t)/t,residual=np.linalg.norm(A@v-z[i]*(B@v))/(np.linalg.norm(A@v)+abs(z[i])*np.linalg.norm(B@v))))
 track=[]; prev=None
 for c in (1.25,1.3,1.35,1.4):
  x,A,B,z,V=slab(160,contrast=c); V=V/np.linalg.norm(V,axis=0); scores=abs(V.conj().T@(np.cos(np.pi*x/2) if prev is None else prev)); i=np.argmax(scores); v=V[:,i]; track.append(dict(contrast=c,beta2=z[i].real,overlap=float(scores[i]/np.linalg.norm(np.cos(np.pi*x/2))) if prev is None else float(scores[i]),error=abs(z[i]-exact(c))/exact(c)));prev=v
 # uniform stretched interval analytic eigenvalue, same assembly with contrast=0 and stretch only exterior half; total complex length 2+i*pml
 p=[]
 for n in (40,80,160,320):
  x,A,B,z,V=slab(n,pml=1,contrast=0); t=49-(np.pi/(2+1j))**2;i=np.argmin(abs(z-t));v=V[:,i];p.append(dict(n=n,beta2=[z[i].real,z[i].imag],exact=[t.real,t.imag],error=abs(z[i]-t)/abs(t),residual=np.linalg.norm(A@v-z[i]*(B@v))/(np.linalg.norm(A@v)+abs(z[i])*np.linalg.norm(B@v))))
 return dict(slab=out,tracking=track,pml=p)
if __name__=='__main__': print(json.dumps(run(),indent=2))
