import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigs,splu,LinearOperator
from scipy.optimize import brentq
import json
# E_z=i*beta*w; weak equations after dividing longitudinal test by beta.
def solve(n, epsfun, stretch=lambda x,y:(1,1), target=30, tm=False):
 p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)])
 tris=[]
 for j in range(n):
  for i in range(n):
   a=j*(n+1)+i;b=a+1;c=a+n+1;d=c+1;tris.extend([(a,b,d),(a,d,c)])
 edges={}; boundary=set(); loc=[(0,1),(1,2),(2,0)]
 for tri in tris:
  for i,j in loc:
   e=tuple(sorted((tri[i],tri[j]))); edges.setdefault(e,len(edges))
   if any(np.all(p[list(e),axis]==v) for axis in (0,1) for v in (0,1)):boundary.add(edges[e])
 ne=len(edges); N=ne+len(p); A=lil_matrix((N,N),dtype=complex); B=A.copy(); k0=7.
 for tri in tris:
  x=p[list(tri)]; area=np.linalg.det(np.c_[np.ones(3),x])/2; G=np.linalg.inv(np.c_[np.ones(3),x])[1:,:].T
  ids=[edges[tuple(sorted((tri[i],tri[j])))] for i,j in loc]; s=np.array([1 if tri[i]<tri[j] else -1 for i,j in loc]); ids+= [ne+i for i in tri]
  C=np.array([2*np.linalg.det(G[[i,j]]) for i,j in loc])*s
  aa=np.zeros((6,6),complex);bb=aa.copy()
  for l in ([2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]):
   X=np.array(l)@x; sx,sy=stretch(*X); e=epsfun(*X); T=np.diag([sy/sx,sx/sy]); W=np.array([l[i]*G[j]-l[j]*G[i] for i,j in loc])*s[:,None]; q=area/3
   aa[:3,:3]+=q*(np.outer(C,C)/(sx*sy)-k0*k0*e*W@T@W.T)
   bb[:3,:3]-=q*W@T@W.T;bb[:3,3:]+=q*W@T@G.T
   aa[3:,:3]-=q*G@T@W.T;aa[3:,3:]+=q*(G@T@G.T-k0*k0*e*sx*sy*np.outer(l,l))
  A[np.ix_(ids,ids)]+=aa;B[np.ix_(ids,ids)]+=bb
 f=sorted(set(range(ne))-boundary)+[ne+i for i in range(len(p)) if np.all((p[i]>0)&(p[i]<1))];A=A.tocsc()[f][:,f];B=B.tocsc()[f][:,f]
 shift=target+0.13; lu=splu(A-shift*B); op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex)
 vals,V=eigs(op,k=8,which='LM',v0=np.random.default_rng(42).normal(size=len(f))); vals=shift+1/vals
 order=np.argsort(abs(vals-target)); i=order[0]
 if tm:
  near=[j for j in order if abs(vals[j]-target)<2]; i=max(near,key=lambda j:np.linalg.norm(V[np.array(f)>=ne,j])/np.linalg.norm(V[:,j]))
 v=V[:,i];z=vals[i];res=np.linalg.norm(A@v-z*B@v)/(np.linalg.norm(A@v)+abs(z)*np.linalg.norm(B@v));return dict(n=n,dofs=len(f),nnz=A.nnz+B.nnz,beta2=[z.real,z.imag],target=[complex(target).real,complex(target).imag],residual=res,relative_error=abs(z-target)/abs(target),longitudinal_fraction=float(np.linalg.norm(v[np.array(f)>=ne])/np.linalg.norm(v)))
if __name__=='__main__':
 # TE slab E_y independent of y is allowed by PEC y walls; x walls Dirichlet.
 qtarget=brentq(lambda z:np.sqrt(49*2.25-z)*np.tan(.25*np.sqrt(49*2.25-z))-np.sqrt(z-49)/np.tanh(.25*np.sqrt(z-49)),max(49+1e-8,49*2.25-(2*np.pi)**2+1e-8),49*2.25-1e-8)
 out={}
 for name,e,s,t,tm in [('tm',lambda x,y:1,lambda x,y:(1,1),49-2*np.pi**2,True),('slab',lambda x,y:2.25 if .25<x<.75 else 1,lambda x,y:(1,1),qtarget,False),('stretch',lambda x,y:1,lambda x,y:(1+1j*(x<.25 or x>.75),1+1j*(y<.25 or y>.75)),49-2*(np.pi/(1+.5j))**2,True)]:
  out[name]=[solve(n,e,s,t,tm) for n in (8,16,24)]
 print(json.dumps(out,indent=2))
