import numpy as np
from scipy.linalg import eig
import json
# E_z=i*beta*w; weak equations after dividing longitudinal test by beta.
def solve(n, epsfun, stretch=lambda x,y:(1,1), target=30):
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
 ne=len(edges); N=ne+len(p); A=np.zeros((N,N),complex); B=A.copy(); k0=7.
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
 f=sorted(set(range(ne))-boundary)+[ne+i for i in range(len(p)) if np.all((p[i]>0)&(p[i]<1))];A=A[np.ix_(f,f)];B=B[np.ix_(f,f)]
 vals,V=eig(A,B); idx=np.flatnonzero(np.isfinite(vals));i=idx[np.argmin(abs(vals[idx]-target))];v=V[:,i];z=vals[i];res=np.linalg.norm(A@v-z*B@v)/(np.linalg.norm(A@v)+abs(z)*np.linalg.norm(B@v));return dict(n=n,beta2=[z.real,z.imag],residual=res,relative_error=abs(z-target)/abs(target))
if __name__=='__main__':
 out={}
 for name,e in [('vacuum',1),('dielectric',2.25),('lossy',2.25+.02j)]:
  target=49*e-np.pi**2;out[name]=[solve(n,lambda x,y:e,target=target) for n in (4,8,12)]
 print(json.dumps(out,indent=2))
