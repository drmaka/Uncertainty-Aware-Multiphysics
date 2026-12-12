import numpy as np, json
from pathlib import Path
from scipy.optimize import brentq
# Reuse exact assembly; expose candidate eigenvectors before target selection.
s=Path(__file__).with_name('vector_gates.py').read_text().split("if __name__")[0]
s=s[:s.index(' order=np.argsort')]+ ' return p,tris,edges,ne,f,A,B,vals,V\n'
exec(s)
def check(n,c=None,previous=None):
 t=49-2*np.pi**2 if c is None else brentq(lambda z:np.sqrt(49*(1+c)-z)*np.tan(.25*np.sqrt(49*(1+c)-z))-np.sqrt(z-49)/np.tanh(.25*np.sqrt(z-49)),max(49+1e-8,49*(1+c)-(2*np.pi)**2+1e-8),49*(1+c)-1e-8)
 p,tris,edges,ne,f,A,B,z,V=solve(n,lambda x,y:1 if c is None else 1+c*(.25<x<.75),target=t)
 U=np.zeros((ne+len(p),len(z)),complex);U[f]=V; samples=[]; refs=[]
 for tri in tris:
  x=p[list(tri)];G=np.linalg.inv(np.c_[np.ones(3),x])[1:,:].T;loc=[(0,1),(1,2),(2,0)];ids=[edges[tuple(sorted((tri[i],tri[j])))] for i,j in loc];sg=np.array([1 if tri[i]<tri[j] else -1 for i,j in loc]);
  for l in ([2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]):
   X,Y=np.array(l)@x;W=np.array([l[i]*G[j]-l[j]*G[i] for i,j in loc])*sg[:,None];et=W.T@U[ids];ez=1j*np.sqrt(z)*(np.array(l)@U[ne+np.array(tri)]);samples.append(np.vstack([et,ez]));
   if c is None:
    w=np.sin(np.pi*X)*np.sin(np.pi*Y);refs.append([-t/(2*np.pi**2)*np.pi*np.cos(np.pi*X)*np.sin(np.pi*Y),-t/(2*np.pi**2)*np.pi*np.sin(np.pi*X)*np.cos(np.pi*Y),1j*np.sqrt(t)*w])
   else:
    d=abs(X-.5);q=np.sqrt(49*(1+c)-t);g=np.sqrt(t-49);v=np.cos(q*d) if d<=.25 else np.cos(q*.25)*np.sinh(g*(.5-d))/np.sinh(g*.25);refs.append([0,v,0])
 F=np.array(samples).reshape(-1,len(z));r=np.array(refs).ravel();F/=np.linalg.norm(F,axis=0);r/=np.linalg.norm(r);score=abs(F.conj().T@(r if previous is None else previous));i=np.argmax(score);v=V[:,i];res=np.linalg.norm(A@v-z[i]*(B@v))/(np.linalg.norm(A@v)+abs(z[i])*np.linalg.norm(B@v));return dict(n=n,contrast=c,beta2=[z[i].real,z[i].imag],target=t,error=abs(z[i]-t)/abs(t),overlap=float(abs(F[:,i].conj()@r)),tracking=float(score[i]),residual=res),F[:,i]
if __name__=='__main__':
 out=[]
 for c in (None,1.25):
  for n in (32,48):
   r,_=check(n,c);out.append(r);print(r,flush=True)
 prev=None
 for c in (1.25,1.30,1.35):
  r,prev=check(32,c,prev);out.append(r);print(r,flush=True)
 Path(__file__).with_name('certification_results.json').write_text(json.dumps(out,indent=2))
