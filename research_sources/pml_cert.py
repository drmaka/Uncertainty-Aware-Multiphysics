import numpy as np,json
from pathlib import Path
s=Path(__file__).with_name('vector_gates.py').read_text().split('if __name__')[0];s=s[:s.index(' order=np.argsort')]+ ' return p,tris,edges,ne,f,A,B,vals,V\n';exec(s)
def run(n):
 L=1+.5j;k=np.pi/L;t=49-2*k*k
 def stretch(x,y):return 1+1j*(x<.25 or x>.75),1+1j*(y<.25 or y>.75)
 def coord(x):return x+1j*(min(x,.25)+max(x-.75,0))
 p,tris,edges,ne,f,A,B,z,V=solve(n,lambda x,y:1,stretch,t);U=np.zeros((ne+len(p),len(z)),complex);U[f]=V;F=[];R=[]
 for tri in tris:
  x=p[list(tri)];G=np.linalg.inv(np.c_[np.ones(3),x])[1:,:].T;loc=[(0,1),(1,2),(2,0)];ids=[edges[tuple(sorted((tri[i],tri[j])))] for i,j in loc];sg=np.array([1 if tri[i]<tri[j] else -1 for i,j in loc])
  for l in ([2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]):
   X,Y=np.array(l)@x;sx,sy=stretch(X,Y);X,Y=coord(X),coord(Y);W=np.array([l[i]*G[j]-l[j]*G[i] for i,j in loc])*sg[:,None];et=W.T@U[ids];ez=1j*np.sqrt(z)*(np.array(l)@U[ne+np.array(tri)]);F.append(np.vstack([et,ez]));R.append([-t/(2*k*k)*k*np.cos(k*X)*np.sin(k*Y)*sx,-t/(2*k*k)*k*np.sin(k*X)*np.cos(k*Y)*sy,1j*np.sqrt(t)*np.sin(k*X)*np.sin(k*Y)])
 F=np.array(F).reshape(-1,len(z));r=np.array(R).ravel();F/=np.linalg.norm(F,axis=0);r/=np.linalg.norm(r);scores=abs(F.conj().T@r);i=np.argmax(scores);v=V[:,i];b=z[i];return dict(n=n,beta2=[b.real,b.imag],target=[t.real,t.imag],error=abs(b-t)/abs(t),real_error=abs(b.real-t.real)/abs(t.real),imag_error=abs(b.imag-t.imag)/abs(t.imag),overlap=float(scores[i]),residual=np.linalg.norm(A@v-b*(B@v))/(np.linalg.norm(A@v)+abs(b)*np.linalg.norm(B@v)))
if __name__=='__main__':
 out=[]
 for n in (32,48):
  out.append(run(n));print(out[-1],flush=True)
 Path(__file__).with_name('pml_cert_results.json').write_text(json.dumps(out,indent=2))
