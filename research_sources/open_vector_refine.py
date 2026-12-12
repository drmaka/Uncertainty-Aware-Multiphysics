import numpy as np,json
from pathlib import Path
from scipy.optimize import root
s=Path(__file__).with_name('vector_gates.py').read_text().split('if __name__')[0]
s=s.replace('target=30, tm=False','target=30, tm=False, ny=8').replace('p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)])','L=2.2; p=np.array([(x,j/ny) for j in range(ny+1) for x in np.linspace(-L,L,n+1)])').replace('for j in range(n):','for j in range(ny):').replace('for axis in (0,1) for v in (0,1)','for axis in (0,1) for v in ((-L,L) if axis==0 else (0,1))').replace('np.all((p[i]>0)&(p[i]<1))','abs(p[i,0])<L and 0<p[i,1]<1')
s=s[:s.index(' order=np.argsort')]+ ' return p,tris,edges,ne,f,A,B,vals,V\n';exec(s)
def dispersion(z):
 q=np.sqrt(complex(49-z));p=np.sqrt(complex(49*2.25-z));u=np.cos(q*.5);v=-q*np.sin(q*.5);U=u*np.cos(p*.2)+v*np.sin(p*.2)/p;V=-u*p*np.sin(p*.2)+v*np.cos(p*.2);return V-1j*q*U
r=root(lambda x:[dispersion(complex(*x)).real,dispersion(complex(*x)).imag],[40,2]);assert r.success;ref=complex(*r.x)
def field(x):
 x=abs(x);q=np.sqrt(49-ref);p=np.sqrt(49*2.25-ref);u=np.cos(q*.5);v=-q*np.sin(q*.5)
 if x<=.5:return np.cos(q*x)
 if x<=.7:return u*np.cos(p*(x-.5))+v*np.sin(p*(x-.5))/p
 U=u*np.cos(p*.2)+v*np.sin(p*.2)/p;return U*np.exp(1j*q*(x-.7+3j*max(x-1.2,0)))
def run(n,ny):
 p,tris,edges,ne,f,A,B,z,V=solve(n,lambda x,y:2.25 if .5<abs(x)<.7 else 1,lambda x,y:(1+3j*(abs(x)>1.2),1),ref,ny=ny);U=np.zeros((ne+len(p),len(z)),complex);U[f]=V;F=[];R=[]
 for tri in tris:
  x=p[list(tri)];G=np.linalg.inv(np.c_[np.ones(3),x])[1:,:].T;loc=[(0,1),(1,2),(2,0)];ids=[edges[tuple(sorted((tri[i],tri[j])))] for i,j in loc];sg=np.array([1 if tri[i]<tri[j] else -1 for i,j in loc]);l=np.ones(3)/3;X,Y=l@x;W=np.array([l[i]*G[j]-l[j]*G[i] for i,j in loc])*sg[:,None];F.append(np.vstack([W.T@U[ids],1j*np.sqrt(z)*(l@U[ne+np.array(tri)])]));R.append([0,field(X),0])
 F=np.array(F).reshape(-1,len(z));r=np.array(R).ravel();F/=np.linalg.norm(F,axis=0);r/=np.linalg.norm(r);scores=abs(F.conj().T@r);i=np.argmax(scores);b=z[i];v=V[:,i];return dict(n=n,ny=ny,dofs=len(f),beta2=[b.real,b.imag],overlap=float(scores[i]),loss_error=abs(np.sqrt(b).imag/np.sqrt(ref).imag-1),residual=np.linalg.norm(A@v-b*(B@v))/(np.linalg.norm(A@v)+abs(b)*np.linalg.norm(B@v)))
if __name__=='__main__':
 out=[]
 for n,ny in [(88,8),(176,16),(352,32)]:
  out.append(run(n,ny));print(out[-1],flush=True);Path(__file__).with_name('open_vector_refine.json').write_text(json.dumps(out,indent=2))
