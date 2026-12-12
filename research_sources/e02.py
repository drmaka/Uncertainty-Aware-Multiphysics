import numpy as np,json
from scipy.special import jv,jvp,yv,yvp,hankel1,h1vp
from scipy.optimize import root
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigs
k=2*np.pi/3.3;a=50;b=50.82;n=1.4116062
# TE0: E_phi solves order-one Bessel equation; E_phi and derivative continuous (mu constant).
def det(z):
 q=np.sqrt(k*k-z+0j);p=np.sqrt((k*n)**2-z+0j)
 M=np.array([[jv(1,q*a),-jv(1,p*a),-yv(1,p*a),0],[q*jvp(1,q*a),-p*jvp(1,p*a),-p*yvp(1,p*a),0],[0,jv(1,p*b),yv(1,p*b),-hankel1(1,q*b)],[0,p*jvp(1,p*b),p*yvp(1,p*b),-q*h1vp(1,q*b)]],complex)
 return np.linalg.det(M)
def fun(x):
 d=det(complex(*x));return [d.real,d.imag]
r=root(fun,[k*k-(3.8317/a)**2,-1e-6],tol=1e-11);z=complex(*r.x); print(r.success,z,abs(det(z)),flush=True)
rows=[]
for h in [.2,.1,.05]:
 for sig in ([2,3,4] if h==.05 else [3]):
  R0=b+15; end=R0+30
  x=np.concatenate([np.linspace(l,u,int(np.ceil((u-l)/step))+1)[:-1] for l,u,step in [(0,a,h),(a,b,h/4),(b,R0,h),(R0,end,h)]]+[np.array([end])]);N=len(x);A=lil_matrix((N,N),dtype=complex);B=A.copy()
  for i in range(N-1):
   d=x[i+1]-x[i]; rr=(x[i]+x[i+1])/2;s=1+1j*sig*(rr>=R0);R=rr+1j*sig*max(rr-R0,0);m=d/6*np.array([[2,1],[1,2]]); eps=n*n if a<rr<b else 1
   A[i:i+2,i:i+2]+= -R/s/d*np.array([[1,-1],[-1,1]])+(k*k*eps*R*s-s/R)*m;B[i:i+2,i:i+2]+=R*s*m
  A=A[1:-1,1:-1].tocsc();B=B[1:-1,1:-1].tocsc();from scipy.sparse.linalg import splu,LinearOperator
  lu=splu(A-z*B);op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex);v,w=eigs(op,k=1,which='LM',tol=1e-10); zz=z+1/v[0];beta=np.sqrt(zz);ref=np.sqrt(z); row=dict(h=h,sigma=sig,dof=N-2,neff=[float((beta/k).real),float((beta/k).imag)],loss_error=float(abs(beta.imag/ref.imag-1)),residual=float(np.linalg.norm(A@w[:,0]-zz*(B@w[:,0]))/np.linalg.norm(A@w[:,0])));rows.append(row);print(row,flush=True)
json.dump(dict(reference_beta2=[z.real,z.imag],reference_residual=abs(det(z)),root_success=bool(r.success),rows=rows),open('/mnt/data/e02.json','w'),indent=2)
