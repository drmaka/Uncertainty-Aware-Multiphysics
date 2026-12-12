import numpy as np,json
from scipy.special import jv,jvp,yv,yvp,hankel1,h1vp
from scipy.optimize import root
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs,splu,LinearOperator
k=2*np.pi/3.3;a=50.;b=50.82;n=1.4116062
# u=r Hphi; continuity u and u'/epsilon. Weak form weight 1/(epsilon*r).
def matrix(z):
 q=np.sqrt(k*k-z+0j);p=np.sqrt((k*n)**2-z+0j)
 return np.array([[jv(1,q*a),-jv(1,p*a),-yv(1,p*a),0],[q*jv(0,q*a),-p*jv(0,p*a)/n**2,-p*yv(0,p*a)/n**2,0],[0,jv(1,p*b),yv(1,p*b),-hankel1(1,q*b)],[0,p*jv(0,p*b)/n**2,p*yv(0,p*b)/n**2,-q*hankel1(0,q*b)]],complex)
def fun(x):
 d=np.linalg.det(matrix(complex(*x)));return [d.real,d.imag]
r=root(fun,[k*k-(3.8317/a)**2,1e-6],tol=1e-11);z=complex(*r.x);assert r.success and abs(np.linalg.det(matrix(z)))<1e-9
_,_,vh=np.linalg.svd(matrix(z));c=vh[-1].conj();q=np.sqrt(k*k-z);p=np.sqrt((k*n)**2-z)
def run(h,sig,buf=15,thick=30):
 R0=b+buf;end=R0+thick
 x=np.concatenate([np.linspace(l,u,int(np.ceil((u-l)/step))+1)[:-1] for l,u,step in [(0,a,h),(a,b,h/4),(b,R0,h),(R0,end,h)]]+[np.array([end])]);N=len(x);ii=[];jj=[];av=[];bv=[]
 for i in range(N-1):
  d=x[i+1]-x[i];rr=(x[i]+x[i+1])/2;s=1+1j*sig*(rr>=R0);R=rr+1j*sig*max(rr-R0,0);eps=n*n if a<rr<b else 1.;m=d/6*np.array([[2,1],[1,2]]);A=-np.array([[1,-1],[-1,1]])/(eps*R*s*d)+k*k*s/R*m;B=s/(eps*R)*m
  for l in range(2):
   for j in range(2):ii.append(i+l);jj.append(i+j);av.append(A[l,j]);bv.append(B[l,j])
 A=coo_matrix((av,(ii,jj)),shape=(N,N)).tocsc()[1:-1,1:-1];B=coo_matrix((bv,(ii,jj)),shape=(N,N)).tocsc()[1:-1,1:-1];lu=splu(A-z*B);op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex);v,w=eigs(op,k=1,which='LM',tol=1e-11,v0=np.ones(N-2));zz=z+1/v[0];beta=np.sqrt(zz);ref=np.sqrt(z);u=np.r_[0,w[:,0],0];mask=(x>0)&(x<=b);xx=x[mask];exact=xx*np.where(xx<=a,c[0]*jv(1,q*xx),c[1]*jv(1,p*xx)+c[2]*yv(1,p*xx));f=u[mask];weight=np.gradient(xx)/xx;overlap=abs(np.sum(weight*exact.conj()*f))/np.sqrt(np.sum(weight*abs(exact)**2)*np.sum(weight*abs(f)**2));return dict(h=h,sigma=sig,buffer=buf,thickness=thick,dof=N-2,neff=[float((beta/k).real),float((beta/k).imag)],loss_error=float(abs(beta.imag/ref.imag-1)),overlap=float(overlap),residual=float(np.linalg.norm(A@w[:,0]-zz*(B@w[:,0]))/np.linalg.norm(A@w[:,0])))
rows=[run(h,3) for h in [.2,.1,.05]]+[run(.05,s) for s in [2,4]]+[run(.05,3,20,30),run(.05,3,15,40)]
out=dict(reference_beta2=[z.real,z.imag],reference_neff=[(np.sqrt(z)/k).real,(np.sqrt(z)/k).imag],reference_residual=abs(np.linalg.det(matrix(z))),rows=rows);print(json.dumps(out,indent=2));json.dump(out,open('results.json','w'),indent=2)
