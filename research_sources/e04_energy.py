import numpy as np,json
from scipy.special import jv,jvp,yv,yvp,hankel1,h1vp
from scipy.optimize import root
from scipy.integrate import quad
k=2*np.pi/3.3;a=50.;b=50.82;n=1.4116062
# exp(i beta z+i phi-i omega t), impedance-scaled H

def fields(r,z,eps,f,df,A,B):
 beta=np.sqrt(z);q2=k*k*eps-z;q=np.sqrt(q2+0j);F=f(1,q*r);D=q*df(1,q*r)
 E=A*F;H=B*F;Ep=A*D;Hp=B*D
 return np.array([1j*beta*Ep/q2-k*H/(r*q2),-beta*E/(r*q2)-1j*k*Hp/q2,E,1j*beta*Hp/q2+k*eps*E/(r*q2),-beta*H/(r*q2)+1j*k*eps*Ep/q2,H])
def basis(r,z,region):
 eps,fs= [(1,[(jv,jvp)]),(n*n,[(jv,jvp),(yv,yvp)]),(1,[(hankel1,h1vp)])][region]
 return np.column_stack([fields(r,z,eps,f,d,A,B) for f,d in fs for A,B in [(1,0),(0,1)]])
def matrix(z):
 ix=[2,5,1,4];M=np.zeros((8,8),complex);M[:4,:2]=basis(a,z,0)[ix];M[:4,2:6]=-basis(a,z,1)[ix];M[4:,2:6]=basis(b,z,1)[ix];M[4:,6:]=-basis(b,z,2)[ix];return M
def scaled(z):
 M=matrix(z);c=np.linalg.norm(M,axis=0);return M/c,c
def fun(x):
 d=np.linalg.det(scaled(complex(*x))[0]);return [d.real,d.imag]
r=root(fun,[k*k-(2.4048255577/a)**2,1e-6],tol=1e-11);z=complex(*r.x);M,c=scaled(z);_,s,vh=np.linalg.svd(M);v=vh[-1].conj()/c

def F(r,i):return basis(r,z,i)@v[[slice(0,2),slice(2,6),slice(6,8)][i]]
def sz(r,i):
 er,ep,ez,hr,hp,hz=F(r,i);return np.pi*r*np.real(er*hp.conjugate()-ep*hr.conjugate())
def sr(r,i):
 er,ep,ez,hr,hp,hz=F(r,i);return np.pi*r*np.real(ep*hz.conjugate()-ez*hp.conjugate())
rows=[]
for R in [55,65,80]:
 for tol in [1e-7,1e-10]:
  P=sum(quad(lambda x:sz(x,i),l,u,epsabs=tol,epsrel=tol)[0] for i,(l,u) in enumerate([(1e-9,a),(a,b),(b,R)]));Q=sr(R,2);expected=2*np.sqrt(z).imag*P;rows.append(dict(R=R,tol=tol,P=P,Q=Q,expected=expected,error=abs(Q-expected)/abs(expected)))
out=dict(success=bool(r.success),neff=[(np.sqrt(z)/k).real,(np.sqrt(z)/k).imag],singular_ratio=s[-1]/s[0],interface_residual=float(np.linalg.norm(matrix(z)@v)/np.linalg.norm(matrix(z)*v)),rows=rows);print(json.dumps(out,indent=2));json.dump(out,open('/mnt/data/e04_energy.json','w'),indent=2)
