import numpy as np,json
from scipy.special import jv,jvp,yv,yvp,hankel1,h1vp
from scipy.optimize import root
k=2*np.pi/3.3; a=50.; b=50.82; n=1.4116062
# exp(i beta z+i m phi-i omega t), H scaled by vacuum impedance

def mat(z,m):
 beta=np.sqrt(z); M=np.zeros((8,8),complex)
 for row,r,regions in [(0,a,[(1,jv,jvp,0,1),(n*n,jv,jvp,2,-1),(n*n,yv,yvp,4,-1)]),(4,b,[(n*n,jv,jvp,2,1),(n*n,yv,yvp,4,1),(1,hankel1,h1vp,6,-1)])]:
  for eps,f,df,col,sign in regions:
   q2=k*k*eps-z;q=np.sqrt(q2+0j);F=f(m,q*r);D=q*df(m,q*r);c=-beta*m/(r*q2)
   M[row:row+4,col]=sign*np.array([F,0,c*F,1j*k*eps*D/q2]);M[row:row+4,col+1]=sign*np.array([0,F,-1j*k*D/q2,c*F])
 return M

def scaled(z,m):
 M=mat(z,m);M=M/np.linalg.norm(M,axis=0);return M/np.linalg.norm(M,axis=1)[:,None]
def solve(m,guess):
 def fun(x):
  d=np.linalg.det(scaled(complex(*x),m));return [d.real,d.imag]
 r=root(fun,[guess.real,guess.imag],tol=1e-10);z=complex(*r.x);s=np.linalg.svd(scaled(z,m),compute_uv=False);return dict(m=m,success=bool(r.success),beta2=[z.real,z.imag],neff=[(np.sqrt(z)/k).real,(np.sqrt(z)/k).imag],det_residual=float(np.linalg.norm(fun(r.x))),singular_ratio=float(s[-1]/s[0]))
if __name__=='__main__':
 rows=[solve(0,complex(3.619324494544684,4.884164991843891e-6)),solve(0,complex(3.6193240529206827,1.9394633748695637e-5)),solve(1,k*k-(2.4048255577/a)**2+1e-6j)]
 print(json.dumps(rows,indent=2));json.dump(rows,open('/mnt/data/e04_results.json','w'),indent=2)
