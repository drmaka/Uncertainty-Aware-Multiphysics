import numpy as np
from scipy.special import hankel1,h1vp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import json
# scalar cylindrical Helmholtz, m=1, outgoing exact field; dimensionless q=1
# transformed weak form: (R/s)u'v' + (m²*s/R - R*s)uv
out=[]
for sigma in (2,3,4):
 for n in (100,200,400):
  r=np.linspace(5,25,n+1); A=lil_matrix((n+1,n+1),dtype=complex)
  for i in range(n):
   h=r[i+1]-r[i]; x=(r[i]+r[i+1])/2; s=1+1j*sigma*(x>=15); R=x+1j*sigma*max(x-15,0)
   K=R/s/h*np.array([[1,-1],[-1,1]])+(s/R-R*s)*h/6*np.array([[2,1],[1,2]])
   A[i:i+2,i:i+2]+=K
  u=np.zeros(n+1,complex);u[0]=hankel1(1,5);u[1:-1]=spsolve(A[1:-1,1:-1].tocsc(),-A[1:-1,0].toarray().ravel()*u[0]); mask=r<=15; exact=hankel1(1,r[mask]);err=np.linalg.norm(u[mask]-exact)/np.linalg.norm(exact)
  out.append(dict(sigma=sigma,n=n,relative_field_error=float(err)))
print(json.dumps(out,indent=2));open('/mnt/data/e01_radial.json','w').write(json.dumps(out,indent=2))
