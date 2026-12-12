import numpy as np
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import eigsh
# PEC rectangular guide TM modes: longitudinal Ez Dirichlet eigenproblem.
a,b=0.02,0.01
k0=2*np.pi/0.008
exact=np.pi**2*(1/a**2+1/b**2)
for n in (20,40,80):
 m=n//2; hx=a/(n+1); hy=b/(m+1)
 def lap(n,h): return diags([-np.ones(n-1),2*np.ones(n),-np.ones(n-1)],[-1,0,1])/h**2
 A=kron(eye(m),lap(n,hx))+kron(lap(m,hy),eye(n))
 v=eigsh(A,k=1,which='SM',tol=1e-10,return_eigenvectors=False)[0]
 beta=np.sqrt(k0*k0-v); ref=np.sqrt(k0*k0-exact)
 print(n,m, f'kc2={v:.9f} relerr={abs(v/exact-1):.9g} beta={beta:.9f} beta_relerr={abs(beta/ref-1):.9g}')
