import numpy as np,json
from scipy.optimize import root
from scipy.sparse import diags
from scipy.sparse.linalg import eigs,splu,LinearOperator
from pathlib import Path
# even TE hollow slab: core |x|<a, dielectric wall a<x<a+d, exterior air.
a=.5;d=.2;k0=7;eps=2.25
# propagate field and derivative from symmetry plane to wall exterior
def dispersion(z):
 q=np.sqrt(complex(k0*k0-z));p=np.sqrt(complex(k0*k0*eps-z));u=np.cos(q*a);v=-q*np.sin(q*a);U=u*np.cos(p*d)+v*np.sin(p*d)/p;V=-u*p*np.sin(p*d)+v*np.cos(p*d);return V-1j*q*U
for guess in (30+2j,40+2j,20+2j):
 r=root(lambda x:[dispersion(complex(*x)).real,dispersion(complex(*x)).imag],[guess.real,guess.imag]);print(r.success,complex(*r.x),abs(dispersion(complex(*r.x))))
ref=complex(*root(lambda x:[dispersion(complex(*x)).real,dispersion(complex(*x)).imag],[40,2]).x)
def run(h,buffer,pml,sigma):
 x=np.concatenate([np.linspace(l,r,round((r-l)/h)+1)[:-1] for l,r in zip([0,a,a+d,a+d+buffer],[a,a+d,a+d+buffer,a+d+buffer+pml])]+[np.array([a+d+buffer+pml])]);dx=np.diff(x);mid=(x[1:]+x[:-1])/2;s=1+1j*sigma*(mid>a+d+buffer);e=np.where((mid>a)&(mid<a+d),eps,1);m=dx*s/6;v=1/(dx*s);diag=lambda q:np.r_[q,0]+np.r_[0,q];B=diags([m,diag(2*m),m],[-1,0,1],format='csc')[:-1,:-1];w=k0*k0*e*m;A=diags([w+v,diag(2*w-v),w+v],[-1,0,1],format='csc')[:-1,:-1];shift=ref+.1;lu=splu(A-shift*B);op=LinearOperator(A.shape,matvec=lambda u:lu.solve(B@u),dtype=complex);z,V=eigs(op,k=6,which='LM',v0=np.ones(A.shape[0]));z=shift+1/z;i=np.argmin(abs(z-ref));b=z[i];u=V[:,i];return dict(h=h,buffer=buffer,pml=pml,sigma=sigma,dofs=len(u),beta2=[b.real,b.imag],beta=[np.sqrt(b).real,np.sqrt(b).imag],loss_error=abs(np.sqrt(b).imag/np.sqrt(ref).imag-1),residual=np.linalg.norm(A@u-b*(B@u))/(np.linalg.norm(A@u)+abs(b)*np.linalg.norm(B@u)))
if __name__=='__main__':
 out=[run(h,b,p,s) for h,b,p,s in [( .025,.5,1,3),(.0125,.5,1,3),(.00625,.5,1,3),(.00625,.75,1,3),(.00625,.5,1.5,3),(.00625,.5,1,4)]];print(json.dumps(out,indent=2));Path(__file__).with_name('leakage_results.json').write_text(json.dumps(dict(reference=[ref.real,ref.imag],reference_residual=abs(dispersion(ref)),runs=out),indent=2))
