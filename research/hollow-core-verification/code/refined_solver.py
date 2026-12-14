"""Independent library assembly, Nedelec order 2 / quadratic nodal.
Polygonal mesh retained for controlled comparison; not a certified reference.
"""
import sys, pathlib, json, numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import splu, LinearOperator, eigs
from skfem import MeshTri, Basis, ElementTriN2, ElementTriP2, BilinearForm, asm
from skfem.helpers import curl, grad, dot
root=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'research/hollow-core-verification'))
from local_refine import refine,stats
scale,sigma=map(float,sys.argv[1:3])
out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
z=np.load(root/'sample_meshes/geometry_32.npz')
p,t,tags=refine(z['points'],z['triangles'],z['tags'],scale,250000)
cent=p[t].mean(axis=1); wall=(tags==1)&(np.linalg.norm(cent,axis=1)<134)
lengths=np.linalg.norm(p[t[:,[0,1,2]]]-p[t[:,[1,2,0]]],axis=2)
wall_max=float(lengths[wall].max()); print('Wall maximum edge:',wall_max,flush=True)
m=MeshTri(p.T,t.T)
e=Basis(m,ElementTriN2(),intorder=6);u=Basis(m,ElementTriP2(),intorder=6)
k=2*np.pi/3.3
def coeff(w):
 x=w.x;r=np.sqrt(x[0]**2+x[1]**2);r0=np.maximum(r,1e-12)
 d=np.maximum(r-165.6,0);sr=1+1j*sigma*3*(d/3.3)**2
 st=1+1j*sigma*d*(d/3.3)**2/r0
 eps=np.where(tags[:,None]==1,1.4116062039032846**2,1.)
 return x[0]/r0,x[1]/r0,sr,st,eps
def metric(v,w):
 x,y,sr,st,eps=coeff(w);vr=x*v[0]+y*v[1];vt=-y*v[0]+x*v[1]
 return np.array([x*vr*st/sr-y*vt*sr/st,y*vr*st/sr+x*vt*sr/st])
@BilinearForm(dtype=complex)
def ae(a,b,w):
 _,_,sr,st,eps=coeff(w)
 return curl(a)*curl(b)/(sr*st)-k*k*eps*dot(metric(a,w),b)
@BilinearForm(dtype=complex)
def mass(a,b,w):return -dot(metric(a,w),b)
@BilinearForm(dtype=complex)
def eu(a,b,w):return dot(metric(grad(a),w),b)
@BilinearForm(dtype=complex)
def ue(a,b,w):return -dot(metric(a,w),grad(b))
@BilinearForm(dtype=complex)
def au(a,b,w):
 _,_,sr,st,eps=coeff(w)
 return dot(metric(grad(a),w),grad(b))-k*k*eps*sr*st*a*b
A=bmat([[asm(ae,e),None],[asm(ue,e,u),asm(au,u)]],format='csc')
# Explicit zero lower blocks retain dimensions.
from scipy.sparse import csc_matrix
B=bmat([[asm(mass,e),asm(eu,u,e)],[csc_matrix((u.N,e.N)),csc_matrix((u.N,u.N))]],format='csc')
free=np.r_[e.complement_dofs(e.get_dofs()),e.N+u.complement_dofs(u.get_dofs())]
A=A[free][:,free];B=B[free][:,free]
shift=k*k-(2.4048255577/50)**2
lu=splu(A-shift*B)
op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex)
w,V=eigs(op,k=6,which='LM',tol=1e-9,v0=np.random.default_rng(42).normal(size=len(free)))
w=shift+1/w
modes=[]
for b,v in zip(w,V.T):
 n=np.sqrt(b)/k;av=A@v;bv=B@v
 modes.append(dict(neff=[float(n.real),float(n.imag)],loss_db_m=float(40*np.pi*n.imag/(3.3e-6*np.log(10))),residual=float(np.linalg.norm(av-b*bv)/(np.linalg.norm(av)+abs(b)*np.linalg.norm(bv)))))
np.savez_compressed(out/'fields.npz',points=p,triangles=t,tags=tags,free=free,beta2=w,vectors=V)
result=dict(scale=scale,sigma=sigma,dofs=len(free),mesh=stats(p,t,tags,scale),wall_max_edge=wall_max,wall_target=.82/scale,wall_target_met=bool(wall_max<=.82/scale),modes=modes,certified=False,limitation='Independent library assembly on existing polygonal mesh; physical matching, wall resolution and flux certification pending.')
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
