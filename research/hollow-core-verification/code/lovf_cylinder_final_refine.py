"""Exploratory circular annulus mixed edge/nodal FEM; polygonal geometry."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu,eigs,LinearOperator
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).parent/'hcfs'))
import e04_reference as ref

def run(N, onset=60., thickness=10., sigma=3., dr=.25):
 k=ref.k;a=ref.a;b=ref.b
 radii=np.r_[np.linspace(0,a,N//4+1)[1:],np.linspace(a,b,max(4,N//32)+1)[1:],np.linspace(b,onset,int(np.ceil((onset-b)/dr))+1)[1:],np.linspace(onset,onset+thickness,int(np.ceil(thickness/dr))+1)[1:]]
 theta=np.arange(N)*2*np.pi/N
 p=np.vstack(([0,0],np.column_stack((np.repeat(radii,N)*np.tile(np.cos(theta),len(radii)),np.repeat(radii,N)*np.tile(np.sin(theta),len(radii))))))
 t=[]
 for j in range(N):t.append([0,1+j,1+(j+1)%N])
 for i in range(len(radii)-1):
  for j in range(N):
   u=1+i*N+j;v=1+i*N+(j+1)%N
   t.extend([[u,u+N,v+N],[u,v+N,v]])
 t=np.array(t);loc=np.array([[0,1],[1,2],[2,0]]);raw=t[:,loc]
 e,inv,count=np.unique(np.sort(raw,axis=2).reshape(-1,2),axis=0,return_inverse=True,return_counts=True)
 ne=len(e);ids=np.c_[inv.reshape(-1,3),ne+t];sg=np.where(raw[:,:,0]<raw[:,:,1],1,-1)
 x=p[t];M=np.concatenate((np.ones((len(t),3,1)),x),axis=2);G=np.linalg.inv(M)[:,1:,:].transpose(0,2,1);area=np.linalg.det(M)/2
 assert np.all(area>0)
 C=2*np.linalg.det(G[:,loc])*sg
 # material classification by ring index, not centroid radius
 outer=np.max((t-1)//N,axis=1);rr=radii[outer];eps=np.where((rr>a+1e-9)&(rr<=b+1e-9),ref.n**2,1)
 aa=np.zeros((len(t),6,6),complex);bb=aa.copy()
 for l in np.eye(3)*.5+1/6:
  X=np.einsum('i,tij->tj',l,x);r=np.linalg.norm(X,axis=1);u=X/np.maximum(r[:,None],1e-12);v=np.c_[-u[:,1],u[:,0]]
  sr=np.where(rr>onset,1+1j*sigma,1);st=np.where(rr>onset,1+1j*sigma*(r-onset)/np.maximum(r,1e-12),1);J=sr*st
  T=(st/sr)[:,None,None]*u[:,:,None]*u[:,None,:]+(sr/st)[:,None,None]*v[:,:,None]*v[:,None,:]
  W=(l[loc[:,0]][None,:,None]*G[:,loc[:,1]]-l[loc[:,1]][None,:,None]*G[:,loc[:,0]])*sg[:,:,None];q=area[:,None,None]/3;WT=W@T;GT=G@T
  aa[:,:3,:3]+=q*(C[:,:,None]*C[:,None,:]/J[:,None,None]-k*k*eps[:,None,None]*(WT@W.transpose(0,2,1)));bb[:,:3,:3]-=q*(WT@W.transpose(0,2,1));bb[:,:3,3:]+=q*(WT@G.transpose(0,2,1));aa[:,3:,:3]-=q*(GT@W.transpose(0,2,1));aa[:,3:,3:]+=q*(GT@G.transpose(0,2,1)-k*k*(eps*J)[:,None,None]*np.outer(l,l))
 size=ne+len(p);ri=np.broadcast_to(ids[:,:,None],aa.shape).ravel();ci=np.broadcast_to(ids[:,None,:],aa.shape).ravel()
 A=coo_matrix((aa.ravel(),(ri,ci)),shape=(size,size)).tocsc();B=coo_matrix((bb.ravel(),(ri,ci)),shape=(size,size)).tocsc()
 bd=np.flatnonzero(count==1);f=np.setdiff1d(np.arange(size),np.r_[bd,ne+np.unique(e[bd])]);A=A[f][:,f];B=B[f][:,f]
 reference=ref.solve(1,k*k-(2.4048255577/a)**2+1e-6j);z0=complex(*reference['beta2']);shift=z0+1e-5
 lu=splu(A-shift*B);op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex)
 w,V=eigs(op,k=12,which='LM',tol=1e-10,v0=np.random.default_rng(42).normal(size=len(f)));z=shift+1/w
 # Compare transverse electric fields on common core quadrature points.
 from scipy.special import jv,jvp
 Mref=ref.mat(z0,1); scales=np.linalg.norm(Mref,axis=0)
 _,_,vh=np.linalg.svd(Mref/scales)
 coeff=vh[-1].conj()/scales
 X=x.mean(axis=1);r=np.linalg.norm(X,axis=1);phi=np.arctan2(X[:,1],X[:,0]);q2=k*k-z0;q=np.sqrt(q2)
 F=jv(1,q*r);D=q*jvp(1,q*r);beta=np.sqrt(z0)
 u=np.c_[np.cos(phi),np.sin(phi)];v=np.c_[-np.sin(phi),np.cos(phi)]
 er=(1j*beta*coeff[0]*D-k*coeff[1]*F/r)/q2
 ep=(-beta*coeff[0]*F/r-1j*k*coeff[1]*D)/q2
 # m=-1 partner follows reflection of the electric vector.
 Eplus=(er[:,None]*u+ep[:,None]*v)*np.exp(1j*phi[:,None])
 Eminus=(er[:,None]*u-ep[:,None]*v)*np.exp(-1j*phi[:,None])
 core=r<.9*a;weight=np.sqrt(area[core])[:,None]
 R=np.column_stack([(Eplus[core]*weight).ravel(),(Eminus[core]*weight).ravel()])
 Q,_=np.linalg.qr(R)
 W=(G[:,loc[:,1]]-G[:,loc[:,0]])*sg[:,:,None]/3
 fields=[]
 rows=[]
 for j,beta2 in enumerate(z):
  v=V[:,j];res=np.linalg.norm(A@v-beta2*(B@v))/(np.linalg.norm(A@v)+abs(beta2)*np.linalg.norm(B@v))
  full=np.zeros(size,complex);full[f]=v;E=np.einsum('ti,tij->tj',full[ids[:,:3]],W);sample=(E[core]*weight).ravel();sample/=np.linalg.norm(sample);fields.append(sample);overlap=float(np.linalg.norm(Q.conj().T@sample)**2)
  n=np.sqrt(beta2)/k;rows.append(dict(core_subspace_overlap_squared=overlap,neff=[n.real,n.imag],residual=res,relative_loss_error=abs(n.imag/reference['neff'][1]-1)))
 order=np.argsort([-row['core_subspace_overlap_squared'] for row in rows])[:2];U,S,_=np.linalg.svd(np.column_stack([fields[i] for i in order]),full_matrices=False);angles=np.linalg.svd(Q.conj().T@U,compute_uv=False)
 AH=A.conj().T;BH=B.conj().T
 adj=LinearOperator(A.shape,matvec=lambda v:lu.solve(BH@v,trans='H'),dtype=complex)
 wa,Y=eigs(adj,k=12,which='LM',tol=1e-10,v0=np.random.default_rng(43).normal(size=len(f)))
 za=shift.conjugate()+1/wa
 target=np.mean(z[order]);idx=np.argsort(abs(za-target.conjugate()))[:2]
 Xc,_=np.linalg.qr(V[:,order]);Yc,_=np.linalg.qr(Y[:,idx])
 coupling=np.linalg.svd(Yc.conj().T@(B@Xc),compute_uv=False)
 left=[float(np.linalg.norm(AH@Y[:,i]-za[i]*(BH@Y[:,i]))/(np.linalg.norm(AH@Y[:,i])+abs(za[i])*np.linalg.norm(BH@Y[:,i]))) for i in idx]
 return dict(cluster_coupling_singular_values=coupling.tolist(),left_residuals=left,adjoint_cluster_eigenvalues=[[za[i].real,za[i].imag] for i in idx],coefficient_cluster_indicator=float(1/coupling[-1]),onset=onset,thickness=thickness,sigma=sigma,selected=order.tolist(),pair_singular_values=angles.tolist(),pair_sample_singular_values=S.tolist(),N=N,dofs=len(f),triangles=len(t),reference=reference,candidates=rows,certified=False,limitation='Polygonal geometry, exploratory nearest spectrum only; Core transverse E matching only; full-vector and PML convergence pending.')
if __name__=='__main__':
 N=int(sys.argv[1]);out=run(N,*map(float,sys.argv[2:]));print(json.dumps(out,indent=2));Path(f'cylinder_{N}.json').write_text(json.dumps(out,indent=2))
