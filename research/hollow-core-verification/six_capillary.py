"""Exploratory mixed edge/nodal Maxwell FEM on polygon mesh; not certified."""
import numpy as np,json
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs,splu,LinearOperator
from pathlib import Path
P=Path(__file__).parent

def run(file,sigma=3.):
 z=np.load(file);p=z['points'];t=z['triangles'];tags=z['tags'];loc=np.array([[0,1],[1,2],[2,0]]);raw=t[:,loc];e,inv,count=np.unique(np.sort(raw,axis=2).reshape(-1,2),axis=0,return_inverse=True,return_counts=True);ne=len(e);ids=np.c_[inv.reshape(-1,3),ne+t];sg=np.where(raw[:,:,0]<raw[:,:,1],1,-1);x=p[t];M=np.concatenate((np.ones((len(t),3,1)),x),axis=2);G=np.linalg.inv(M)[:,1:,:].transpose(0,2,1);area=np.linalg.det(M)/2;C=2*np.linalg.det(G[:,loc])*sg;k=2*np.pi/3.3;eps=np.where(tags==1,1.4116062039032846**2,1);aa=np.zeros((len(t),6,6),complex);bb=aa.copy()
 for l in np.eye(3)*.5+1/6:
  X=np.einsum('i,tij->tj',l,x);r=np.linalg.norm(X,axis=1);u=X/np.maximum(r[:,None],1e-12);v=np.c_[-u[:,1],u[:,0]];sr=np.where(tags==3,1+1j*sigma,1);st=np.where(tags==3,1+1j*sigma*(r-165.6)/np.maximum(r,1e-12),1);J=sr*st;T=(st/sr)[:,None,None]*u[:,:,None]*u[:,None,:]+(sr/st)[:,None,None]*v[:,:,None]*v[:,None,:];W=(l[loc[:,0]][None,:,None]*G[:,loc[:,1]]-l[loc[:,1]][None,:,None]*G[:,loc[:,0]])*sg[:,:,None];q=area[:,None,None]/3;WT=W@T;GT=G@T
  aa[:,:3,:3]+=q*(C[:,:,None]*C[:,None,:]/J[:,None,None]-k*k*eps[:,None,None]*(WT@W.transpose(0,2,1)));bb[:,:3,:3]-=q*(WT@W.transpose(0,2,1));bb[:,:3,3:]+=q*(WT@G.transpose(0,2,1));aa[:,3:,:3]-=q*(GT@W.transpose(0,2,1));aa[:,3:,3:]+=q*(GT@G.transpose(0,2,1)-k*k*(eps*J)[:,None,None]*np.outer(l,l))
 N=ne+len(p);rr=np.broadcast_to(ids[:,:,None],aa.shape).ravel();cc=np.broadcast_to(ids[:,None,:],aa.shape).ravel();A=coo_matrix((aa.ravel(),(rr,cc)),shape=(N,N)).tocsc();B=coo_matrix((bb.ravel(),(rr,cc)),shape=(N,N)).tocsc();bd=np.flatnonzero(count==1);f=np.setdiff1d(np.arange(N),np.r_[bd,ne+np.unique(e[bd])]);A=A[f][:,f];B=B[f][:,f];shift=k*k-(2.4048255577/50)**2;lu=splu(A-shift*B);op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex);w,V=eigs(op,k=12,which='LM',v0=np.random.default_rng(42).normal(size=len(f)),tol=1e-8);w=shift+1/w;out=[];samples=[]
 for i,b in enumerate(w):
  v=V[:,i];n=np.sqrt(b)/k;res=np.linalg.norm(A@v-b*(B@v))/(np.linalg.norm(A@v)+abs(b)*np.linalg.norm(B@v));full=np.zeros(N,complex);full[f]=v
  beta=np.sqrt(b);nodal=full[ids[:,3:]];grad=1j*beta*np.einsum('ti,tij->tj',nodal,G)
  W=(G[:,loc[:,1]]-G[:,loc[:,0]])*sg[:,:,None]/3
  E=np.einsum('ti,tij->tj',full[ids[:,:3]],W);ez=1j*beta*nodal.mean(axis=1)
  H=np.column_stack([grad[:,1]-1j*beta*E[:,1],1j*beta*E[:,0]-grad[:,0]])/(1j*k)
  hz=np.einsum('ti,ti->t',full[ids[:,:3]],C)/(1j*k)
  physical=tags!=3;gas=tags==2;core=gas&(np.linalg.norm(x.mean(axis=1),axis=1)<50)
  power=np.real(E[:,0]*H[:,1].conj()-E[:,1]*H[:,0].conj())*area/2
  total=power[physical].sum();intensity=np.sum(abs(E)**2,axis=1)+abs(ez)**2
  from scipy.spatial import cKDTree
  grid=np.linspace(-40,40,41);gx,gy=np.meshgrid(grid,grid);query=np.column_stack([gx.ravel(),gy.ravel()]);query=query[np.linalg.norm(query,axis=1)<40];nearest=cKDTree(x.mean(axis=1)).query(query)[1];sample=np.column_stack([E,ez,H,hz])[nearest].ravel();sample/=np.linalg.norm(sample);samples.append(sample)
  gas_fraction=float(power[gas].sum()/total) if total else None
  core_fraction=float(power[core].sum()/total) if total else None
  ae=float(np.sum(area[physical]*intensity[physical])**2/np.sum(area[physical]*intensity[physical]**2))
  out.append(dict(neff=[n.real,n.imag],residual=float(res),loss_db_m=float(40*np.pi*n.imag/(3.3e-6*np.log(10))),gas_power_fraction=gas_fraction,core_power_fraction=core_fraction,relative_sensitivity_index1_percent=100*gas_fraction/n.real if gas_fraction is not None else None,effective_area_um2=ae,physical_power=float(total)))
 np.savez_compressed(Path('final/results/six_vectors.npz'),beta2=w,vectors=V,free=f);np.savez_compressed(Path('final/results/core_samples.npz'),samples=np.array(samples));return dict(sigma=sigma,mesh=file.name,dofs=len(f),modes=out,certified=False)
if __name__=='__main__':
 import sys
 sys.path.insert(0,str(P.parent/'software/streamlit/research_sources/hcfs'))
 from hcfs_refine import refine,stats
 scale=float(sys.argv[1]);sigma=float(sys.argv[2])
 z=np.load(P.parent/'software/streamlit/sample_meshes/geometry_32.npz')
 p,t,tags=refine(z['points'],z['triangles'],z['tags'],scale,int(sys.argv[3]) if len(sys.argv)>3 else 250000)
 dest=P/'results';dest.mkdir(exist_ok=True)
 mesh=dest/'six_mesh.npz';np.savez_compressed(mesh,points=p,triangles=t,tags=tags)
 result=run(mesh,sigma);result['mesh_stats']=stats(p,t,tags,scale);result['scale']=scale
 result['limitation']='Exploratory polygonal low-order FEM; centroid sensor estimates for index-one gas; no mode certification or convergence claim.'
 (dest/'six_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
