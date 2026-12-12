"""Exploratory mixed edge/nodal Maxwell FEM on polygon mesh; not certified."""
import numpy as np,json
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs,splu,LinearOperator
from pathlib import Path
P=Path(__file__).parent

def run(file):
 z=np.load(file);p=z['points'];t=z['triangles'];tags=z['tags'];loc=np.array([[0,1],[1,2],[2,0]]);raw=t[:,loc];e,inv,count=np.unique(np.sort(raw,axis=2).reshape(-1,2),axis=0,return_inverse=True,return_counts=True);ne=len(e);ids=np.c_[inv.reshape(-1,3),ne+t];sg=np.where(raw[:,:,0]<raw[:,:,1],1,-1);x=p[t];M=np.concatenate((np.ones((len(t),3,1)),x),axis=2);G=np.linalg.inv(M)[:,1:,:].transpose(0,2,1);area=np.linalg.det(M)/2;C=2*np.linalg.det(G[:,loc])*sg;k=2*np.pi/3.3;eps=np.where(tags==1,1.4116062039032846**2,1);aa=np.zeros((len(t),6,6),complex);bb=aa.copy()
 for l in np.eye(3)*.5+1/6:
  X=np.einsum('i,tij->tj',l,x);r=np.linalg.norm(X,axis=1);u=X/np.maximum(r[:,None],1e-12);v=np.c_[-u[:,1],u[:,0]];sr=np.where(tags==3,1+3j,1);st=np.where(tags==3,1+3j*(r-165.6)/np.maximum(r,1e-12),1);J=sr*st;T=(st/sr)[:,None,None]*u[:,:,None]*u[:,None,:]+(sr/st)[:,None,None]*v[:,:,None]*v[:,None,:];W=(l[loc[:,0]][None,:,None]*G[:,loc[:,1]]-l[loc[:,1]][None,:,None]*G[:,loc[:,0]])*sg[:,:,None];q=area[:,None,None]/3;WT=W@T;GT=G@T
  aa[:,:3,:3]+=q*(C[:,:,None]*C[:,None,:]/J[:,None,None]-k*k*eps[:,None,None]*(WT@W.transpose(0,2,1)));bb[:,:3,:3]-=q*(WT@W.transpose(0,2,1));bb[:,:3,3:]+=q*(WT@G.transpose(0,2,1));aa[:,3:,:3]-=q*(GT@W.transpose(0,2,1));aa[:,3:,3:]+=q*(GT@G.transpose(0,2,1)-k*k*(eps*J)[:,None,None]*np.outer(l,l))
 N=ne+len(p);rr=np.broadcast_to(ids[:,:,None],aa.shape).ravel();cc=np.broadcast_to(ids[:,None,:],aa.shape).ravel();A=coo_matrix((aa.ravel(),(rr,cc)),shape=(N,N)).tocsc();B=coo_matrix((bb.ravel(),(rr,cc)),shape=(N,N)).tocsc();bd=np.flatnonzero(count==1);f=np.setdiff1d(np.arange(N),np.r_[bd,ne+np.unique(e[bd])]);A=A[f][:,f];B=B[f][:,f];shift=k*k*.999;lu=splu(A-shift*B);op=LinearOperator(A.shape,matvec=lambda v:lu.solve(B@v),dtype=complex);w,V=eigs(op,k=6,which='LM',v0=np.random.default_rng(42).normal(size=len(f)),tol=1e-8);w=shift+1/w;out=[]
 for i,b in enumerate(w):
  v=V[:,i];n=np.sqrt(b)/k;res=np.linalg.norm(A@v-b*(B@v))/(np.linalg.norm(A@v)+abs(b)*np.linalg.norm(B@v));out.append(dict(neff=[n.real,n.imag],residual=float(res)))
 np.savez_compressed(P/'exploratory_modes.npz',beta2=w,vectors=V,free=f);return dict(mesh=file.name,dofs=len(f),modes=out,certified=False)
if __name__=='__main__':
 out=run(P/'geometry_32.npz');print(json.dumps(out,indent=2));(P/'mode_results.json').write_text(json.dumps(out,indent=2))
