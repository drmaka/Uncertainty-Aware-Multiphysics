import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
import json

def run(n):
 p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)])
 tris=[]
 for j in range(n):
  for i in range(n):
   a=j*(n+1)+i;b=a+1;c=a+n+1;d=c+1;tris.extend([(a,b,d),(a,d,c)])
 edges={}; boundary=set(); I=[];J=[];K=[];M=[]; EI=[];EJ=[];EK=[];EM=[]
 for tri in tris:
  x=p[list(tri)]; A=np.linalg.det(np.c_[np.ones(3),x])/2; G=np.linalg.inv(np.c_[np.ones(3),x])[1:,:].T
  k=A*G@G.T;m=A*(np.ones((3,3))+np.eye(3))/12
  for i,u in enumerate(tri):
   for j,v in enumerate(tri): I.append(u);J.append(v);K.append(k[i,j]);M.append(m[i,j])
  loc=[(0,1),(1,2),(2,0)]; ids=[]; signs=[]
  for i,j in loc:
   u,v=tri[i],tri[j];e=tuple(sorted((u,v)));ids.append(edges.setdefault(e,len(edges)));signs.append(1 if u<v else -1)
   if any(np.allclose(p[list(e),axis],val) for axis in (0,1) for val in (0,1)):boundary.add(ids[-1])
  curls=np.array([2*np.linalg.det(G[[i,j]]) for i,j in loc])*signs
  mass=np.zeros((3,3))
  for l in ([2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]):
   W=np.array([l[i]*G[j]-l[j]*G[i] for i,j in loc])*np.array(signs)[:,None];mass+=A/3*W@W.T
  for i,u in enumerate(ids):
   for j,v in enumerate(ids):EI.append(u);EJ.append(v);EK.append(A*curls[i]*curls[j]);EM.append(mass[i,j])
 def mat(v,i,j,s):return coo_matrix((v,(i,j)),shape=(s,s)).tocsr()
 f=np.flatnonzero(np.all((p>0)&(p<1),axis=1)); k=mat(K,I,J,len(p))[f][:,f];m=mat(M,I,J,len(p))[f][:,f];scalar=eigsh(k,k=1,M=m,sigma=0,which='LM',return_eigenvectors=False)[0]
 f=np.array(sorted(set(range(len(edges)))-boundary));k=mat(EK,EI,EJ,len(edges))[f][:,f];m=mat(EM,EI,EJ,len(edges))[f][:,f]
 vals=eigh(k.toarray(),m.toarray(),eigvals_only=True); positive=vals[vals>1e-6]; zero=int(np.sum(abs(vals)<=1e-6));return dict(n=n,scalar=float(scalar),scalar_error=float(abs(scalar/(2*np.pi**2)-1)),edge=float(positive[0]),edge_error=float(abs(positive[0]/np.pi**2-1)),zero=zero,expected_zero=(n-1)**2,negative=int(np.sum(vals< -1e-6)),edge_second=float(positive[1]))
if __name__=='__main__':
 r=[run(n) for n in (4,8,12)];print(json.dumps(r,indent=2));assert all(x['zero']==x['expected_zero'] and x['negative']==0 for x in r);assert r[-1]['edge_error']<.02 and r[-1]['scalar_error']<.03
