import numpy as np,json,inspect
from pathlib import Path
from hcfs import hcfs_modes as h
import e04_energy as ref
P=Path(__file__).parent
src=inspect.getsource(h.run).replace('r-165.6','r-65.82').replace('shift=k*k*.999','shift=k*k*.99936+1e-7j')
exec(src,h.__dict__)
file=P/'e04_mesh_96.npz';out=h.run(file)
z=np.load(file);p=z['points'];t=z['triangles'];raw=t[:,[[0,1],[1,2],[2,0]]];edges,inv=np.unique(np.sort(raw,axis=2).reshape(-1,2),axis=0,return_inverse=True);ids=inv.reshape(-1,3);sg=np.where(raw[:,:,0]<raw[:,:,1],1,-1);x=p[t];mask=np.max(np.linalg.norm(x,axis=2),axis=1)<=49.999999; x=x[mask];ids=ids[mask];sg=sg[mask];G=np.linalg.inv(np.concatenate((np.ones((len(x),3,1)),x),axis=2))[:,1:,:].transpose(0,2,1);area=np.linalg.det(np.concatenate((np.ones((len(x),3,1)),x),axis=2))/2
v=np.load(h.P/'exploratory_modes.npz');full=np.zeros((len(edges)+len(p),6),complex);full[v['free']]=v['vectors'];F=[];R=[]
for l in np.eye(3)*.5+1/6:
 X=np.einsum('i,tij->tj',l,x);r=np.linalg.norm(X,axis=1);phi=np.arctan2(X[:,1],X[:,0]);u=X/r[:,None];w=np.c_[-u[:,1],u[:,0]];loc=np.array([[0,1],[1,2],[2,0]]);W=(l[loc[:,0]][None,:,None]*G[:,loc[:,1]]-l[loc[:,1]][None,:,None]*G[:,loc[:,0]])*sg[:,:,None];f=np.einsum('tei,tej->tij',W,full[ids]);a=np.array([ref.F(q,0) for q in r]);plus=(a[:,0,None]*u+a[:,1,None]*w)*np.exp(1j*phi[:,None]);minus=(a[:,0,None]*u-a[:,1,None]*w)*np.exp(-1j*phi[:,None]);weight=np.sqrt(area/3)[:,None,None];F.append((f*weight).reshape(-1,6));R.append((np.stack([plus,minus],axis=-1)*weight).reshape(-1,2))
F=np.concatenate(F);R=np.concatenate(R);Q=np.linalg.qr(R)[0];U=np.linalg.qr(F[:,:2])[0];s=np.linalg.svd(Q.conj().T@U,compute_uv=False);out.update(core_triangles=int(mask.sum()),squared_principal_overlaps=(s*s).tolist(),individual_projection=(np.sum(abs(Q.conj().T@F)**2,axis=0)/np.sum(abs(F)**2,axis=0)).tolist());(P/'e04_overlap.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
