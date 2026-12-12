import numpy as np,json
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from matplotlib.tri import Triangulation
P=Path(__file__).parent
# Common Cartesian sample points inside core; reconstruct transverse edge fields.
x,y=np.meshgrid(np.linspace(-48,48,121),np.linspace(-48,48,121));xy=np.c_[x.ravel(),y.ravel()];xy=xy[np.linalg.norm(xy,axis=1)<48]
def fields(mesh,vec):
 z=np.load(mesh);p=z['points'];t=z['triangles'];loc=np.array([[0,1],[1,2],[2,0]]);raw=t[:,loc];e,inv=np.unique(np.sort(raw,axis=2).reshape(-1,2),axis=0,return_inverse=True);ids=inv.reshape(-1,3);sg=np.where(raw[:,:,0]<raw[:,:,1],1,-1);q=Triangulation(*p.T,t).get_trifinder()(*xy.T);assert np.all(q>=0);X=p[t[q]];M=np.concatenate((np.ones((len(q),3,1)),X),axis=2);I=np.linalg.inv(M);G=I[:,1:,:].transpose(0,2,1);l=np.einsum('ti,tij->tj',np.c_[np.ones(len(q)),xy],I);W=(l[:,loc[:,0],None]*G[:,loc[:,1]]-l[:,loc[:,1],None]*G[:,loc[:,0]])*sg[q,:,None];v=np.load(vec);f=np.zeros((len(e)+len(p),v['vectors'].shape[1]),complex);f[v['free']]=v['vectors'];F=np.einsum('tei,tej->tij',W,f[ids[q]]).reshape(-1,f.shape[1]);F/=np.linalg.norm(F,axis=0);return F,np.sqrt(v['beta2'])/(2*np.pi/3.3)
base,n=fields(P/'hcfs/refined_16.npz',P/'c02_sigma3.npz');out=[]
for name,mesh,vec in [('sigma2','refined_16','c02_sigma2'),('sigma4','refined_16','c02_sigma4'),('coarse','geometry_32','task1_sensor_vectors'),('fine','refined_8','task1_refined_8_vectors')]:
 F,m=fields(P/f'hcfs/{mesh}.npz',P/f'{vec}.npz');O=abs(base.conj().T@F)**2;i,j=linear_sum_assignment(-O);out.append(dict(case=name,overlap_matrix=O.tolist(),matches=[dict(base=int(a),other=int(b),overlap=float(O[a,b]),relative_leakage_change=float(abs(m[b].imag-n[a].imag)/abs(n[a].imag))) for a,b in zip(i,j)]))
(P/'c02_tracking.json').write_text(json.dumps(dict(samples=len(xy),cases=out),indent=2));print(json.dumps([dict(case=o['case'],matches=o['matches']) for o in out],indent=2))
