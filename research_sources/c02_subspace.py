import numpy as np,json
from pathlib import Path
# Load field reconstruction only, without executing original comparisons.
exec(Path('c02_track.py').read_text().split('base,n=fields')[0])
from scipy.special import j0
f=j0(2.4048255577*np.linalg.norm(xy,axis=1)/50)
J=np.zeros((2*len(f),2));J[::2,0]=f;J[1::2,1]=f;J=np.linalg.qr(J)[0]
F,n=fields(P/'hcfs/refined_16.npz',P/'c02_target_vectors.npz')
Q=np.linalg.qr(F[:,:2])[0];out={}
for name,mesh,vec in [('target','refined_16','c02_target_vectors'),('coarse','geometry_32','task1_sensor_vectors'),('fine','refined_8','task1_refined_8_vectors'),('sigma2','refined_16','c02_sigma2'),('sigma3','refined_16','c02_sigma3'),('sigma4','refined_16','c02_sigma4')]:
 A,m=fields(P/f'hcfs/{mesh}.npz',P/f'{vec}.npz');scores=np.sum(abs(J.T@A)**2,axis=0);idx=np.argsort(scores)[-2:][::-1];B=np.linalg.qr(A[:,idx])[0];U,s,_=np.linalg.svd(A,full_matrices=False);U=U[:,s>s[0]*1e-10];out[name]=dict(indices=idx.tolist(),scores=scores.tolist(),pair_overlap=(np.linalg.svd(Q.conj().T@B,compute_uv=False)**2).tolist(),all_overlap=(np.linalg.svd(Q.conj().T@U,compute_uv=False)**2).tolist(),j0_pair=(np.linalg.svd(J.T@B,compute_uv=False)**2).tolist())
Path('c02_subspace.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
