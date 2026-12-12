import numpy as np,json
from pathlib import Path
from scipy.special import j0
exec(Path('c02_track.py').read_text().split('base,n=fields')[0])
A,n=fields(P/'hcfs/refined_16.npz',P/'c02_target_vectors.npz'); B,m=fields(P/'hcfs/refined_8.npz',P/'c02_fine_vectors.npz')
f=j0(2.4048255577*np.linalg.norm(xy,axis=1)/50); J=np.zeros((2*len(f),2)); J[::2,0]=f; J[1::2,1]=f; J=np.linalg.qr(J)[0]
scores=np.sum(abs(J.T@B)**2,axis=0); Q=np.linalg.qr(A[:,:2])[0]; U,s,_=np.linalg.svd(B,full_matrices=False); U=U[:,s>s[0]*1e-10]; O=abs(A[:,:2].conj().T@B)**2; i,j=linear_sum_assignment(-O); idx=np.argsort(scores)[-2:][::-1]; V=np.linalg.qr(B[:,idx])[0]
r=dict(scores=scores.tolist(),span_overlap=(np.linalg.svd(Q.conj().T@U,compute_uv=False)**2).tolist(),pair_overlap=(np.linalg.svd(Q.conj().T@V,compute_uv=False)**2).tolist(),matches=[dict(base=int(a),fine=int(b),overlap=float(O[a,b]),leakage_change=float(abs(m[b].imag-n[a].imag)/abs(n[a].imag))) for a,b in zip(i,j)],matrix=O.tolist()); Path('c02_fine_compare.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
