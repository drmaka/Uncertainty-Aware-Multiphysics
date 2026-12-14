import pathlib,json,numpy as np
from skfem import MeshTri,Basis,ElementTriN2,ElementTriP2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
root=pathlib.Path('evidence');out=pathlib.Path('95v2_output');out.mkdir(exist_ok=True)
# Common physical-domain quadrature samples, excluding PML.
g=np.arange(-165,166,1.0);x,y=np.meshgrid(g,g);q=np.array([x.ravel(),y.ravel()]);q=q[:,np.linalg.norm(q,axis=0)<164]
cases={}
for f in sorted(root.rglob('fields.npz')):
 z=np.load(f);r=json.loads((f.parent/'result.json').read_text())
 m=MeshTri(z['points'].T,z['triangles'].T);e=Basis(m,ElementTriN2(),intorder=6);u=Basis(m,ElementTriP2(),intorder=6)
 # Reconstruct six components at quadrature points, then nearest physical sample.
 k=2*np.pi/3.3;xx=e.global_coordinates();coords=xx.reshape(2,-1).T
 keep=np.linalg.norm(coords,axis=1)<165.6;idx=np.flatnonzero(keep)[cKDTree(coords[keep]).query(q.T)[1]]
 samples=[]
 for b,v in zip(z['beta2'],z['vectors'].T):
  full=np.zeros(e.N+u.N,complex);full[z['free']]=v
  E=e.interpolate(full[:e.N]);U=u.interpolate(full[e.N:]);beta=np.sqrt(b)
  ez=1j*beta*U.value;grad=1j*beta*U.grad
  Hx=(grad[1]-1j*beta*E.value[1])/(1j*k);Hy=(1j*beta*E.value[0]-grad[0])/(1j*k);Hz=E.curl/(1j*k)
  s=np.stack([E.value[0],E.value[1],ez,Hx,Hy,Hz]).reshape(6,-1)[:,idx].ravel()
  samples.append(s/np.linalg.norm(s))
 cases[(r['scale'],r['sigma'])]=(r,np.array(samples))
comparisons=[]
for a,b in [((32,3),(24,3)),((24,3),(16,3)),((24,2),(24,3)),((24,3),(24,4))]:
 ra,sa=cases[a];rb,sb=cases[b];O=abs(sa.conj()@sb.T)**2;i,j=linear_sum_assignment(-O)
 for ii,jj in zip(i,j):
  l=ra['modes'][ii];r=rb['modes'][jj];delta=abs(l['loss_db_m']-r['loss_db_m']);dn=abs(l['neff'][0]-r['neff'][0])
  comparisons.append(dict(a=a,b=b,i=int(ii),j=int(jj),overlap=float(O[ii,jj]),loss_a=l['loss_db_m'],loss_b=r['loss_db_m'],loss_pass=bool(delta<=max(1e-5,.05*abs(l['loss_db_m']))),index_pass=bool(dn<=1e-7),index_delta=dn))
result=dict(comparisons=comparisons,certified=False,limitation='Nearest quadrature full physical domain field samples; no independent flux or curved geometry certification.')
(out/'field_matching.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
