import numpy as np,json
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigs,splu,LinearOperator
# Reuse existing mixed assembly, replacing geometry-specific PML and shift.
from hcfs import hcfs_modes
import inspect
src=inspect.getsource(hcfs_modes.run).replace('def run(file):','def run(file):').replace('r-165.6','r-65.82').replace('shift=k*k*.999','shift=k*k*.99936+1e-7j').replace("np.savez_compressed(P/'exploratory_modes.npz',beta2=w,vectors=V,free=f);",'')
exec(src,hcfs_modes.__dict__)
def mesh(N):
 r=np.r_[np.linspace(0,50,21)[1:],np.linspace(50,50.82,5)[1:],np.linspace(50.82,65.82,7)[1:],np.linspace(65.82,95.82,13)[1:]]; th=np.arange(N)*2*np.pi/N;p=np.vstack(([0,0],np.column_stack(((r[:,None]*np.cos(th)).ravel(),(r[:,None]*np.sin(th)).ravel()))));t=[];tags=[]
 for j,R in enumerate(r):
  tag=1 if 50<R<=50.82 else 3 if R>65.82 else 2
  for i in range(N):
   a=1+j*N+i;b=1+j*N+(i+1)%N
   if j==0:t.append([0,a,b]);tags.append(tag)
   else:t.extend([[a-N,a,b],[a-N,b,b-N]]);tags.extend([tag,tag])
 f=Path('/mnt/data')/f'e04_mesh_{N}.npz';np.savez(f,points=p,triangles=t,tags=tags);return f
if __name__=='__main__':
 out=hcfs_modes.run(mesh(48));print(json.dumps(out,indent=2));Path('/mnt/data/e04_coarse.json').write_text(json.dumps(out,indent=2))
