import inspect,json,time
from pathlib import Path
from hcfs import hcfs_modes as h
base=inspect.getsource(h.run).replace('r-165.6','r-65.82').replace('shift=k*k*.999','shift=k*k*.99936+1e-7j').replace("np.savez_compressed(P/'exploratory_modes.npz',beta2=w,vectors=V,free=f);",'')
rows=[]
for sigma in [2,3,4,6]:
 exec(base.replace('1+3j',f'1+{sigma}j'),h.__dict__)
 start=time.perf_counter(); out=h.run(Path(__file__).parent/'e04_mesh_96.npz');out.update(sigma=sigma,seconds=time.perf_counter()-start);rows.append(out)
Path(__file__).with_name('e04_d2.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows))
