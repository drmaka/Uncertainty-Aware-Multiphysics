import e04_mesh as m
from pathlib import Path
s=m.src.replace('splu(A-shift*B)','splu(A-shift*B,permc_spec="MMD_AT_PLUS_A")').replace('k=6,which','k=2,which').replace('tol=1e-8','tol=1e-9').replace('return dict(mesh=', 'np.savez_compressed("/mnt/data/task1_combined_vectors.npz",beta2=w,vectors=V,free=f);return dict(mesh=')
exec(s,m.hcfs_modes.__dict__)
import json,time
t=time.monotonic();r=m.hcfs_modes.run(Path('/mnt/data/e04_radial_768.npz'));r['seconds']=time.monotonic()-t;print(json.dumps(r),flush=True)
