import inspect,json
from pathlib import Path
from hcfs import hcfs_modes as h
P=Path(__file__).parent; src=inspect.getsource(h.run)
for sigma in (2,3,4):
 s=src.replace('1+3j',f'1+{sigma}j').replace("P/'exploratory_modes.npz'",f"Path({str(P/f'c02_sigma{sigma}.npz')!r})")
 exec(s,h.__dict__)
 r=h.run(P/'hcfs/refined_16.npz');r['sigma']=sigma
 (P/f'c02_sigma{sigma}.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
