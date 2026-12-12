import inspect,json
from pathlib import Path
from hcfs import hcfs_modes as h
P=Path(__file__).parent
src=inspect.getsource(h.run).replace('shift=k*k*.999','shift=k*k*(1-(2.4048255577/(50*k))**2)').replace('k=6,which','k=12,which').replace("P/'exploratory_modes.npz'","Path('/mnt/data/c02_fine_vectors.npz')")
exec(src,h.__dict__)
r=h.run(P/'hcfs/refined_8.npz');(P/'c02_fine.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
