from hcfs import hcfs_modes as h
import json, shutil
from pathlib import Path
for name in ['geometry_32','refined_16','refined_8']:
    out=h.run(h.P/(name+'.npz')); print(json.dumps(out),flush=True)
    shutil.copy(h.P/'exploratory_modes.npz',Path('task1_'+name+'_vectors.npz'))
