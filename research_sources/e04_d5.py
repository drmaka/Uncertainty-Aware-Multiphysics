import numpy as np,json
import e04 as e
rows=[]
for N in [0,48,96,192,384]:
 c=np.cos(np.pi/N) if N else 1
 for kind in ['wall_only','both_radii']:
  e.a=50*c if kind=='both_radii' else 50.;e.b=e.a+.82*c
  r=e.solve(1,e.k**2-(2.4048255577/e.a)**2+1e-6j);r.update(N=N,kind=kind,a=e.a,b=e.b);rows.append(r)
base=rows[0]['neff'][1]
for r in rows:r['relative_change']=r['neff'][1]/base-1
print(json.dumps(rows,indent=2))
