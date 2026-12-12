import argparse,json,os
from pathlib import Path
import numpy as np
from transport import run

def checkpoint(path, fn):
    if path.exists(): return json.loads(path.read_text())
    data=fn(); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2)); tmp.replace(path); return data

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('task',choices=['transport','pml']); ap.add_argument('--out',default='results'); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.task=='transport':
        rows=[checkpoint(out/f'transport_{n}_{dt}.json',lambda:run(n,dt)) for n,dt in [(100,.01),(200,.01),(400,.01),(400,.005),(400,.0025)]]
        summary=[{k:v for k,v in r.items() if k not in ('times','values')} for r in rows]; print(json.dumps(summary,indent=2)); (out/'transport_summary.json').write_text(json.dumps(summary,indent=2))
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        for r in rows: plt.plot(r['times'],r['values'],label=f"{r['n']}, {r['dt']} s")
        plt.xlabel('Time (s)'); plt.ylabel('Normalized pressure-weighted concentration'); plt.legend(); plt.savefig(out/'transport.png',dpi=180); plt.close()
        assert max(r['mass_error'] for r in rows)<1e-9
        for i,j in [(1,2),(3,4)]: assert abs(rows[i]['response']/rows[j]['response']-1)<.02
    else:
        from pml_cases import case
        rows=[checkpoint(out/f'pml_{i}.json',lambda:case(i)) for i in range(3)]; print(json.dumps(rows,indent=2)); assert all(r['loss_error']<=.05 and r['overlap']>=.99 and r['residual']<=1e-9 for r in rows)
if __name__=='__main__': main()
