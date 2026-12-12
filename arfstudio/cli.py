"""Non-interactive computation and JSON export."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .physics import Design,geometry,optical_screen,transport_response
from .scenarios import sample_scenario,CORRELATIONS
from .data import report


def main(argv=None):
    p=argparse.ArgumentParser(description="ARF Multiphysics Studio numerical analysis")
    p.add_argument('--diameter',type=float,default=100)
    p.add_argument('--wall',type=float,default=.82)
    p.add_argument('--gap',type=float,default=8)
    p.add_argument('--length',type=float,default=5.2)
    p.add_argument('--pressure',type=float,default=2)
    p.add_argument('--wavelength',type=float,default=3.3)
    p.add_argument('--transport',action='store_true')
    p.add_argument('--scenario',choices=list(CORRELATIONS))
    p.add_argument('--draws',type=int,default=500)
    p.add_argument('--seed',type=int,default=31001)
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args(argv)
    design=Design(a.diameter,a.wall,a.gap,25,a.length,a.pressure,a.wavelength)
    structure=geometry(design)
    screen=optical_screen(design)
    transport=None
    if a.transport:
        transport=transport_response(200,.01,a.length,a.diameter*5e-7,a.pressure)
    scenario=None
    if a.scenario:
        scenario=sample_scenario(design,a.draws,a.seed,a.scenario)
    payload=report(design,structure,screen,transport,scenario)
    data=json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(data+'\n',encoding='utf-8')
    else:
        print(data)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
