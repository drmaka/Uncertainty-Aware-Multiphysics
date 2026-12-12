"""Evidence access, validation and machine-readable report construction."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from . import __version__

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
REGISTER = {
 "scientific_release_gate":"Scientific release gate: outstanding convergence and physical evidence",
 "P01C_mesh_edge_audit":"Verified first-order mesh edge audit; full certification pending",
 "P01D_mapped_quadratic_audit":"Mapped PML and quadratic element conformity checks; electromagnetic convergence pending",
 "gas_benchmark":"Circular-core compressible Poiseuille benchmark",
 "c01_results":"Lossless planar ARROW verification and circular reference",
 "e04_results":"Cylindrical hybrid-mode analytical reference",
 "e04_energy":"Circular reference energy conservation",
 "e04_overlap":"Circular reference field profile overlap",
 "e04_d5":"Circular-wall polygon perturbation check",
 "e04_coarse":"Six-capillary coarse numerical study",
 "c02_fine":"Six-capillary refined targeted modes; not loss-converged",
 "c02_fine_compare":"Cross-mesh mode comparison; uncertified",
 "c02_target":"Targeted six-capillary mode solve",
 "c02_subspace":"Cross-mesh subspace comparison",
 "c02_tracking":"Field-overlap tracking study",
 "c02_sigma2":"PML strength study (2)",
 "c02_sigma3":"PML strength study (3)",
 "c02_sigma4":"PML strength study (4)",
 "c02_target_overlap":"Targeted-mode overlap study",
 "pml_cert_results":"Independent PML benchmark"
}

def load_record(name: str):
    if name not in REGISTER:
        raise ValueError("Unknown evidence record")
    return json.loads((EVIDENCE / f"{name}.json").read_text(encoding="utf-8"))

def inventory():
    rows=[]
    for name,label in REGISTER.items():
        file=EVIDENCE/f"{name}.json"
        if not file.exists():
            continue
        b=file.read_bytes()
        rows.append({"record":name,"description":label,"size_bytes":len(b),
                     "sha256":hashlib.sha256(b).hexdigest()})
    return rows

def report(design, geometry_record, optical_record, transport_record=None, scenario_record=None):
    return {"software":"ARF Multiphysics Studio","version":__version__,
            "geometry":geometry_record,"optical_planar_screen":optical_record,
            "ideal_circular_transport":transport_record,
            "hypothetical_geometry_scenario":scenario_record,
            "status":{
              "geometry":"analytical construction",
              "optical":"lossless planar-film proxy; not fibre confinement loss",
              "transport":"independently benchmarked circular-core tracer; not measured methane response",
              "scenario":"assumed correlated perturbations; not joint sensing reliability",
              "full_vector_six_capillary":"candidate quadratic mapped-PML mesh passed edge and conformity audits; three-level and electromagnetic convergence remain unverified",
              "spectroscopy":"HITRAN molecular-line validation outstanding",
              "robust_optimum":"not computed"
            },"input":design.__dict__}

def evidence_zip():
    buffer=io.BytesIO()
    with ZipFile(buffer,'w',compression=ZIP_DEFLATED,compresslevel=8) as z:
        for name in sorted(REGISTER):
            path=EVIDENCE/f"{name}.json"
            if path.is_file():
                z.write(path,arcname=f"evidence/{path.name}")
        checksum_rows=[x['sha256']+'  evidence/'+x['record']+'.json' for x in inventory()]
        for folder in ("research_sources", "sample_meshes"):
            for asset in sorted((ROOT/folder).rglob('*')):
                if asset.is_file():
                    rel=asset.relative_to(ROOT).as_posix()
                    z.write(asset,arcname=rel)
                    checksum_rows.append(hashlib.sha256(asset.read_bytes()).hexdigest()+'  '+rel)
        z.writestr('SHA256SUMS.txt', '\n'.join(checksum_rows)+'\n')
    return buffer.getvalue()
