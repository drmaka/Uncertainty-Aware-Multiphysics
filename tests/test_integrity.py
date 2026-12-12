from pathlib import Path
import json
from zipfile import ZipFile
from io import BytesIO
from arfstudio.data import evidence_zip

def test_evidence_archive_contains_scientific_source_and_meshes():
    with ZipFile(BytesIO(evidence_zip())) as z:
        assert z.testzip() is None
        names=set(z.namelist())
        assert 'research_sources/hcfs/hcfs_modes.py' in names
        assert 'research_sources/e04.py' in names
        assert 'sample_meshes/geometry_32.npz' in names
        assert 'sample_meshes/refined_16.npz' in names
        assert 'SHA256SUMS.txt' in names

def test_saved_calculation_consistent_with_verified_inputs():
    root=Path(__file__).resolve().parents[1]
    r=json.loads((root/'sample_reports/nominal_geometry_and_optics.json').read_text())
    assert abs(r['geometry']['minimum_pairwise_gap_um']-8)<1e-9
    assert r['optical_planar_screen']['TE']>0
    assert r['status']['spectroscopy']=='HITRAN molecular-line validation outstanding'
