"""Regression checks for archived P01-D evidence, not numerical re-certification."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from arfstudio.data import ROOT, load_record, inventory, evidence_zip

def test_p01d_quadratic_evidence():
    record = load_record("P01D_mapped_quadratic_audit")
    mesh = record["mesh"]
    groups = mesh["material_metrics"]
    gate = record["gates"]
    assert mesh["polynomial_order"] == 2
    assert mesh["mapped_PML_sectors"] == 4
    assert mesh["mapped_PML_radial_intervals"] == 20
    assert mesh["total_triangles"] == 7710080
    assert sum(g["triangles"] for g in groups.values()) == mesh["total_triangles"]
    for name, values in groups.items():
        assert values["violations"] == 0
        assert values["radial_ring_violations"] == 0
        assert values["min_det_jac"] > 0
        assert values["max_corner_edge_um"] <= mesh["max_corner_edge_requirements_um"][name]
    conformity = mesh["independent_conformity"]
    assert conformity["conformity_pass"] is True
    assert conformity["midpoint_mismatches"] == conformity["nonmanifold"] == 0
    assert conformity["wall_certified"] is False
    assert gate["R01_certified"] is False
    assert gate["sensor_performance_certified"] is False
    assert record["evidence_integrity"]["full_archive_sha256"] == "7eddfc98ada51c6349f3335f28707c277dc17d0f8915c38b0ad80d46d1f2b804"
    assert (ROOT / "research_sources" / "fiber_mesh_p01d.py").is_file()
    assert any(row["record"] == "P01D_mapped_quadratic_audit" for row in inventory())
    with ZipFile(BytesIO(evidence_zip())) as archive:
        assert "evidence/P01D_mapped_quadratic_audit.json" in archive.namelist()
        assert "research_sources/fiber_mesh_p01d.py" in archive.namelist()
