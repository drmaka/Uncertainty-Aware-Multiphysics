from arfstudio.data import load_record, inventory, evidence_zip
from io import BytesIO
from zipfile import ZipFile

def test_p01c_evidence():
    name = "P01C_mesh_edge_audit"
    record = load_record(name)
    audit = record["audit"]
    assert audit["edge_gate_pass"] is True
    assert audit["certified"] is False
    assert sum(audit[k]["triangles"] for k in ("1","2","3")) == 7645853
    for k in ("1","2","3"):
        assert audit[k]["violations"] == audit[k]["nonpositive_area"] == 0
        assert audit[k]["max_edge_um"] <= audit[k]["limit_um"]
    assert any(row["record"] == name for row in inventory())
    with ZipFile(BytesIO(evidence_zip())) as z:
        assert f"evidence/{name}.json" in z.namelist()
