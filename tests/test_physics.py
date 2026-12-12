import math
import numpy as np
import pytest
from arfstudio.physics import Design,geometry,optical_screen,planar_transmission,pressure_flow,transport_response
from arfstudio.scenarios import sample_scenario,CORRELATIONS
from arfstudio.data import load_record,inventory,evidence_zip,report


def test_six_capillary_closure():
    g=geometry(Design())
    assert g['capillary_outer_radius_um']==42
    assert g['capillary_centre_radius_um']==92
    assert g['lumen_radius_um']==pytest.approx(41.18)
    assert g['minimum_pairwise_gap_um']==pytest.approx(8)
    assert g['fibre_outer_diameter_um']==318


def test_wall_matches_archive():
    actual=optical_screen(Design())
    ref=load_record('c01_results')['rows'][4]['transmission']
    assert actual['TE']==pytest.approx(ref[0],rel=1e-6)
    assert actual['TM']==pytest.approx(ref[1],rel=1e-6)
    for p in ('TE','TM'):
        assert planar_transmission(3.3,0,.999,1.4116062,p)==pytest.approx(1)
        assert 0<actual[p]<1


def test_flow_matches_independent_reference():
    f=pressure_flow(50e-6,5.2,2.)
    r=load_record('gas_benchmark')
    assert f['mass_flow_kg_s']==pytest.approx(r['analytical_mass_flow_kg_s'],rel=1e-12)
    assert f['Re_outlet']==pytest.approx(r['Re'],rel=1e-12)


def test_transport_conservation_and_refinement():
    a=transport_response(100,.02)
    b=transport_response(200,.01)
    assert a['mass_balance_error']<1e-8
    assert b['mass_balance_error']<1e-8
    assert 0<a['t10_s']<a['t90_s']<20
    assert abs(a['response_10_90_s']/b['response_10_90_s']-1)<.03


def test_scenario_repeatability_and_correlations():
    assert all(np.linalg.eigvalsh(mat).min()>0 for mat in CORRELATIONS.values())
    a=sample_scenario(Design(),64,314,"S1 — positive scale and wall correlation")
    b=sample_scenario(Design(),64,314,"S1 — positive scale and wall correlation")
    assert a['TE']==b['TE']
    assert 0<=a['geometry_admissibility_fraction']<=1
    assert a['TE_p10']<=a['TE_median']<=a['TE_p90']


def test_all_evidence_serialisable_and_checksummed():
    assert len(inventory())>=10
    for row in inventory():
        assert len(row['sha256'])==64
        assert isinstance(load_record(row['record']),(dict,list))
    assert evidence_zip()[:2]==b'PK'
    p=report(Design(),geometry(Design()),optical_screen(Design()))
    assert p['status']['robust_optimum']=='not computed'


def test_invalid_bounds():
    with pytest.raises(ValueError): geometry(Design(diameter_um=1))
    with pytest.raises(ValueError): planar_transmission(3.3,.82,.999,1.4,'unsupported')
    with pytest.raises(ValueError): sample_scenario(Design(),0)


def test_headless_cli_export(tmp_path):
    from arfstudio.cli import main
    output=tmp_path/'report.json'
    assert main(['--output',str(output)])==0
    data=__import__('json').loads(output.read_text())
    assert data['optical_planar_screen']['basis']=='lossless planar-film proxy'
