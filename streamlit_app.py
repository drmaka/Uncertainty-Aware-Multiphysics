"""ARF Multiphysics Studio — interactive numerical design and evidence viewer."""
from __future__ import annotations
import json
import math
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from arfstudio import __version__
from arfstudio.physics import Design, geometry, optical_screen, planar_transmission, silica_index_malitson, pressure_flow, transport_response
from arfstudio.scenarios import sample_scenario, CORRELATIONS
from arfstudio.data import load_record, REGISTER, inventory, evidence_zip, report

st.set_page_config(page_title="ARF Multiphysics Studio", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root {--ink:#132c43;--accent:#057f81;--muted:#61758a;--bg:#f4f8fb;}
[data-testid='stAppViewContainer'] {background: #f6f9fc;}
[data-testid='stSidebar'] {background: #edf4f7;}
.header-sup {text-transform:uppercase;letter-spacing:.19em;color:#087b80;font-size:.77rem;font-weight:700;}
.header-main {font-size:2.15rem;font-weight:780;letter-spacing:-.03em;color:#132c43;margin:0 0 .12em;}
.header-sub {color:#50667b;line-height:1.6;font-size:1rem;margin-bottom:1.2rem;}
.pill {border-radius:8px;background:#e5f2f0;color:#12635e;font-weight:650;display:inline-block;padding:.25rem .65rem;font-size:.78rem;}
.small-label {font-size:.82rem;color:#60738b;}
.block-container {padding-top:2.0rem;max-width:1500px;}
div[data-testid='stMetric']{background:white;border:1px solid #e1e8f1;border-radius:12px;padding:.8rem 1rem;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ARF Multiphysics Studio")
    st.caption(f"Research edition · v{__version__}")
    st.divider()
    st.markdown("#### Fibre design")
    d=st.slider("Core diameter · µm",60.,120.,100.,2.,help="Inscribed gas-core diameter")
    t=st.slider("Capillary wall · µm",.65,1.05,.82,.01)
    g=st.slider("Adjacent gap · µm",3.,15.,8.,.5)
    st.markdown("#### Sensor cell")
    length=st.slider("Fibre length · m",1.,6.,5.2,.2)
    delta_p=st.slider("Pressure difference · bar",1.,4.,2.,.25)
    lam=st.slider("Optical wavelength · µm",3.2,3.4,3.3,.01)
    st.divider()
    st.caption("Models use declared assumptions. Fibre leakage, detection limit and joint sensing reliability are not certified results.")

design=Design(d,t,g,25.,length,delta_p,lam)
geom=geometry(design)
optical=optical_screen(design)
flow=pressure_flow(d*5e-7,length,delta_p)

st.markdown('<div class="header-sup">Hollow-core antiresonant fibre · Multiphysics research platform</div>',unsafe_allow_html=True)
st.markdown('<div class="header-main">Uncertainty-Aware Multiphysics</div>',unsafe_allow_html=True)
st.markdown('<div class="header-sub">Interactive geometry, lossless wall screening, pressure-driven gas transport, uncertainty scenarios and traceable numerical verification.</div>',unsafe_allow_html=True)
metrics=st.columns(4)
metrics[0].metric("Core diameter",f"{d:g} µm")
metrics[1].metric("Wall thickness",f"{t:.2f} µm")
metrics[2].metric("Planar TE transmission",f"{100*optical['TE']:.3f}%")
metrics[3].metric("Cylindrical mass flow",f"{flow['mass_flow_kg_s']:.3e} kg/s")

area, wall, gas, uncertain, records, export=st.tabs([
    "Geometry","Optical screening","Gas dynamics","Uncertainty scenarios","Verification library","Export & methods"])

with area:
    c1,c2=st.columns([1.3,1],gap="large")
    with c1:
        fig=go.Figure()
        angles=np.linspace(0,2*math.pi,241)
        a=geom['capillary_outer_radius_um']
        b=geom['lumen_radius_um']
        for index,(cx,cy) in enumerate(geom['centres_um']):
            fig.add_trace(go.Scatter(x=cx+a*np.cos(angles),y=cy+a*np.sin(angles),mode="lines",
                                     fill="toself",fillcolor="rgba(18,116,120,.19)",
                                     line=dict(color="#096b70",width=2),showlegend=False,hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=cx+b*np.cos(angles),y=cy+b*np.sin(angles),mode="lines",
                                     fill="toself",fillcolor="#f6f9fc",
                                     line=dict(color="#80a7ad",width=1.4),showlegend=False,hoverinfo="skip"))
        outer=geom['jacket_outer_radius_um']
        inner=geom['jacket_inner_radius_um']
        for r,color,w in [(outer,"#284e68",2.5),(inner,"#c6d7e3",1.4),(d/2,"#f0a952",1.4)]:
            fig.add_trace(go.Scatter(x=r*np.cos(angles),y=r*np.sin(angles),mode="lines",
                                    line=dict(color=color,width=w,dash="dot" if r==d/2 else "solid"),
                                    showlegend=False,hoverinfo="skip"))
        fig.update_layout(title="Nominal six-capillary cross-section",xaxis=dict(scaleanchor="y",title="x · µm",zeroline=False),
                          yaxis=dict(title="y · µm",zeroline=False),height=520,margin=dict(l=5,r=5,b=5,t=55),
                          plot_bgcolor="#f6f9fc",paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Idealised cross-section: analytical circular boundaries; fusion regions and drawing distortions are not represented.")
    with c2:
        st.subheader("Dimensions")
        table=pd.DataFrame([{"Quantity":key.replace('_um','').replace('_',' ').title(),"Value (µm)":round(value,4)}
                            for key,value in geom.items() if key.endswith('_um') and isinstance(value,(float,int))])
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.info("The geometry is analytically closed for six non-touching circular capillaries. It does not establish a drawable or optically optimal fibre.")
        st.download_button("Download geometry JSON",json.dumps(geom,indent=2),file_name="geometry.json",mime="application/json")

with wall:
    st.subheader("Antiresonant wall screening")
    st.markdown("A lossless planar silica film provides a rapid, physically interpretable **transmission proxy**. It is not the confinement loss or effective absorption overlap of the six-capillary fibre.")
    c1,c2=st.columns([1.7,1],gap="large")
    with c1:
        thicknesses=np.linspace(.65,1.05,160)
        te=[];tm=[]
        for thi in thicknesses:
            te.append(planar_transmission(lam,float(thi),optical['planar_neff'],optical['silica_real_n'],"TE"))
            tm.append(planar_transmission(lam,float(thi),optical['planar_neff'],optical['silica_real_n'],"TM"))
        curve=go.Figure()
        curve.add_trace(go.Scatter(x=thicknesses,y=np.array(te)*100,name="TE",line=dict(color="#087f84",width=3)))
        curve.add_trace(go.Scatter(x=thicknesses,y=np.array(tm)*100,name="TM",line=dict(color="#c07a4d",width=3)))
        curve.add_vline(x=t,line_dash="dash",line_color="#334f6c",annotation_text="Selected wall")
        curve.update_layout(height=430,xaxis_title="Silica wall thickness · µm",yaxis_title="Planar power transmission · %",
                            legend=dict(orientation="h",y=1.12),margin=dict(l=5,r=5,b=5,t=40),
                            paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="#ffffff")
        st.plotly_chart(curve,use_container_width=True)
    with c2:
        st.metric("TE transmission",f"{optical['TE']:.6f}")
        st.metric("TM transmission",f"{optical['TM']:.6f}")
        st.metric("Silica real index",f"{optical['silica_real_n']:.7f}")
        st.caption("Malitson-type silica real-index dispersion. Complex optical constants and physical six-capillary leakage are separate unresolved model inputs.")
    example=load_record('c01_results')
    st.divider()
    st.subheader("Independent analytical check")
    ref=example['cylindrical_reference']
    a,b,c=st.columns(3)
    a.metric("Cylindrical Re(n_eff)",f"{ref['neff'][0]:.10f}")
    b.metric("Cylindrical Im(n_eff)",f"{ref['neff'][1]:.3e}")
    c.metric("Determinant residual",f"{ref['det_residual']:.3e}")
    st.caption("Separate concentric cylindrical reference, not the actual six-capillary sensor. The displayed numbers are archived benchmark results.")

with gas:
    st.subheader("Pressure-driven gas transport")
    st.markdown("A compressible Poiseuille core-flow benchmark is coupled to a conservative axial tracer model. The observable is **mass-weighted mean core concentration**, not an optical methane signal.")
    f1,f2,f3=st.columns(3)
    f1.metric("Analytical flow",f"{flow['mass_flow_kg_s']:.4e} kg/s")
    f2.metric("Outlet velocity",f"{flow['outlet_velocity_m_s']:.3f} m/s")
    f3.metric("Outlet Reynolds number",f"{flow['Re_outlet']:.2f}")
    c1,c2,c3=st.columns(3)
    n=c1.selectbox("Axial finite volumes",[50,100,200,400],index=2)
    dt=c2.selectbox("Time step · s",[.04,.02,.01,.005],index=1)
    diffusion=c3.number_input("Tracer diffusivity · m²/s",min_value=1e-6,max_value=1e-4,value=2.2e-5,format="%.2e")
    if st.button("Solve tracer transport",type="primary"):
        try:
            st.session_state['transport_result']=transport_response(n,dt,length,d*5e-7,delta_p,diffusion)
            st.session_state['transport_input']=asdict(design)
        except (ValueError,ArithmeticError) as exc:
            st.error(str(exc))
    result=st.session_state.get('transport_result')
    if result is not None:
        if st.session_state.get('transport_input') != asdict(design):
            st.warning("These transport results correspond to earlier input settings. Solve again to update the calculation.")
        m1,m2,m3=st.columns(3)
        m1.metric("t10",f"{result['t10_s']:.3f} s")
        m2.metric("t90",f"{result['t90_s']:.3f} s")
        m3.metric("10–90% tracer response",f"{result['response_10_90_s']:.3f} s")
        plot=go.Figure(go.Scatter(x=result['time_s'],y=result['mean_concentration'],line=dict(color="#087f84",width=3)))
        plot.update_layout(xaxis_title="Time · s",yaxis_title="Mass-weighted tracer fraction",height=360,
                           margin=dict(l=5,r=5,b=5,t=20),plot_bgcolor="#fff",paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(plot,use_container_width=True)
        st.caption(f"Normalised mass-balance residual: {result['mass_balance_error']:.2e}. The idealised circular model excludes manifold dead volume, side holes and spectral weighting.")
        st.download_button("Download tracer history CSV",pd.DataFrame({"time_s":result['time_s'],"mean_concentration":result['mean_concentration']}).to_csv(index=False),
                           file_name="tracer_response.csv",mime="text/csv")
    else:
        st.caption("Choose numerical resolution and run the model to display a concentration step response.")
    with st.expander("Archived independent flow benchmark"):
        reference=load_record('gas_benchmark')
        st.dataframe(pd.DataFrame(reference['rows']),hide_index=True,use_container_width=True)
        st.caption("The archived benchmark fixes a 50 µm circular radius, 5.2 m length and 2 bar pressure difference.")

with uncertain:
    st.subheader("Correlated geometric variation")
    st.markdown("Explore the effect of assumed dimensional correlations on **planar transmission and geometric admissibility**. This is not a manufactured yield, verified optical reliability or methane detection probability.")
    x1,x2,x3=st.columns([2,1,1])
    sel=x1.selectbox("Perturbation scenario",list(CORRELATIONS),index=1)
    draws=x2.selectbox("Monte Carlo draws",[200,500,1000,2000],index=1)
    seed=x3.number_input("Random seed",value=31001,min_value=0,max_value=2**32-1,step=1)
    if st.button("Run uncertainty scenario",type="primary"):
        st.session_state['scenario_result']=sample_scenario(design,draws,int(seed),sel)
        st.session_state['scenario_input']=asdict(design)
    res=st.session_state.get('scenario_result')
    if res is not None:
        if st.session_state.get('scenario_input')!=asdict(design):
            st.warning("These scenario results correspond to earlier geometry settings. Run again for the current design.")
        cols=st.columns(4)
        cols[0].metric("Admissible geometry",f"{100*res['geometry_admissibility_fraction']:.2f}%")
        cols[1].metric("Median TE proxy",f"{100*res['TE_median']:.4f}%")
        cols[2].metric("TE P10",f"{100*res['TE_p10']:.4f}%")
        cols[3].metric("TE P90",f"{100*res['TE_p90']:.4f}%")
        cloud=go.Figure(go.Scattergl(x=res['t_um'],y=np.array(res['TE'])*100,mode="markers",
                                   marker=dict(color=res['D_um'],colorscale="Viridis",size=6,opacity=.55,colorbar=dict(title="D · µm"))))
        cloud.update_layout(xaxis_title="Perturbed wall · µm",yaxis_title="Planar TE transmission · %",
                            height=420,plot_bgcolor="#fff",paper_bgcolor="rgba(0,0,0,0)",margin=dict(l=5,r=5,b=5,t=25))
        st.plotly_chart(cloud,use_container_width=True)
        st.download_button("Download scenario CSV",pd.DataFrame({"D_um":res['D_um'],"t_um":res['t_um'],"g_um":res['g_um'],
                                                                    "TE":res['TE'],"TM":res['TM'],"valid_geometry":res['feasible']}).to_csv(index=False),
                           file_name="geometry_scenario.csv",mime="text/csv")
    with st.expander("Distribution model and correlation matrix"):
        st.write("The dimension, wall and gap perturbations use marginal standard deviations of 2%, 3% and 5%, respectively, under a three-dimensional Gaussian copula with truncated-normal (±3σ) marginals.")
        st.dataframe(pd.DataFrame(CORRELATIONS[sel],columns=['D','wall','gap'],index=['D','wall','gap']))

with records:
    st.subheader("Numerical verification library")
    st.markdown("Traceable source records are displayed **without promotion of preliminary calculations to certified sensor metrics**. The archive includes analytical references, finite-element experiments, PML sensitivity studies and negative convergence evidence.")
    idx=inventory()
    f=pd.DataFrame(idx)
    st.dataframe(f[['record','description','size_bytes','sha256']],hide_index=True,use_container_width=True)
    chosen=st.selectbox("Open numerical record",list(REGISTER),format_func=lambda x: f"{REGISTER[x]} · {x}")
    record=load_record(chosen)
    st.json(record,expanded=False)
    st.download_button("Download selected JSON",json.dumps(record,indent=2,ensure_ascii=False),
                       file_name=f"{chosen}.json",mime="application/json")
    st.warning("The six-capillary FEM mode study has not met all mesh, PML and cross-resolution tracking requirements. Its reported eigenpairs are exploratory, not certified confinement-loss predictions.")
    st.download_button("Download evidence archive and checksums",evidence_zip(),"arf_numerical_evidence.zip","application/zip")

with export:
    st.subheader("Export reproducible calculations")
    st.markdown("The structured report records geometry, screening quantities, assumptions and explicit model-validation status. Archived numerical test records are available separately for independent inspection.")
    payload=report(design,geom,optical,
                   st.session_state.get('transport_result') if st.session_state.get('transport_input')==asdict(design) else None,
                   st.session_state.get('scenario_result') if st.session_state.get('scenario_input')==asdict(design) else None)
    st.download_button("Download analysis report JSON",json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),
                       file_name="arf_analysis_report.json",mime="application/json",type="primary")
    st.markdown("#### Model coverage")
    gates=pd.DataFrame([
        ("Analytical geometry","Available","Six-capillary closure"),
        ("Planar ARROW screening","Available","No physical fibre-loss inference"),
        ("Circular-core transport","Benchmark available","Not complete sensor response"),
        ("Cylindrical hybrid reference","Benchmark available","Independent circular model"),
        ("Six-capillary full-vector FEM","Exploratory","Convergence incomplete"),
        ("Silica complex optical constants","Pending","Material loss not certified"),
        ("Methane spectroscopy","Pending","Line data and retrieval not implemented"),
        ("Joint robust optimum","Pending","No joint reliability result")],
        columns=["Component","Status","Interpretation"])
    st.dataframe(gates,hide_index=True,use_container_width=True)
    st.markdown("#### Local operation")
    st.code("python -m pip install -r requirements.txt\nstreamlit run streamlit_app.py",language="bash")
    st.caption("Evidence files are read from the local repository snapshot. Random scenario sampling uses an explicit seed and does not call external services.")

st.divider()
st.caption("ARF Multiphysics Studio · Research software · Calculations are conditional on the stated models and inputs · © 2026")


with st.expander("Journal research evidence — hollow-core optical verification", expanded=True):
    st.markdown("### Beyond Eigenpair Residuals")
    st.caption("Archived six-capillary calculations at 3.3 µm; index-one gas. Exploratory eigenpairs, not certified sensor performance.")
    root = Path(__file__).resolve().parent / "research/hollow-core-verification/data"
    cases = {p.stem: json.loads(p.read_text()) for p in sorted(root.glob("*.json"))}
    rows = []
    for case, record in cases.items():
        for index, mode in enumerate(record["modes"]):
            rows.append({"Case":case,"Candidate":index,"Residual":mode["residual"],"Loss (dB/m)":mode["loss_db_m"],"Relative sensitivity (%)":mode["relative_sensitivity_index1_percent"],"Core power fraction":mode["core_power_fraction"],"Effective area (µm²)":mode["effective_area_um2"]})
    if rows:
        frame = pd.DataFrame(rows)
        a1,a2,a3=st.columns(3)
        a1.metric("Candidate eigenpairs",len(frame))
        a2.metric("Negative attenuation",int((frame["Loss (dB/m)"]<0).sum()))
        a3.metric("Residual ≤ 1e-8",int((frame["Residual"]<=1e-8).sum()))
        case=st.selectbox("Archived mesh / PML case",list(cases),key="journal_case")
        st.dataframe(frame[frame["Case"]==case],hide_index=True,use_container_width=True)
        fig=go.Figure()
        for name, group in frame.groupby("Case"):
            fig.add_trace(go.Scatter(x=group["Residual"],y=group["Loss (dB/m)"],mode="markers",name=name))
        fig.update_layout(xaxis_type="log",xaxis_title="Algebraic residual",yaxis_title="Confinement loss (dB/m)")
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download all candidate results CSV",frame.to_csv(index=False),"six_capillary_candidates.csv","text/csv")
        st.download_button("Download selected numerical record",json.dumps(cases[case],indent=2),case+".json","application/json")
        st.markdown("[Research source and benchmark records](https://github.com/drmaka/Uncertainty-Aware-Multiphysics/tree/main/research/hollow-core-verification)")
        st.caption("Negative attenuation is a numerical verification failure under the passive sign convention. Full-domain loss convergence and flux certification remain unestablished.")


with st.expander("Additional journal evidence — high-order and refinement results", expanded=False):
    st.caption("Fixed 3.3 µm six-capillary numerical archive; all candidate losses are provisional. The web application displays stored records, not live high-memory Maxwell eigensolves.")
    extended_path = Path(__file__).resolve().parent / "research/hollow-core-verification/extended_evidence.json"
    if extended_path.is_file():
        ev = json.loads(extended_path.read_text())
        t1,t2,t3,t4 = st.columns(4)
        t1.metric("Configurations (all campaigns)", ev["total_configurations"])
        t2.metric("Candidate eigenpairs (all campaigns)", ev["total_eigenpairs"])
        t3.metric("Additional field assignments", ev["field_compare_counts"]["total"])
        t4.metric("Combined convergence passes", ev["field_compare_counts"]["both_pass"])
        st.warning("No independently certified six-capillary confinement loss; the finest wall resolution failed and independently labelled LOVF accuracy cannot be stated.")
        select = st.radio("Additional numerical investigations", ["Higher-order FEM (5 cases)", "Targeted local refinement (4 cases)", "Field comparison (24 assignments)", "Numerical evidence JSON"], horizontal=True, key="journal_extended_choice")
        if select is None:
            select = "Higher-order FEM (5 cases)"
        if select.startswith("Higher"):
            selected = ev["higher_order"]
        elif select.startswith("Targeted"):
            selected = ev["targeted_refinement"]
        else:
            selected = None
        if selected is not None:
            rows=[]
            for item in selected:
                for number,mode in enumerate(item["modes"],start=1):
                    rows.append({"Scale":item["scale"],"PML strength":item["sigma"],"Candidate":number,"Re(n_eff)":mode["neff"][0],"Im(n_eff)":mode["neff"][1],"Loss (dB/m)":mode["loss_db_m"],"Eigenpair residual":mode["residual"],"Degrees of freedom":item["dofs"]})
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        elif select.startswith("Field"):
            st.dataframe(pd.DataFrame(ev["field_comparisons"]),hide_index=True,use_container_width=True)
            st.caption("Of 24 assignments: one loss comparison and five real-index comparisons pass separately; none passes both.")
        else:
            st.json({k:v for k,v in ev.items() if k not in ("higher_order","targeted_refinement","field_comparisons")},expanded=False)
        st.download_button("Download extended journal evidence JSON", extended_path.read_bytes(),file_name="extended_evidence.json",mime="application/json",key="journal_evidence_download")
        st.markdown("[Reproduction source and interpretation](https://github.com/drmaka/Uncertainty-Aware-Multiphysics/tree/main/research/hollow-core-verification)")
    else:
        st.info("Additional archived results are unavailable in this deployment.")
