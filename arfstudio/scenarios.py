"""Explicitly hypothetical correlated geometry scenarios for sensitivity screening."""
from __future__ import annotations
from dataclasses import asdict
import numpy as np
from scipy.stats import norm
from .physics import Design, geometry, optical_screen

CORRELATIONS = {
    "S0 — independent":np.eye(3),
    "S1 — positive scale and wall correlation":np.array([[1.,.6,.4],[.6,1.,.3],[.4,.3,1.]]),
    "S2 — negative scale and wall correlation":np.array([[1.,-.6,.4],[-.6,1.,-.3],[.4,-.3,1.]])
}

def sample_scenario(design: Design, n: int = 500, seed: int = 31001,
                    scenario: str = "S1 — positive scale and wall correlation") -> dict:
    if not 32 <= n <= 20000 or not 0 <= seed <= 2**32-1 or scenario not in CORRELATIONS:
        raise ValueError("Invalid uncertainty experiment configuration.")
    design.validate()
    rng = np.random.default_rng(seed)
    # Gaussian copula with truncated normal marginals, truncation +/- 3 sigma.
    corr = CORRELATIONS[scenario]
    z = rng.multivariate_normal(np.zeros(3),corr,size=n)
    lo, hi = norm.cdf(-3),norm.cdf(3)
    u = np.clip(norm.cdf(z),1e-12,1-1e-12)
    zz = norm.ppf(lo + u*(hi-lo))
    D = design.diameter_um*(1+.02*zz[:,0])
    t = design.wall_um*(1+.03*zz[:,1])
    g = design.gap_um*(1+.05*zz[:,2])
    te=np.full(n,np.nan)
    tm=np.full(n,np.nan)
    feasible=np.ones(n,dtype=bool)
    for i in range(n):
        # Only test geometrical construction, not fabrication or optical reliability.
        try:
            di = Design(float(D[i]),float(t[i]),float(g[i]),design.jacket_um,
                        design.length_m,design.pressure_bar,design.wavelength_um)
            # Scenario samples may extend outside the optimization box; the
            # positive-lumen condition, rather than design-domain bounds, determines
            # whether a perturbed, already-chosen geometry remains valid.
            a = di.diameter_um / 2 - di.gap_um
            if a <= di.wall_um or di.gap_um <= 0 or di.wall_um <= 0:
                raise ValueError("Invalid capillary geometry")
            # Formula evaluates real n and planar transmission without falsely
            # imposing design optimisation bounds on fabrication deviations.
            from .physics import planar_transmission, silica_index_malitson
            import math
            w = di.wavelength_um
            ne = math.sqrt(1-(2.4048255577*w/(math.pi*di.diameter_um))**2)
            ref = silica_index_malitson(w)
            te[i] = planar_transmission(w,di.wall_um,ne,ref,'TE')
            tm[i] = planar_transmission(w,di.wall_um,ne,ref,'TM')
        except (ValueError,ArithmeticError):
            feasible[i] = False
    return {"scenario":scenario,"draws":n,"seed":seed,
            "geometry_admissibility_fraction":float(np.mean(feasible)),
            "TE_p10":float(np.nanpercentile(te,10)),"TE_median":float(np.nanmedian(te)),
            "TE_p90":float(np.nanpercentile(te,90)),
            "TM_p10":float(np.nanpercentile(tm,10)),"TM_median":float(np.nanmedian(tm)),
            "TM_p90":float(np.nanpercentile(tm,90)),
            "D_um":D.tolist(),"t_um":t.tolist(),"g_um":g.tolist(),
            "TE":te.tolist(),"TM":tm.tolist(),"feasible":feasible.tolist(),
            "covariance_type":"Gaussian copula; truncated normal ±3σ marginals; assumed correlations",
            "interpretation":"geometry/planar-screening scenario only; not sensing reliability or fabrication yield"}
