"""Geometry, lossless planar wall screening and ideal-gas core-flow benchmarks.

Lengths for cross-section geometry and optical screening are micrometres.
All transport quantities use SI units. These are deliberately distinct models;
no planar transmission is converted into a physical-fibre attenuation estimate.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class Design:
    diameter_um: float = 100.0
    wall_um: float = 0.82
    gap_um: float = 8.0
    jacket_um: float = 25.0
    length_m: float = 5.2
    pressure_bar: float = 2.0
    wavelength_um: float = 3.3

    def validate(self) -> None:
        d, t, g = self.diameter_um, self.wall_um, self.gap_um
        if not (60 <= d <= 120 and .65 <= t <= 1.05 and 3 <= g <= 15):
            raise ValueError("Design is outside the declared optical design domain.")
        if not (1 <= self.length_m <= 6 and 1 <= self.pressure_bar <= 4):
            raise ValueError("Length or pressure difference is outside the design domain.")
        if not (3.2 <= self.wavelength_um <= 3.4 and self.jacket_um > 0):
            raise ValueError("Invalid wavelength or jacket thickness.")
        if d / 2 - g <= t:
            raise ValueError("The capillary lumen is not physically admissible.")


def geometry(design: Design) -> dict:
    design.validate()
    d, t, g = design.diameter_um, design.wall_um, design.gap_um
    a = d / 2 - g
    c = d / 2 + a
    jacket_inner = c + a
    centres = np.array([(c*math.cos(i*math.pi/3), c*math.sin(i*math.pi/3)) for i in range(6)])
    gaps = [float(np.linalg.norm(centres[i] - centres[j]) - 2*a)
            for i in range(6) for j in range(i+1, 6)]
    if not math.isclose(min(gaps), g, abs_tol=1e-9):
        raise ArithmeticError("Inconsistent six-capillary geometry.")
    return {
        "core_diameter_um": d, "wall_um": t, "gap_um": g,
        "capillary_outer_radius_um": a, "lumen_radius_um": a-t,
        "capillary_centre_radius_um": c, "jacket_inner_radius_um": jacket_inner,
        "jacket_outer_radius_um": jacket_inner + design.jacket_um,
        "fibre_outer_diameter_um": 2*(jacket_inner + design.jacket_um),
        "minimum_pairwise_gap_um": min(gaps), "centres_um": centres.tolist(),
    }


def silica_index_malitson(wavelength_um: float) -> float:
    """Real refractive index; not valid as a material-absorption model."""
    w2 = wavelength_um*wavelength_um
    val = 1 + .6961663*w2/(w2-.0684043**2) + .4079426*w2/(w2-.1162414**2) + .8974794*w2/(w2-9.896161**2)
    if val <= 0:
        raise ValueError("Wavelength outside supported real-index range.")
    return float(np.sqrt(val))


def planar_transmission(wavelength_um: float, wall_um: float, neff: float, silica_n: float, polarisation: str) -> float:
    """Power transmission through a lossless planar silica film, 0..1.

    TE/TM refers to the local planar-wall polarisation, not fibre modes.
    """
    if polarisation not in {"TE", "TM"}:
        raise ValueError("Polarisation must be TE or TM.")
    if not (0 < neff < 1 and silica_n > 1 and wavelength_um > 0 and wall_um >= 0):
        raise ValueError("Invalid planar layer parameters.")
    q0, q1 = math.sqrt(1-neff*neff), math.sqrt(silica_n*silica_n-neff*neff)
    y0, y1 = (q0, q1) if polarisation == "TE" else (q0, q1/silica_n**2)
    impedance_factor = ((y1/y0-y0/y1)**2)/4
    return float(1/(1+impedance_factor*math.sin(2*math.pi/wavelength_um*q1*wall_um)**2))


def optical_screen(design: Design) -> dict:
    design.validate()
    d, w, t = design.diameter_um, design.wavelength_um, design.wall_um
    approx_neff = math.sqrt(1-(2.4048255577*w/(math.pi*d))**2)
    n = silica_index_malitson(w)
    te = planar_transmission(w,t,approx_neff,n,"TE")
    tm = planar_transmission(w,t,approx_neff,n,"TM")
    return {"TE": te, "TM": tm, "planar_neff": approx_neff, "silica_real_n": n,
            "basis": "lossless planar-film proxy", "units": "dimensionless power transmission"}


def pressure_flow(radius_m: float, length_m: float, pressure_difference_bar: float, temp_k: float = 296,
                  p_out_pa: float = 101325, viscosity_pas: float = 1.8e-5, molar_mass: float = .02897) -> dict:
    """Analytical isothermal, compressible, cylindrical Poiseuille-flow benchmark."""
    if min(radius_m, length_m, temp_k, viscosity_pas, molar_mass, p_out_pa) <= 0 or pressure_difference_bar < 0:
        raise ValueError("Invalid analytical-flow parameters.")
    R = 8.314462618
    p_in = p_out_pa + pressure_difference_bar * 1e5
    mass = math.pi*radius_m**4*molar_mass*(p_in**2-p_out_pa**2)/(16*viscosity_pas*R*temp_k*length_m)
    rho_out = p_out_pa*molar_mass/(R*temp_k)
    velocity_out = mass/(rho_out*math.pi*radius_m**2)
    reynolds = rho_out*velocity_out*2*radius_m/viscosity_pas
    return {"mass_flow_kg_s": mass, "outlet_velocity_m_s": velocity_out, "Re_outlet": reynolds,
            "p_in_pa": p_in, "p_out_pa": p_out_pa, "radius_m": radius_m,
            "model": "ideal circular tube; not resolved six-capillary transport"}


def transport_response(n_cells: int = 200, dt_s: float = .02, length_m: float = 5.2,
                       radius_m: float = 50e-6, pressure_difference_bar: float = 2.,
                       diffusivity: float = 2.2e-5, t_end_s: float = 20.) -> dict:
    """Conservative, implicit axial finite-volume step tracer in an ideal circular core.

    A mass-weighted core-average step is evaluated; it is not a spectrally
    weighted whole-fibre methane detection response.
    """
    if not (10 <= n_cells <= 1000 and .001 <= dt_s <= .2 and 1 <= length_m <= 6 and
            radius_m > 0 and pressure_difference_bar > 0 and diffusivity > 0 and 0 < t_end_s <= 100):
        raise ValueError("Parameters outside stable benchmark test domain.")
    mu, temp, mol, gas, p_out = 1.8e-5, 296., .02897, 8.314462618, 101325.
    p_in = p_out + 1e5*pressure_difference_bar
    area = math.pi * radius_m**2
    dx = length_m / n_cells
    centres = (np.arange(n_cells) + .5)*dx
    pressure = lambda z: np.sqrt(p_in*p_in + (p_out*p_out-p_in*p_in)*z/length_m)
    m = area*mol*pressure(centres)/(gas*temp)*dx
    q = math.pi*radius_m**4*mol*(p_in*p_in-p_out*p_out)/(16*mu*gas*temp*length_m)
    g = area*mol*pressure(np.arange(1,n_cells)*dx)/(gas*temp)*diffusivity/dx
    g_in = area*mol*p_in/(gas*temp)*diffusivity/(dx/2)
    diag = np.full(n_cells,q)
    diag[:-1] += g
    diag[1:] += g
    diag[0] += g_in
    matrix = np.zeros((3,n_cells))
    matrix[1] = m/dt_s + diag
    matrix[0,1:] = -g
    matrix[2,:-1] = -q-g
    concentration = np.zeros(n_cells)
    times = [0.]
    mean = [0.]
    balance = 0.
    err = 0.
    for k in range(round(t_end_s/dt_s)):
        rhs = m*concentration/dt_s
        rhs[0] += q+g_in
        concentration = solve_banded((1,1),matrix,rhs)
        balance += dt_s*(q+g_in*(1-concentration[0])-q*concentration[-1])
        err = max(err,abs(m@concentration-balance)/m.sum())
        times.append((k+1)*dt_s)
        mean.append(float(m@concentration/m.sum()))
    y = np.array(mean)
    if y.max() < .90:
        raise ValueError("The model has not reached 90% within the simulation window.")
    crossings = np.interp([.1,.9],y,times)
    return {"t10_s": float(crossings[0]), "t90_s": float(crossings[1]),
            "response_10_90_s":float(crossings[1]-crossings[0]),
            "mass_balance_error":float(err), "mass_flow_kg_s":q,
            "time_s":times, "mean_concentration":mean,
            "model":"idealised pressure-driven circular-core tracer benchmark"}
