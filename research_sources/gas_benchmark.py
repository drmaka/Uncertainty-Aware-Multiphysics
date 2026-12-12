import numpy as np,json
from pathlib import Path
r=50e-6; L=5.2; mu=1.8e-5; T=296.; R=8.314462618; M=.02897; po=101325.; pi=po+200000.; A=np.pi*r*r
K=np.pi*r**4*M/(16*mu*R*T)
md=K*(pi*pi-po*po)/L
rows=[]
for n in [16,32,64,128,256]:
 x=np.linspace(0,L,n+1); p=np.sqrt(pi*pi+(po*po-pi*pi)*x/L); flux=-K*np.diff(p*p)/np.diff(x); rho=M*p/(R*T); inventory=np.trapz(rho*A,x); rows.append(dict(n=n,mass_flow=float(flux.mean()),relative_error=float(abs(flux.mean()/md-1)),mass_balance=float(np.ptp(flux)/md),residence_s=float(inventory/md)))
out=dict(assumptions=dict(radius_m=r,length_m=L,viscosity_Pas=mu,temperature_K=T,inlet_Pa=pi,outlet_Pa=po,molar_mass=M),analytical_mass_flow_kg_s=md,outlet_velocity_m_s=md/(M*po/(R*T)*A),Re=2*r*md/(A*mu),rows=rows)
Path(__file__).with_name('gas_benchmark.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
