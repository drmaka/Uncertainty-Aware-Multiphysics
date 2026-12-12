import numpy as np,json
from scipy.special import jv,jn_zeros
from scipy.integrate import simpson,quad
import e04_energy as e
rows=[]
for N in [501,1001,2001]:
 r=np.linspace(1e-7,e.a,N); f=np.array([e.F(x,0) for x in r]); u=(f[:,0]-1j*f[:,1])/2; w=(f[:,0]+1j*f[:,1])/2; ref=jv(0,jn_zeros(0,1)[0]*r/e.a)
 integ=lambda x:simpson(x*r,x=r)
 overlap=abs(integ(u*ref))**2/(integ(abs(u)**2)*integ(ref**2)); frac=integ(abs(u)**2)/(integ(abs(u)**2)+integ(abs(w)**2)); phase=np.angle(u[0]); real=(u*np.exp(-1j*phase)).real
 rows.append(dict(N=N,overlap=float(overlap),dominant_fraction=float(frac),interior_sign_changes=int(np.sum(real[:-1]*real[1:]<0)),edge_to_center=float(abs(u[-1]/u[0]))))
core=quad(lambda x:e.sz(x,0),1e-9,e.a)[0]; fractions=[dict(radius=R,fraction=core/sum(quad(lambda x:e.sz(x,i),l,h)[0] for i,(l,h) in enumerate([(1e-9,e.a),(e.a,e.b),(e.b,R)]))) for R in [55,65,80]]
out=dict(rows=rows,core_power_fractions=fractions);print(json.dumps(out,indent=2));json.dump(out,open('e04_profile.json','w'),indent=2)
