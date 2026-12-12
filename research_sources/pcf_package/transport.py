import numpy as np
from scipy.linalg import solve_banded

def run(n, dt):
    L=5.2; r=50e-6; A=np.pi*r*r; mu=1.8e-5; T=296.; R=8.314462618; M=.02897; pi=301325.; po=101325.; D=2.2e-5
    dx=L/n; x=(np.arange(n)+.5)*dx; p=lambda x:np.sqrt(pi*pi+(po*po-pi*pi)*x/L)
    m=A*M*p(x)/(R*T)*dx; q=np.pi*r**4*M*(pi*pi-po*po)/(16*mu*R*T*L)
    g=A*M*p(np.arange(1,n)*dx)/(R*T)*D/dx; gin=A*M*pi/(R*T)*D/(dx/2)
    diag=np.full(n,q); diag[:-1]+=g; diag[1:]+=g; diag[0]+=gin
    ab=np.zeros((3,n)); ab[1]=m/dt+diag; ab[0,1:]=-g; ab[2,:-1]=-q-g
    c=np.zeros(n); times=[0.]; values=[0.]; balance=0.; maxerr=0.
    for k in range(round(20/dt)):
        rhs=m*c/dt; rhs[0]+=q+gin; c=solve_banded((1,1),ab,rhs)
        balance+=dt*(q+gin*(1-c[0])-q*c[-1]); maxerr=max(maxerr,abs(m@c-balance)/m.sum())
        times.append((k+1)*dt); values.append(float(m@c/m.sum()))
    t10,t90=np.interp([.1,.9],values,times)
    return dict(n=n,dt=dt,t10=float(t10),t90=float(t90),response=float(t90-t10),mass_error=float(maxerr),minimum=float(c.min()),maximum=float(c.max()),times=times,values=values)
