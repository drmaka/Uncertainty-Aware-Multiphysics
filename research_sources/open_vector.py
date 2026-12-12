import numpy as np,json
from pathlib import Path
from scipy.optimize import root
s=Path(__file__).with_name('vector_gates.py').read_text().split('if __name__')[0]
s=s.replace('target=30, tm=False','target=30, tm=False, h=.05, buffer=.5, thickness=1, sigma=3').replace('p=np.array([(i/n,j/n) for j in range(n+1) for i in range(n+1)])','L=.7+buffer+thickness; xx=np.linspace(-L,L,n+1); p=np.array([(x,j/4) for j in range(5) for x in xx])').replace('for j in range(n):','for j in range(4):').replace('for axis in (0,1) for v in (0,1)','for axis in (0,1) for v in ((-L,L) if axis==0 else (0,1))').replace('np.all((p[i]>0)&(p[i]<1))','abs(p[i,0])<L and 0<p[i,1]<1')
exec(s)
def dispersion(z):
 q=np.sqrt(complex(49-z));p=np.sqrt(complex(49*2.25-z));u=np.cos(q*.5);v=-q*np.sin(q*.5);U=u*np.cos(p*.2)+v*np.sin(p*.2)/p;V=-u*p*np.sin(p*.2)+v*np.cos(p*.2);return V-1j*q*U
r=root(lambda x:[dispersion(complex(*x)).real,dispersion(complex(*x)).imag],[40,2]);assert r.success;ref=complex(*r.x)
if __name__=='__main__':
 out=[]
 for h in (.05,.025,.0125):
  L=2.2;n=round(2*L/h);v=solve(n,lambda x,y:2.25 if .5<abs(x)<.7 else 1,lambda x,y:(1+3j*(abs(x)>1.2),1),ref);v['h']=h;v['loss_error']=abs(np.sqrt(complex(*v['beta2'])).imag/np.sqrt(ref).imag-1);out.append(v);print(v,flush=True)
 Path(__file__).with_name('open_vector_results.json').write_text(json.dumps(out,indent=2))
