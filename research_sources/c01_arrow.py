"""Lossless planar ARROW screening; cylindrical reference is separate."""
import numpy as np

def wall(wavelength, thickness, neff, n, pol):
    k=2*np.pi/wavelength
    q0=np.sqrt(1-neff**2); q1=np.sqrt(n*n-neff**2)
    y0,y1=(q0,q1) if pol=='TE' else (q0,q1/n**2)
    F=(y1/y0-y0/y1)**2/4
    return 1/(1+F*np.sin(k*q1*thickness)**2)

def independent(wavelength, thickness, neff, n, pol):
    q0=np.sqrt(1-neff**2); q1=np.sqrt(n*n-neff**2)
    y0,y1=(q0,q1) if pol=='TE' else (q0,q1/n**2)
    d=2*np.pi/wavelength*q1*thickness
    r=(y0-y1)/(y0+y1)
    return abs((1-r*r)*np.exp(1j*d)/(1-r*r*np.exp(2j*d)))**2

def screen(D,t,wavelength=3.3,n=1.4116062):
    neff=np.sqrt(1-(2.4048255577*wavelength/(np.pi*D))**2)
    # Transmission is a wall leakage proxy, NOT fiber attenuation.
    return [float(wall(wavelength,t,neff,n,p)) for p in ('TE','TM')]

if __name__=='__main__':
    import json, unittest
    from e04 import solve,k
    class Tests(unittest.TestCase):
        def test_independent(self):
            for D in (60,100,120):
                for t in np.linspace(.65,1.05,21):
                    for p in ('TE','TM'):
                        ne=np.sqrt(1-(2.4048255577*3.3/(np.pi*D))**2)
                        self.assertAlmostEqual(wall(3.3,t,ne,1.4116062,p),independent(3.3,t,ne,1.4116062,p),places=12)
        def test_resonance(self):
            for p in ('TE','TM'):
                self.assertAlmostEqual(wall(3.3,3.3/(2*np.sqrt(1.4116062**2-.999**2)),.999,1.4116062,p),1.)
        def test_bounds(self):
            for t in np.linspace(0,4,100):
                for v in screen(100,t): self.assertTrue(0<v<=1)
        def test_matched(self):
            self.assertAlmostEqual(wall(3.3,.82,.999,1.,'TE'),1.)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    ref=solve(1,k*k-(2.4048255577/50)**2+1e-6j)
    assert ref['success'] and ref['singular_ratio']<1e-8
    rows=[dict(D=D,t=t,transmission=screen(D,t)) for D in (60,100,120) for t in (.65,.82,1.05)]
    print(json.dumps(dict(tests=result.testsRun,failures=len(result.failures)+len(result.errors),cylindrical_reference=ref,rows=rows),indent=2))
    assert result.wasSuccessful()
