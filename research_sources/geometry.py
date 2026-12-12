"""Analytical geometry only; Python 3 standard library."""
import math, json
def geometry(D=100., t=.82, g=8., jacket=25.):
    a=D/2-g
    c=D/2+a
    j=c+a
    assert a>t>0 and g>0 and jacket>0
    centers=[(c*math.cos(i*math.pi/3),c*math.sin(i*math.pi/3)) for i in range(6)]
    gaps=[math.dist(centers[i],centers[k])-2*a for i in range(6) for k in range(i+1,6)]
    assert abs(min(gaps)-g)<1e-9
    return dict(D=D,t=t,g=g,a=a,c=c,j=j,outer=j+jacket,lumen=a-t,centers=centers,min_gap=min(gaps))
if __name__=='__main__':
    print(json.dumps(geometry(),indent=2))
    count=0
    for D in range(60,121,2):
        for ti in range(65,106,5):
            for g in range(3,16):
                geometry(D,ti/100,g)
                count+=1
    print('Grid checks:',count)
