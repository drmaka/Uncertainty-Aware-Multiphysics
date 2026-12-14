import numpy as np,json
from pathlib import Path
P=Path(__file__).parent

def refine(p,t,tags,scale=6,cap=250000):
    # Global edge marks; split each incident triangle consistently.
    for step in range(20):
        edges=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=2)
        lens=np.linalg.norm(p[edges[:,:,0]]-p[edges[:,:,1]],axis=2)
        cent=p[t].mean(axis=1); rad=np.linalg.norm(cent,axis=1)
        lim=np.where(tags==1,np.where(rad<134,.82/scale,2.),np.where(tags==3,1.5,4.))
        marked=np.unique(edges[lens>lim[:,None]],axis=0)
        if not len(marked):break
        if len(t)+2*len(marked)>cap:break
        mids={tuple(e):len(p)+i for i,e in enumerate(marked)}
        p=np.vstack((p,p[marked].mean(axis=1))); tt=[]; mm=[]
        for tri,tag,ee in zip(t,tags,edges):
            a,b,c=map(int,tri); m=[mids.get(tuple(e)) for e in ee]; n=sum(x is not None for x in m)
            if n==0: sub=[(a,b,c)]
            elif n==3:
                u,v,w=m;sub=[(a,u,w),(u,b,v),(w,v,c),(u,v,w)]
            else:
                # Rotate so first edge is marked, and for two marks second is marked.
                j=next(j for j in range(3) if m[j] is not None and (n==1 or m[(j+1)%3] is not None)); a,b,c=np.roll(tri,-j);u,v,w=np.roll(np.array(m,dtype=object),-j)
                sub=[(a,u,c),(u,b,c)] if n==1 else [(u,b,v),(a,u,v),(a,v,c)]
            tt.extend(sub);mm.extend([tag]*len(sub))
        t=np.array(tt);tags=np.array(mm)
    return p,t,tags

def stats(p,t,tags,scale):
    e=np.sort(t[:,[[0,1],[1,2],[2,0]]],axis=2); l=np.linalg.norm(p[e[:,:,0]]-p[e[:,:,1]],axis=2); x=p[t];d=x[:,1:]-x[:,:1]; area=(d[:,0,0]*d[:,1,1]-d[:,0,1]*d[:,1,0])/2; q=4*np.sqrt(3)*area/(l*l).sum(1); _,counts=np.unique(e.reshape(-1,2),axis=0,return_counts=True)
    return dict(vertices=len(p),triangles=len(t),nonmanifold=int(sum(counts>2)),min_area=float(area.min()),min_quality=float(q.min()),median_quality=float(np.median(q)),domains={str(k):dict(max_edge=float(l[tags==k].max()),target=float(v*scale),fraction_passing=float(np.mean(l[tags==k].max(1)<=v*scale))) for k,v in [(1,.82/6),(2,.55),(3,.33)]})
