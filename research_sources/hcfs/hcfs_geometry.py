"""Polygonal conforming geometry test; not a wavelength-resolved FEM mesh."""
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely import constrained_delaunay_triangles
import json
from pathlib import Path

def run(q=64):
 def disk(x,y,r): return Point(x,y).buffer(r,quad_segs=q)
 jacket=disk(0,0,159).difference(disk(0,0,134)); solids=[jacket]; lumens=[]
 for i in range(6):
  th=i*np.pi/3; R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
  x,y=R@np.array([92,0]); lumen=disk(x,y,41.18);lumens.append(lumen)
  solids.extend([disk(x,y,42).difference(lumen),Polygon(np.array([[133.6,-1],[134.5,-1],[134.5,1],[133.6,1]])@R.T)])
 silica=unary_union(solids); inner=disk(0,0,165.6); outer=disk(0,0,168.9)
 domains={'silica':silica,'gas':inner.difference(silica),'pml':outer.difference(inner)}
 pts=[]; ids={}; tris=[]; tags=[]; stats={}
 for tag,(name,g) in enumerate(domains.items(),1):
  ts=list(constrained_delaunay_triangles(g).geoms); areas=np.array([t.area for t in ts]); quality=[]
  for t in ts:
   xy=np.array(t.exterior.coords)[:3]; idx=[]
   for p in xy:
    k=tuple(p); idx.append(ids.setdefault(k,len(ids)))
   if np.linalg.det(xy[1:]-xy[0])<0: idx[1],idx[2]=idx[2],idx[1]
   tris.append(idx);tags.append(tag);quality.append(4*np.sqrt(3)*t.area/np.sum((xy-np.roll(xy,1,axis=0))**2))
  stats[name]={'triangles':len(ts),'area_um2':g.area,'area_relative_error':abs(sum(areas)-g.area)/g.area,'minimum_quality':min(quality)}
 p=np.array(list(ids)); t=np.array(tris); tags=np.array(tags); edges={}
 for tri,tag in zip(t,tags):
  for i,j in [(0,1),(1,2),(2,0)]: edges.setdefault(tuple(sorted((tri[i],tri[j]))),[]).append(int(tag))
 exterior=sum(len(v)==1 for v in edges.values()); bad=sum(len(v)>2 for v in edges.values()); interfaces=sum(len(v)==2 and v[0]!=v[1] for v in edges.values())
 out={'quad_segs':q,'vertices':len(p),'triangles':len(t),'domains':stats,'silica_connected':silica.geom_type=='Polygon','lumen_silica_overlap_um2':sum(l.intersection(silica).area for l in lumens),'area_closure_relative':abs(sum(g.area for g in domains.values())-outer.area)/outer.area,'boundary_edges':exterior,'expected_outer_edges':4*q,'nonmanifold_edges':bad,'interface_edges':interfaces,'max_edge_um':float(max(np.linalg.norm(p[i]-p[j]) for i,j in edges)),'optical_mesh_certified':False}
 np.savez_compressed(Path(__file__).parent/f'geometry_{q}.npz',points=p,triangles=t,tags=tags)
 return out
if __name__=='__main__':
 results=[run(q) for q in (32,64,128)]; print(json.dumps(results,indent=2)); Path(__file__).with_name('geometry_results.json').write_text(json.dumps(results,indent=2))
