"""Gmsh 4.x, geometry in micrometres. Run: python fiber_mesh.py --level 0"""
import argparse, math, json
from pathlib import Path
import gmsh
import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--level",type=int,choices=[0,1,2],default=0)
    ap.add_argument("--out",default="fiber_mesh")
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    D,t,g,N,jacket,lam=100.,.82,8.,6,25.,3.3
    a=(D*math.sin(math.pi/N)-g)/(2*(1-math.sin(math.pi/N)))
    c=D/2+a; j=c+a; outer=j+jacket
    buffer=outer+3*lam; edge=buffer+2*lam
    scale=1.5**args.level
    gmsh.initialize()
    try:
        gmsh.model.add("six_capillary")
        o=gmsh.model.occ
        def disk(x,y,r): return (2,o.addDisk(x,y,0,r,r))
        def annulus(x,y,ro,ri):
            return o.cut([disk(x,y,ro)],[disk(x,y,ri)])[0]
        silica=annulus(0,0,outer,j)
        for k in range(N):
            theta=2*math.pi*k/N
            x,y=c*math.cos(theta),c*math.sin(theta)
            silica+=annulus(x,y,a,a-t)
            bridge=o.addRectangle(j-.4,-1,0,.9,2)
            o.rotate([(2,bridge)],0,0,0,0,0,1,theta)
            silica.append((2,bridge))
        silica=o.fuse([silica[0]],silica[1:])[0]
        gas=o.cut([disk(0,0,buffer)],silica,removeTool=False)[0]
        pml=[]
        origin=o.addPoint(0,0,0)
        ip=[]; op=[]
        for k in range(4):
            theta=k*math.pi/2
            ip.append(o.addPoint(buffer*math.cos(theta),buffer*math.sin(theta),0))
            op.append(o.addPoint(edge*math.cos(theta),edge*math.sin(theta),0))
        radial=[o.addLine(ip[k],op[k]) for k in range(4)]
        for k in range(4):
            m=(k+1)%4
            ia=o.addCircleArc(ip[k],origin,ip[m])
            oa=o.addCircleArc(op[k],origin,op[m])
            pml.append((2,o.addPlaneSurface([o.addCurveLoop([radial[k],oa,-radial[m],-ia])])))
        inputs=silica+gas+pml
        _,mapping=o.fragment(silica,gas+pml)
        o.synchronize()
        groups={}
        for name,lo,hi,tag in [("silica",0,len(silica),1),("gas",len(silica),len(silica)+len(gas),2),("pml",len(silica)+len(gas),len(inputs),3)]:
            ids=sorted({v for m in mapping[lo:hi] for d,v in m if d==2})
            assert ids,name
            groups[name]=ids
            gmsh.model.addPhysicalGroup(2,ids,tag)
            gmsh.model.setPhysicalName(2,tag,name)
        all_surfaces=[v for d,v in gmsh.model.getEntities(2)]
        assert sorted(sum(groups.values(),[]))==sorted(all_surfaces),"Material tags overlap or omit surfaces"
        areas={name:sum(o.getMass(2,v) for v in ids) for name,ids in groups.items()}
        assert abs(sum(areas.values())/(math.pi*edge**2)-1)<1e-7
        walls=sorted({v for d,v in gmsh.model.getBoundary([(2,v) for v in groups["silica"]],combined=False,oriented=False) if d==1})
        exterior=[]
        for d,v in gmsh.model.getBoundary([(2,v) for v in groups["pml"]],combined=True,oriented=False):
            if d==1 and abs(o.getMass(1,v)-math.pi*edge/2)<1e-5: exterior.append(v)
        assert len(exterior)==4,"Outer PML boundary not identified"
        gmsh.model.addPhysicalGroup(1,exterior,4)
        gmsh.model.setPhysicalName(1,4,"outer_boundary")
        hwall=t/(6*scale); hgas=lam/(6*scale); hpml=2*lam/(10*scale)
        f=gmsh.model.mesh.field
        fields=[]
        for tag,(name,h) in enumerate([("silica",.095),("gas",.35),("pml",.45)],10):
            f.add("Constant",tag)
            f.setNumbers(tag,"SurfacesList",groups[name])
            f.setNumber(tag,"VIn",h/scale)
            f.setNumber(tag,"VOut",1e6)
            f.setNumber(tag,"IncludeBoundary",1)
            fields.append(tag)
        f.add("Min",20); f.setNumbers(20,"FieldsList",fields); f.setAsBackgroundMesh(20)
        gmsh.option.setNumber("Mesh.MeshSizeMin",.04/scale)
        gmsh.option.setNumber("Mesh.MeshSizeMax",.45/scale)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary",0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints",0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature",0)
        gmsh.option.setNumber("Mesh.Algorithm",6)
        gmsh.option.setNumber("Mesh.Binary",1)
        for surf in groups["pml"]:
            curves=gmsh.model.getBoundary([(2,surf)],oriented=False)
            assert len(curves)==4
            for _,curve in curves:
                length=o.getMass(1,curve)
                count=math.ceil(edge*math.pi/2/.30*scale)+1 if length>100 else math.ceil(20*scale)+1
                gmsh.model.mesh.setTransfiniteCurve(curve,count)
            gmsh.model.mesh.setTransfiniteSurface(surf)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        tags,coords,_=gmsh.model.mesh.getNodes()
        types,etags,conn=gmsh.model.mesh.getElements(2)
        assert list(types)==[9],"Expected quadratic triangles"
        ids=etags[0]; quality=np.asarray(gmsh.model.mesh.getElementQualities(ids,"minSICN"))
        assert np.all(np.isfinite(quality)) and quality.min()>0
        stats=dict(level=args.level,units="um",nodes=len(tags),triangles=len(ids),quality_min=float(quality.min()),quality_p01=float(np.quantile(quality,.01)),quality_median=float(np.median(quality)),target_wall_size=hwall,target_bulk_size=min(hgas,hpml),material_area_um2=areas,outer_radius_um=outer,pml_start_um=buffer,pml_end_um=edge,wall_resolution="Target only; independent cross-wall element count required",pml_resolution="Mapped sector target; independent radial audit required")
        gmsh.write(str(out/"fiber.msh"))
        (out/"mesh_stats.json").write_text(json.dumps(stats,indent=2))
        print(json.dumps(stats,indent=2))
    finally:
        gmsh.finalize()

if __name__=="__main__":
    main()
