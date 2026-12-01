# -*- coding: utf-8 -*-
"""R5E: Element-nodal stress -> four-node consistent face force -> cut-nodal load.
No FE simulation; reads existing full-model ODB and R5B inputs.
NOT exact Abaqus C3D8I nodal forces. Cohesive cut-edge terms omitted.
No commands in this source or a README; see chat for usage.
"""
from __future__ import print_function
import argparse,csv,json,math,re
from pathlib import Path

R1JOB='H5C9I_D10P_R1_nx144_CENTER_080'
BJOB={'X':'H5C9I_D10P_R5B_FE_LEFT_ORACLE_045','XY':'H5C9I_D10P_R5B_FE_LEFT_XY_ORACLE_045'}
TARGETS=(0.005,0.0125,0.020,0.0255)
ORIGIN=(6.25,2.,4.)
PLANE={'X':[('X_LEFT',0,3.5,-1.),('X_RIGHT',0,9.,1.)],
       'XY':[('X_LEFT',0,3.5,-1.),('X_RIGHT',0,9.,1.),('Y_TOP',1,3.,1.)]}
AREAS={'X':{'X_LEFT':32.,'X_RIGHT':32.},'XY':{'X_LEFT':24.,'X_RIGHT':24.,'Y_TOP':44.}}


def require(a,msg):
    if not a:raise RuntimeError(msg)

def readcsv(path):
    require(path.is_file(),'Missing existing R5C CSV: '+str(path))
    with path.open('r',newline='') as f:return list(csv.DictReader(f))

def savecsv(path,rows):
    require(rows,'Cannot save empty table: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sum3(a,b):return tuple(a[i]+b[i] for i in range(3))
def dot(a,b):return sum(a[i]*b[i] for i in range(3))
def norm(a):return math.sqrt(dot(a,a))
def sigma_times_n(s,n):
    return (s[0]*n[0]+s[3]*n[1]+s[4]*n[2],
            s[3]*n[0]+s[1]*n[1]+s[5]*n[2],
            s[4]*n[0]+s[5]*n[1]+s[2]*n[2])

def inp_mesh(path):
    require(path.is_file(),'Missing existing R5B input: '+str(path))
    nodes={};elements={};mode=None
    for raw in path.read_text(errors='replace').splitlines():
        s=raw.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            u=s.upper()
            if re.match(r'^\*NODE(?:\s*,|$)',u):mode='node'
            elif u.startswith('*ELEMENT') and 'TYPE=C3D8I' in u:mode='solid'
            else:mode=None
            continue
        if mode not in ('node','solid'):continue
        a=[v.strip() for v in s.split(',') if v.strip()]
        if mode=='node':
            require(len(a)>=4,'Bad node entry '+s)
            n=int(a[0]);require(n not in nodes,'Duplicate node label')
            nodes[n]=tuple(float(t) for t in a[1:4])
        else:
            require(len(a)==9,'Bad solid element entry '+s)
            e=int(a[0]);require(e not in elements,'Duplicate element label')
            elements[e]=tuple(int(n) for n in a[1:])
    require(len(nodes)>1000 and len(elements)>1000,'Unexpected R5B mesh')
    return nodes,elements

def create_faces(nodes,els,case):
    faces=[];areas={k:0. for k,_,_,_ in PLANE[case]}
    for e,conn in els.items():
        for name,ax,x0,sgn in PLANE[case]:
            ids=[n for n in conn if abs(nodes[n][ax]-x0)<1.e-7]
            if not ids:continue
            require(len(ids)==4,'Partial cut face %s e%d'%(name,e))
            d1,d2=[d for d in range(3) if d!=ax]
            mn1=min(nodes[n][d1] for n in ids);mx1=max(nodes[n][d1] for n in ids)
            mn2=min(nodes[n][d2] for n in ids);mx2=max(nodes[n][d2] for n in ids)
            A=(mx1-mn1)*(mx2-mn2)
            require(A>0,'Degenerate face')
            # preserve real Abaqus labels, including nodes coincident at cohesive interface
            face={'case':case,'cut':name,'eid':e,'ids':ids,'A':A,'normal':tuple(sgn if i==ax else 0. for i in range(3)),
                  'coords':{n:nodes[n] for n in ids},'d1':d1,'d2':d2,'low':(mn1,mn2),'high':(mx1,mx2)}
            faces.append(face);areas[name]+=A
    for cut,target in AREAS[case].items():require(abs(areas[cut]-target)<1.e-6,'Cut area mismatch %s %s'%(case,cut))
    require(len(set((f['cut'],f['eid']) for f in faces))==len(faces),'Repeated faces')
    return faces,areas

def weights(f):
    # Rectangular face: integrate N_i*(sum_j N_j * traction_j) via 2x2 Gauss.
    # Return coefficients C[i,j]=integral N_i*N_j dA, independent of node order.
    p=1./math.sqrt(3.); c={i:{j:0. for j in f['ids']} for i in f['ids']}
    corners={}
    lo,hi=f['low'],f['high'];d1=f['d1'];d2=f['d2']
    for n in f['ids']:
        s=-1. if abs(f['coords'][n][d1]-lo[0])<1e-7 else 1.
        t=-1. if abs(f['coords'][n][d2]-lo[1])<1e-7 else 1.
        corners[n]=(s,t)
    require(len(set(corners.values()))==4,'Duplicate corner topology in a solid face')
    for xi,eta in ((-p,-p),(-p,p),(p,-p),(p,p)):
        N={n:.25*(1+corners[n][0]*xi)*(1+corners[n][1]*eta) for n in f['ids']}
        for i in f['ids']:
            for j in f['ids']:c[i][j]+=.25*f['A']*N[i]*N[j]
    require(abs(sum(sum(row.values()) for row in c.values())-f['A'])<1e-8,'Face integration bad')
    return c

def face_nodal_forces(f,stress):
    w=weights(f);t={}
    for n in f['ids']:
        key=(f['eid'],n)
        require(key in stress,'Missing extrapolated solid S for element %d node %d'%key)
        t[n]=sigma_times_n(stress[key],f['normal'])
    return {i:tuple(sum(w[i][j]*t[j][k] for j in f['ids']) for k in range(3)) for i in f['ids']}

def meshes(root):
    d={}
    for case,job in BJOB.items():
        nodes,els=inp_mesh(root/'H5C9I_D10P_R5B_MODELS'/(job+'.inp'))
        faces,areas=create_faces(nodes,els,case)
        d[case]=(nodes,faces,areas)
    return d

def rf_labels(root):
    rows=readcsv(root/'results'/'H5C9I_D10P_R5C'/'csv'/'R5C_final_cut_nodal_RF_U.csv')
    out={}
    for r in rows:
        case=r['case'];n=int(r['node_label']);v=(r['cut'], tuple(float(r['RF%d_N'%i]) for i in (1,2,3)),
                   tuple(float(r['U%d_mm'%i]) for i in (1,2,3)),
                   tuple(float(r[x]) for x in ('x_mm','y_mm','z_mm')))
        require(case in BJOB,'Bad case in R5C')
        require((case,n) not in out,'R5C duplicate constrained node')
        out[case,n]=v
    for case,nodes in (('X',180),('XY',300)):
        require(sum(c==case for c,_ in out)==nodes,'Wrong R5C node count')
    return out

def reference_stress(frame,cs,eids):
    from abaqusConstants import ELEMENT_NODAL, ON
    require('S' in frame.fieldOutputs.keys(),'Full ODB field S missing')
    s=frame.fieldOutputs['S'].getSubset(elementType='C3D8I')
    require(len(s.values)>0,'No C3D8I integration-point stresses')
    t=s.getTransformedField(datumCsys=cs)
    # Abaqus extrapolates from integration points to element-local nodes.
    try:
        en=t.getSubset(position=ELEMENT_NODAL,readOnly=ON)
    except Exception as ex:
        raise RuntimeError('Abaqus could not extrapolate C3D8I stresses to ELEMENT_NODAL from this ODB. Preserve the error and do not rerun the FEM yet: '+str(ex))
    keep={};count={}
    for v in en.values:
        if not hasattr(v,'elementLabel') or not hasattr(v,'nodeLabel'):continue
        key=(int(v.elementLabel),int(v.nodeLabel))
        if key[0] not in eids:continue
        require(len(v.data)>=6,'Expected stress tensor 6 components')
        x=tuple(float(q) for q in v.data[:6]); require(all(math.isfinite(k) for k in x),'Nonfinite S')
        if key not in keep:keep[key]=[0.]*6;count[key]=0
        for j in range(6):keep[key][j]+=x[j]
        count[key]+=1
    require(keep,'No ELEMENT_NODAL extrapolated stresses; ODB output unsupported')
    require(all(count[k]==1 for k in count),'Repeated element-node stress values; change extraction logic before proceeding')
    return {k:tuple(v) for k,v in keep.items()}

def odb_open(root):
    from odbAccess import openOdb
    from abaqusConstants import CARTESIAN
    p=root/'results'/'H5C9I_D10P_R1'/'solver'/(R1JOB+'.odb')
    require(p.is_file(),'Missing original full ODB: '+str(p))
    odb=openOdb(path=str(p),readOnly=True)
    try:
        step=odb.steps[list(odb.steps.keys())[-1]]
        cs=odb.rootAssembly.DatumCsysByThreePoints(name='R5E_GLOBAL_XYZ',coordSysType=CARTESIAN,
                   origin=(0.,0.,0.),point1=(1.,0.,0.),point2=(0.,1.,0.))
        return odb,step,cs
    except:odb.close();raise

def run(root,inspect_only=False):
    M=meshes(root); rf=rf_labels(root)
    odb,step,cs=odb_open(root)
    try:
        chosen=[]
        for target in TARGETS:
            i=min(range(len(step.frames)),key=lambda j:abs(step.frames[j].frameValue-target))
            actual=float(step.frames[i].frameValue)
            require(abs(actual-target)<.0004,'No full ODB frame near t='+str(target))
            chosen.append((target,i,actual))
        all_eids=set(f['eid'] for _,fs,_ in M.values() for f in fs)
        if inspect_only:
            frame=step.frames[chosen[-1][1]]
            field=reference_stress(frame,cs,all_eids)
            missing=[(f['eid'],n) for _,fs,_ in M.values() for f in fs for n in f['ids'] if (f['eid'],n) not in field]
            require(not missing,'Missing element-nodal stress at cut faces, first '+str(missing[:3]))
            print('R5E ODB INSPECT PASS: %d frames; %d cut element-nodal stress tuples; %d ODB frames sampled'%(
                  len(step.frames),len(field),len(chosen)))
            return
        face_rows=[];nodal_rows=[];group_rows=[];physical_rows=[]
        for target,index,actual in chosen:
            stresses=reference_stress(step.frames[index],cs,all_eids)
            for case,(nodes,faces,areas) in M.items():
                # Force on an element-specific global node: include contributions from all incident cut faces.
                forces={};by_physical={}
                for f in faces:
                    Fn=face_nodal_forces(f,stresses)
                    for n,vec in Fn.items():
                        forces[n]=sum3(forces.get(n,(0.,0.,0.)),vec)
                        k=(f['cut'],n)
                        by_physical[k]=sum3(by_physical.get(k,(0.,0.,0.)),vec)
                    net=(0.,0.,0.)
                    for vec in Fn.values():net=sum3(net,vec)
                    face_rows.append(dict(case=case,cut=f['cut'],time_s=target,reference_time_s=actual,
                         element_label=f['eid'],x_mm=sum(f['coords'][j][0] for j in f['ids'])/4.,
                         y_mm=sum(f['coords'][j][1] for j in f['ids'])/4.,z_mm=sum(f['coords'][j][2] for j in f['ids'])/4.,
                         area_mm2=f['A'],FX_N=net[0],FY_N=net[1],FZ_N=net[2],
                         tX_MPa=net[0]/f['A'],tY_MPa=net[1]/f['A'],tZ_MPa=net[2]/f['A']))
                assert all((case,n) in rf for n in forces), 'Unexpected cut node not constrained in R5C'
                assert all(n in forces for c,n in rf if c==case),'R5C constrained node missing solid face force; cohesive-only nodes require special treatment'
                for n,force in sorted(forces.items()):
                    cut,RF,U,xyz=rf[case,n]
                    mom=cross(tuple(xyz[k]-ORIGIN[k] for k in range(3)),force)
                    nodal_rows.append(dict(case=case,assigned_cut=cut,time_s=target,node_label=n,
                       x_mm=xyz[0],y_mm=xyz[1],z_mm=xyz[2],F1_N=force[0],F2_N=force[1],F3_N=force[2],
                       MZ_Nmm=mom[2],is_intersection=bool(sum(1 for c,j in by_physical if j==n)>1),
                       source='global C3D8I element-nodal extrapolated S; 2x2 face quadrature'))
                for cut in areas:
                    # PHYSICAL face group vs ASSIGNED node group (R5C cut node exclusivity at intersections)
                    for grouping in ('physical_faces','R5C_assigned_nodes'):
                        seq=( [(n,v) for (c,n),v in by_physical.items() if c==cut] if grouping=='physical_faces'
                            else [(n,v) for n,v in forces.items() if rf[case,n][0]==cut] )
                        F=(0.,0.,0.);moment=(0.,0.,0.);work=0.
                        for n,v in seq:
                            F=sum3(F,v);xyz=nodes[n]
                            moment=sum3(moment,cross(tuple(xyz[k]-ORIGIN[k] for k in range(3)),v))
                            work+=dot(v,rf[case,n][2])
                        group_rows.append(dict(case=case,cut=cut,grouping=grouping,time_s=target,
                            node_count=len(seq),FX_N=F[0],FY_N=F[1],FZ_N=F[2],
                            MX_Nmm=moment[0],MY_Nmm=moment[1],MZ_Nmm=moment[2],
                            endpoint_F_dot_U_Nmm=work))
        out=root/'results'/'H5C9I_D10P_R5E'
        dest=[out/'csv'/'R5E_full_reference_nodal_forces.csv',out/'csv'/'R5E_cut_resultants.csv',
              out/'csv'/'R5E_face_tractions.csv']
        require(not any(p.exists() for p in dest),'R5E outputs already exist; back up old results before re-extracting')
        savecsv(dest[0],nodal_rows);savecsv(dest[1],group_rows);savecsv(dest[2],face_rows)
        out.joinpath('summaries').mkdir(parents=True,exist_ok=True)
        report={'stage':'R5E element-nodal stress recovery / nodal transfer audit',
         'source_odb':R1JOB,'sampled_frame_times':chosen,
         'X_only_faces':len(M['X'][1]),'XY_faces':len(M['XY'][1]),
         'full_reference_cut_nodes':{c:sum(cc==c for cc,_ in rf) for c in BJOB},
         'moment_origin_mm':ORIGIN,
         'sign_convention':'sigma times outward subdomain normal; compare same sign to R5C RF, do not fit sign',
         'limitations':['C3D8I element-nodal stress is Abaqus-extrapolated, not exact finite-element nodal force',
            'Extrapolated stress may be noisy near contact and cut corners',
            'Omitted COH3D8 forces along X cuts and inertial contributions',
            'R5C prescribed node reactions include all contributions and may differ from solid-only face forces',
            'R5C assignment of intersection nodes to a single cut is honored separately',
            'Endpoint F dot U is not accumulated boundary work or energy conservation proof',
            'This is a full-FEM-reference offline audit, NOT live FE-NO coupling']}
        (out/'summaries'/'R5E_windows_audit.json').write_text(json.dumps(report,indent=2))
        print('R5E EXTRACT PASS:',len(nodal_rows),'node forces',len(face_rows),'face rows',len(group_rows),'group rows')
    finally:odb.close()

def selftest(root):
    M=meshes(root);rf=rf_labels(root)
    a={'case':'X','cut':'X_RIGHT','eid':1,'ids':[1,2,3,4],'A':2.,
       'normal':(1.,0.,0.),'coords':{1:(0.,0.,0.),2:(0.,1.,0.),3:(0.,0.,2.),4:(0.,1.,2.)},
       'd1':1,'d2':2,'low':(0.,0.),'high':(1.,2.)}
    stress={(1,i):(10.,20.,30.,4.,5.,6.) for i in a['ids']}
    f=face_nodal_forces(a,stress)
    for x in f.values():require(max(abs(x[i]-target) for i,target in enumerate((5.,2.,2.5)))<1e-10,'Constant traction Gauss integration failed')
    for case,(_,faces,areas) in M.items():
        ns=set(n for f in faces for n in f['ids']);rs=set(n for c,n in rf if c==case)
        require(ns==rs,'%s: solid-cut nodes != RF constrained nodes (%d versus %d; uncovered %d, extra %d)'%(case,len(ns),len(rs),len(rs-ns),len(ns-rs)))
        print('R5E',case,'faces',len(faces),'cut nodes',len(ns),'area',areas)
    print('R5E SELFTEST PASS: 2x2 quadrature, geometry, labels, R5C cut mapping')

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',choices=('selftest','inspect','extract'),required=True)
    a.add_argument('--root',default='.')
    arg=a.parse_args();root=Path(arg.root).expanduser().resolve()
    if arg.stage=='selftest':selftest(root)
    else:run(root,inspect_only=arg.stage=='inspect')
if __name__=='__main__':main()
