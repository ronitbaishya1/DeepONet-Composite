# -*- coding: utf-8 -*-
from __future__ import print_function
"""R5D: Approximate stress-integrated cut forces from existing full-model ODB.
    This is NOT exact nodal force recovery, nor a live FE-NO traction exchange.
    Stress tensor is transformed to global XYZ; only C3D8I solids are integrated.
    Cohesive-element cross-cut forces and inertia/contact effects are NOT included.
    Commands are provided in the chat, not a README.
"""
import argparse,csv,json,math,re
from pathlib import Path

R1JOB='H5C9I_D10P_R1_nx144_CENTER_080'
R5BJOBS={'X':'H5C9I_D10P_R5B_FE_LEFT_ORACLE_045',
         'XY':'H5C9I_D10P_R5B_FE_LEFT_XY_ORACLE_045'}
TAG='H5C9I_D10P_R5D'
ORIGIN=(6.25,2.,4.)
TARGETS=(0.005,0.0125,0.020,0.0255)
PLANE_SPEC={'X':(('X_LEFT',0,3.5,-1.),('X_RIGHT',0,9.,1.)),
            'XY':(('X_LEFT',0,3.5,-1.),('X_RIGHT',0,9.,1.),('Y_TOP',1,3.,1.))}
AREA_EXPECTED={'X':{'X_LEFT':32.,'X_RIGHT':32.},
               'XY':{'X_LEFT':24.,'X_RIGHT':24.,'Y_TOP':44.}}

def require(ok,s):
    if not ok:raise RuntimeError(s)

def vec3(xs):return tuple(float(x) for x in xs[:3])

def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])

def parse_inp(path):
    require(path.is_file(),'Missing R5B input '+str(path))
    nodes={};elems={};mode=None
    for raw in path.read_text(errors='replace').splitlines():
        s=raw.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            u=s.upper()
            if re.match(r'^\*NODE(?:\s*,|$)',u):mode='node'
            elif u.startswith('*ELEMENT') and 'TYPE=C3D8I' in u:mode='solid'
            else:mode=None
            continue
        if mode in ('node','solid'):
            a=[v.strip() for v in s.split(',') if v.strip()]
            if mode=='node':
                require(len(a)>=4,'Bad node row '+s)
                n=int(a[0]);require(n not in nodes,'Repeated node '+str(n))
                nodes[n]=vec3(a[1:4])
            else:
                require(len(a)==9,'C3D8I element row not 8-node '+s)
                e=int(a[0]);require(e not in elems,'Repeated element '+str(e))
                elems[e]=tuple(int(n) for n in a[1:9])
    require(len(nodes)>2000 and len(elems)>1000,'Unexpected R5B mesh size')
    for e,ns in elems.items():require(all(n in nodes for n in ns),'Missing element node '+str(e))
    return nodes,elems

def build_faces(nodes,elems,case):
    out=[];areas={k:0. for k,_,_,_ in PLANE_SPEC[case]}
    for eid,ens in elems.items():
        for cut,axis,location,sign in PLANE_SPEC[case]:
            face=[n for n in ens if abs(nodes[n][axis]-location)<1e-7]
            if len(face)==0:continue
            require(len(face)==4,'Unexpected partial/degenerate face %s %d %d'%(cut,eid,len(face)))
            d1,d2=[d for d in range(3) if d!=axis]
            a=(max(nodes[n][d1] for n in face)-min(nodes[n][d1] for n in face))*\
              (max(nodes[n][d2] for n in face)-min(nodes[n][d2] for n in face))
            require(a>1e-12,'Bad face area')
            centroid=tuple(sum(nodes[n][d] for n in face)/4. for d in range(3))
            normal=[0.,0.,0.];normal[axis]=sign
            out.append(dict(case=case,cut=cut,eid=eid,ids=face,area=a,
                            xyz=centroid,normal=tuple(normal)))
            areas[cut]+=a
    for cut,goal in AREA_EXPECTED[case].items():
        require(abs(areas[cut]-goal)<1e-5,'Incorrect plane area %s %s, got %g vs %g'%(case,cut,areas[cut],goal))
    require(len(set((f['cut'],f['eid']) for f in out))==len(out),'Duplicate faces')
    return out,areas

def calc_force(s,n,area):
    # Global Abaqus 3-D tensor convention: S11,S22,S33,S12,S13,S23.
    a,b,c,d,e,f=[float(z) for z in s]
    return (area*(a*n[0]+d*n[1]+e*n[2]),
            area*(d*n[0]+b*n[1]+f*n[2]),
            area*(e*n[0]+f*n[1]+c*n[2]))

def avg_field_values(output,what):
    data={};counts={}
    for v in output.values:
        if not hasattr(v,'elementLabel'):continue
        eid=int(v.elementLabel)
        x=tuple(float(t) for t in v.data)
        require(len(x)>=6,'Unexpected '+what+' tensor length for '+str(eid))
        if eid not in data:
            data[eid]=[0.]*6;counts[eid]=0
        for j in range(6):data[eid][j]+=x[j]
        counts[eid]+=1
    for eid in data:data[eid]=tuple(x/counts[eid] for x in data[eid])
    return data

def u_map(frame,needed):
    require('U' in frame.fieldOutputs.keys(),'Full ODB frame missing U')
    ans={}
    for v in frame.fieldOutputs['U'].values:
        if not hasattr(v,'nodeLabel'):continue
        i=int(v.nodeLabel)
        if i not in needed:continue
        u=vec3(v.data)
        if i in ans:
            require(max(abs(a-b) for a,b in zip(ans[i],u))<1e-8,
                    'Node label used in multiple ODB instances: '+str(i))
        ans[i]=u
    require(set(needed).issubset(ans),'Full ODB U missing %d selected nodes'%(len(set(needed)-set(ans))))
    return ans

def savecsv(path,rows):
    require(rows,'No rows '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def meshes(root):
    data={}
    for case,job in R5BJOBS.items():
        nodes,els=parse_inp(root/'H5C9I_D10P_R5B_MODELS'/(job+'.inp'))
        faces,areas=build_faces(nodes,els,case)
        data[case]=(nodes,faces,areas)
    return data

def inspect(path):
    from odbAccess import openOdb
    from abaqusConstants import CARTESIAN
    odb=openOdb(path=str(path),readOnly=True)
    try:
        step=odb.steps[list(odb.steps.keys())[-1]]
        print('FULL ODB frames',len(step.frames),'last t',step.frames[-1].frameValue)
        frame=step.frames[-1]
        print('LAST FIELDS',list(frame.fieldOutputs.keys()))
        require('S' in frame.fieldOutputs.keys(),'Full ODB does not contain stress field S')
        s=frame.fieldOutputs['S'].getSubset(elementType='C3D8I')
        require(len(s.values)>0,'No C3D8I stresses in ODB')
        cs=odb.rootAssembly.DatumCsysByThreePoints(name='R5D_Global_XYZ',
                    coordSysType=CARTESIAN,origin=(0.,0.,0.),
                    point1=(1.,0.,0.),point2=(0.,1.,0.))
        trans=s.getTransformedField(datumCsys=cs)
        require(len(trans.values)>0,'Transformed stress has no values')
        print('GLOBAL TENSOR TRANSFORM PASS, elements in field',len(trans.values))
        return step,cs,odb
    except Exception:
        odb.close();raise

def extract(root):
    mesh=meshes(root)
    odbpath=root/'results'/'H5C9I_D10P_R1'/'solver'/(R1JOB+'.odb')
    require(odbpath.is_file(),'Original full FEM ODB missing: '+str(odbpath))
    step,cs,odb=inspect(odbpath)
    try:
        frames=step.frames
        chosen=[]
        for t in TARGETS:
            i=min(range(len(frames)),key=lambda i:abs(float(frames[i].frameValue)-t))
            actual=float(frames[i].frameValue)
            require(abs(actual-t)<.0004,'No full FEM output frame near %.6f (closest %.6f)'%(t,actual))
            chosen.append((t,i,actual))
        all_faces=[];cut_rows=[];audit={'source_full_odb':str(odbpath),'samples':chosen,
          'stress_coordinate_system':'global XYZ, using getTransformedField()',
          'limitations':['Element-averaged integration point stress approximates face traction',
            'Cohesive-element cut-edge forces not included in stress integration',
            'Reference is full FEM oracle; not a coupled FE-NO solver',
            'Nodal RF in submodel is not exact full-model traction',
            'Reference/subdomain time histories and smoothing can differ',
            'Global stress is required; abort if transformation fails'],
          'cases':{}}
        all_eids=set(f['eid'] for _,faces,_ in mesh.values() for f in faces)
        all_nids=set(n for _,faces,_ in mesh.values() for f in faces for n in f['ids'])
        for case,(_,faces,areas) in mesh.items():
            audit['cases'][case]={'faces':len(faces),'cut_areas_mm2':areas}
        for target,i,actual in chosen:
            frame=frames[i]
            s=frame.fieldOutputs['S'].getSubset(elementType='C3D8I')
            trans=s.getTransformedField(datumCsys=cs)
            tensors=avg_field_values(trans,'S')
            require(all_eids.issubset(tensors),'Missing %d selected solid elements from transformed stress ODB'%(len(all_eids-set(tensors))))
            umap=u_map(frame,all_nids)
            for case,(_,faces,areas) in mesh.items():
                summary={cut:{'F':[0.]*3,'M':[0.]*3,'faces':0,'area':0.} for cut in areas}
                for f in faces:
                    F=calc_force(tensors[f['eid']],f['normal'],f['area'])
                    pos=f['xyz'];origin=tuple(pos[d]-ORIGIN[d] for d in range(3))
                    M=cross(origin,F)
                    u=tuple(sum(umap[n][d] for n in f['ids'])/4. for d in range(3))
                    sumrow=summary[f['cut']]
                    for d in range(3):
                        sumrow['F'][d]+=F[d];sumrow['M'][d]+=M[d]
                    sumrow['faces']+=1;sumrow['area']+=f['area']
                    all_faces.append(dict(case=case,cut=f['cut'],target_time_s=target,
                        full_frame=i,reference_time_s=actual,element_label=f['eid'],
                        four_face_node_labels=';'.join(str(x) for x in f['ids']),
                        x_mm=pos[0],y_mm=pos[1],z_mm=pos[2],area_mm2=f['area'],
                        nX=f['normal'][0],nY=f['normal'][1],nZ=f['normal'][2],
                        approx_tX_MPa=F[0]/f['area'],approx_tY_MPa=F[1]/f['area'],
                        approx_tZ_MPa=F[2]/f['area'],approx_FX_N=F[0],
                        approx_FY_N=F[1],approx_FZ_N=F[2],
                        mean_U1_mm=u[0],mean_U2_mm=u[1],mean_U3_mm=u[2],
                        traction_times_U_area_Nmm=sum(F[d]*u[d] for d in range(3)),
                        method='global transformed C3D8I element-mean S times undeformed face area'))
                for cut,vals in summary.items():
                    require(abs(vals['area']-areas[cut])<1e-7,'Area mismatch '+case+cut)
                    cut_rows.append(dict(case=case,cut=cut,target_time_s=target,
                        reference_time_s=actual,full_frame=i,
                        num_solid_faces=vals['faces'],face_area_mm2=vals['area'],
                        approx_FX_N=vals['F'][0],approx_FY_N=vals['F'][1],approx_FZ_N=vals['F'][2],
                        approx_MX_Nmm=vals['M'][0],approx_MY_Nmm=vals['M'][1],approx_MZ_Nmm=vals['M'][2],
                        moment_origin_x_mm=ORIGIN[0],moment_origin_y_mm=ORIGIN[1],moment_origin_z_mm=ORIGIN[2],
                        method='element-mean global stress integration; solid faces only'))
        out=root/'results'/TAG
        require(not (out/'csv'/'R5D_full_reference_face_traction_approx.csv').exists(),
                'R5D output exists; back it up before explicitly regenerating')
        savecsv(out/'csv'/'R5D_full_reference_face_traction_approx.csv',all_faces)
        savecsv(out/'csv'/'R5D_full_reference_cut_resultants_approx.csv',cut_rows)
        (out/'summaries').mkdir(parents=True,exist_ok=True)
        (out/'summaries'/'R5D_export_audit.json').write_text(json.dumps(audit,indent=2))
        print('EXTRACT PASS',len(all_faces),'face rows',len(cut_rows),'cut resultant rows',out)
    finally:odb.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','inspect','extract'));p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).expanduser().resolve()
    mesh=meshes(root)
    for case,(nodes,faces,areas) in mesh.items():print('GEOMETRY',case,'nodes',len(nodes),'faces',len(faces),'areas',areas)
    if a.stage=='selftest':
        assert calc_force((10,20,30,4,5,6),(1,0,0),2)==(20.,8.,10.)
        assert cross((1,0,0),(0,2,0))==(0,0,2)
        assert len(mesh['XY'][1])>len(mesh['X'][1])//2
        print('R5D SELFTEST PASS: faces, areas, traction tensor and moments')
    elif a.stage=='inspect':
        path=root/'results'/'H5C9I_D10P_R1'/'solver'/(R1JOB+'.odb')
        require(path.is_file(),'Missing full ODB '+str(path))
        _,_,odb=inspect(path);odb.close()
    else:extract(root)
if __name__=='__main__':main()
