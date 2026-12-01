from __future__ import print_function
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

CASES = {
    144: ('H5C9I_D10N', 'H5C9I_D10N_nx144_T030_H034_050'),
    192: ('H5C9I_D10M', 'H5C9I_D10M_nx192_T030_H034_050'),
}
TIMES = (0.02, 0.03, 0.034)

def geometry(path, nx):
    if not path.is_file():
        raise RuntimeError('Missing input file: ' + str(path))
    nodes = {}
    cohesive = {}
    state = None
    for raw in path.read_text(errors='replace').splitlines():
        s = raw.strip()
        if not s or s.startswith('**'):
            continue
        if s.startswith('*'):
            u = s.upper()
            state = 'node' if u == '*NODE' and not nodes else ('coh' if u.startswith('*ELEMENT, TYPE=COH3D8') else None)
            continue
        if state == 'node':
            a = [z.strip() for z in s.split(',')]
            if len(a) != 4:
                raise RuntimeError('Unexpected node record: ' + s)
            nodes[int(a[0])] = tuple(float(z) for z in a[1:])
        elif state == 'coh':
            a = [int(z.strip()) for z in s.split(',') if z.strip()]
            if len(a) != 9:
                raise RuntimeError('Unexpected COH3D8 connectivity: ' + s)
            cohesive[a[0]] = tuple(a[1:])
    if len(nodes) != (nx + 1) * 90 or len(cohesive) != nx * 4:
        raise RuntimeError('Unexpected beam/cohesive mesh: nodes=%d coh=%d' % (len(nodes), len(cohesive)))
    center = {}
    for e, conn in cohesive.items():
        xyz = [nodes[n] for n in conn]
        center[e] = tuple(sum(p[i] for p in xyz)/8.0 for i in range(3))
        if abs(center[e][1] - 2.) > 1e-7:
            raise RuntimeError('Interface is not y=2 for element %s' % e)
    return center

def read_s(value, labels):
    d = tuple(float(x) for x in value.data)
    keys = tuple(str(x).upper() for x in labels)
    if len(d) == 3:
        names = ('S33', 'S13', 'S23')
    elif len(d) == len(keys) and all(q in keys for q in ('S33','S13','S23')):
        names = keys
    else:
        raise RuntimeError('Cannot safely map cohesive S: labels=%s components=%d' % (str(keys), len(d)))
    lookup = dict(zip(names, d))
    return lookup['S33'],lookup['S13'],lookup['S23']

def save_csv(path, rows):
    if not rows:
        raise RuntimeError('No rows to save for '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def analyze(root, nx, stage):
    tag,job=CASES[nx]
    inp=root/(tag+'_MODELS')/(job+'.inp')
    odbfile=root/'results'/tag/'solver'/(job+'.odb')
    centers=geometry(inp,nx)
    print('GEOMETRY PASS:',job,'cohesive elements:',len(centers))
    if stage=='selftest': return
    if not odbfile.is_file(): raise RuntimeError('Missing ODB: '+str(odbfile))
    from odbAccess import openOdb
    odb=openOdb(str(odbfile),readOnly=True)
    try:
        if len(odb.steps)!=1: raise RuntimeError('Expected one Explicit step')
        step=odb.steps[list(odb.steps.keys())[0]]
        if not step.frames: raise RuntimeError('ODB has no frames')
        selected=[]
        for t in TIMES:
            f=min(step.frames, key=lambda fr:abs(float(fr.frameValue)-t))
            if abs(float(f.frameValue)-t) > 0.00035:
                raise RuntimeError('No field frame near %.6f; closest %.6f'%(t,float(f.frameValue)))
            selected.append((t,f))
        print('ODB frames:',len(step.frames),'field names:',list(selected[-1][1].fieldOutputs.keys()))
        if stage=='inspect':
            for wanted,frame in selected:
                print('SELECTED:',wanted,frame.frameValue,'S present:', 'S' in frame.fieldOutputs.keys())
            return
        allbins=[]
        final_elements=[]
        overlap_nodes=(1,2*(nx+1)+1,3*(nx+1))
        summary={'mesh':nx,'job':job,'source':'Abaqus Explicit ODB','elastic_only':True,
                 'damage_enabled':False,'times':[],'cohesive_element_count':len(centers),
                 'stress_convention':'COH3D8 nominal S33 normal, S13/S23 transverse shear; local element basis'}
        for target,frame in selected:
            if 'S' not in frame.fieldOutputs.keys():
                raise RuntimeError('S is absent in ODB frame %.6f'%target)
            fld=frame.fieldOutputs['S']
            byelem=defaultdict(list)
            for v in fld.values:
                eid=getattr(v,'elementLabel',None)
                if eid not in centers: continue
                nn,tt1,tt2=read_s(v,fld.componentLabels)
                if not all(math.isfinite(q) for q in (nn,tt1,tt2)):
                    raise RuntimeError('Nonfinite stress in cohesive element '+str(eid))
                byelem[eid].append((nn,tt1,tt2))
            if len(byelem) != len(centers):
                raise RuntimeError('Missing cohesive S: %d of %d elements at t=%s. Output labels: %s'%(
                    len(byelem),len(centers),target,str(fld.componentLabels)))
            byx=defaultdict(list)
            peak=(0.,None)
            for eid,arr in byelem.items():
                x,y,z=centers[eid]
                index=round(x*nx/24.0-0.5)
                if abs(x-24.0*(index+.5)/nx)>1e-5: raise RuntimeError('Unexpected axial center')
                normal=max(abs(p[0]) for p in arr)
                shear=max(math.hypot(p[1],p[2]) for p in arr)
                tensile=max(max(p[0],0) for p in arr)
                compressive=max(max(-p[0],0) for p in arr)
                byx[index].append((eid,x,z,normal,shear,tensile,compressive))
                if shear>peak[0]:peak=(shear,{'element':eid,'x_mm':x,'z_mm':z})
                if abs(target-0.034)<1e-5:
                    final_elements.append({'element':eid,'x_mm':x,'z_mm':z,
                        'max_abs_normal_MPa':normal,'max_shear_MPa':shear,
                        'max_tensile_normal_MPa':tensile,'max_compressive_normal_MPa':compressive,
                        'integration_points':len(arr)})
            for ix,pts in sorted(byx.items()):
                ss=sorted(p[4] for p in pts)
                ns=sorted(p[3] for p in pts)
                def pctl(a,q):
                    index=q*(len(a)-1);low=int(math.floor(index));high=int(math.ceil(index))
                    return a[low]*(high-index)+a[high]*(index-low) if low!=high else a[low]
                allbins.append({'nx':nx,'time_s':target,'x_mm':pts[0][1],
                    'max_shear_MPa':max(ss),'p95_shear_MPa':pctl(ss,.95),
                    'max_abs_normal_MPa':max(ns),'p95_abs_normal_MPa':pctl(ns,.95),
                    'max_tensile_normal_MPa':max(p[5] for p in pts),
                    'max_compressive_normal_MPa':max(p[6] for p in pts),
                    'width_elements':len(pts)})
            cp_intersections={}
            for name in frame.fieldOutputs.keys():
                if not str(name).upper().startswith('CPRESS'):continue
                for v in frame.fieldOutputs[name].values:
                    node=getattr(v,'nodeLabel',None)
                    if node not in overlap_nodes:continue
                    try:q=float(v.data)
                    except (TypeError,ValueError,OverflowError):continue
                    if math.isfinite(q):cp_intersections[node]=max(q,cp_intersections.get(node,0.))
            summary['times'].append({'time_s':target,'actual_frame_time_s':float(frame.frameValue),
                'kinematic_contact_boundary_overlap_nodes':list(overlap_nodes),
                'active_overlap_nodes_CPRESS_positive':sum(q>0 for q in cp_intersections.values()),
                'max_CPRESS_at_overlap_nodes_MPa':max(cp_intersections.values()) if cp_intersections else None,
                'max_cohesive_shear_MPa':peak[0],'max_cohesive_shear_location':peak[1],
                'max_abs_normal_MPa':max(max(abs(q[0]) for q in a) for a in byelem.values()),
                'cohesive_stress_points':sum(len(a) for a in byelem.values()),
                'stress_labels':list(fld.componentLabels)})
        base=root/'results'/'H5C9I_D10O'
        save_csv(base/'csv'/('D10O_nx%d_cohesive_bins.csv'%nx),allbins)
        save_csv(base/'csv'/('D10O_nx%d_cohesive_elements.csv'%nx),final_elements)
        directory=base/'summaries';directory.mkdir(parents=True,exist_ok=True)
        (directory/('D10O_nx%d_audit.json'%nx)).write_text(json.dumps(summary,indent=2))
        print('EXTRACT PASS: nx%d shear %.6g MPa'%(nx,summary['times'][-1]['max_cohesive_shear_MPa']))
    finally:
        odb.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='.')
    p.add_argument('--stage',required=True,choices=('selftest','inspect','extract'))
    p.add_argument('--models',default='144,192')
    a=p.parse_args()
    models=[int(x.strip()) for x in a.models.split(',') if x.strip()]
    if not models or any(n not in CASES for n in models):
        raise RuntimeError('Only 144 and 192 are supported')
    for n in models:analyze(Path(a.root).resolve(),n,a.stage)

if __name__=='__main__':main()
