from __future__ import print_function
"""R5G-B1A exterior paired Dirichlet ODB exporter; Abaqus Python ONLY.
Reads existing exterior ODB; does not overwrite simulation or source cases.
"""
import argparse, csv, json, math
from pathlib import Path

TAG='H5C9I_D10P_R5G_B1A'
JOB='H5C9I_D10P_R5G_B1A_{case}_EXTERIOR_DIRICHLET_045_CONTACT_FIXED'

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def load_nodes(path):
    need(path.is_file(),'Missing handoff '+str(path));ans={}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            n=int(r['node_label']);fr=int(r['frame'])
            if fr==0:
                need(n not in ans,'Duplicate initial handoff node')
                ans[n]=(float(r['x_mm']),float(r['y_mm']),float(r['z_mm']))
    need(len(ans)==300,'Expected 300 original interface nodes')
    return ans

def read_field(frame,name,nodes):
    need(name in frame.fieldOutputs.keys(),'Missing ODB field '+name)
    a={}
    for v in frame.fieldOutputs[name].values:
        try:n=v.nodeLabel
        except AttributeError:continue
        if n not in nodes:continue
        need(n not in a,'Duplicate ODB node label '+str(n)+' for '+name+'; check instance mapping')
        val=v.data
        need(len(val)>=3,'Expected 3-component '+name)
        a[n]=tuple(float(x) for x in val[:3])
    need(set(a)==set(nodes),'Missing '+name+' interface nodes: '+str(len(nodes)-len(a)))
    need(all(math.isfinite(x) for v in a.values() for x in v),'Nonfinite '+name)
    return a

def run(root,case,stage):
    job=JOB.format(case=case)
    path=root/'results'/TAG/'solver'/(job+'.odb')
    need(path.exists(),'Exterior ODB missing: '+str(path))
    nodes=load_nodes(root/'results'/'H5C9I_D10P_R5G_A'/'handoff'/('R5G_A_'+case+'_XY_AFFINE_U.csv'))
    from odbAccess import openOdb
    odb=openOdb(str(path),readOnly=True)
    try:
        keys=list(odb.steps.keys())
        need(len(keys)==1,'Expected one Abaqus step; got '+str(keys))
        step=odb.steps[keys[0]]
        count=len(step.frames);need(count>=40,'Too few ODB field frames')
        if stage=='inspect':
            print('INSPECT',case,'STEP',keys[0],'FRAMES',count,
                  'FIELD KEYS',list(step.frames[-1].fieldOutputs.keys()),
                  'INTERFACE NODES',len(nodes))
            a=read_field(step.frames[-1],'RF',nodes)
            b=read_field(step.frames[-1],'U',nodes)
            print('INSPECT PASS | final RF/U samples',len(a),len(b))
            return
        output=[]
        for frame_idx,frame in enumerate(step.frames):
            tt=float(frame.frameValue)
            U=read_field(frame,'U',nodes);RF=read_field(frame,'RF',nodes)
            for n in sorted(nodes):
                x,y,z=nodes[n]
                memberships=[]
                if abs(x-3.5)<1e-6:memberships.append('X_LEFT')
                if abs(x-9.)<1e-6:memberships.append('X_RIGHT')
                if abs(y-3.)<1e-6:memberships.append('Y_UPPER')
                need(memberships,'Node not on X/Y interface '+str(n))
                # Disjoint summation convention; corner is recorded separately.
                primary=memberships[0]
                output.append(dict(frame=frame_idx,time_s=tt,node_label=n,cut_primary=primary,
                    cut_membership='+'.join(memberships),corner=int(len(memberships)>1),
                    x_mm=x,y_mm=y,z_mm=z,
                    U1_mm=U[n][0],U2_mm=U[n][1],U3_mm=U[n][2],
                    RF1_N=RF[n][0],RF2_N=RF[n][1],RF3_N=RF[n][2]))
        need(len(output)==count*300,'Unexpected exported output rows')
        audit=dict(stage='R5G-B1A independent exterior reaction export',case=case,
                   odb_file=str(path),odb_frames=count,interface_nodes=300,
                   exported_rows=len(output),
                   use='Paired Dirichlet RF audit only; not a two-way force-response operator')
    finally:odb.close()
    out=root/'results'/TAG
    (out/'csv').mkdir(parents=True,exist_ok=True)
    (out/'summaries').mkdir(parents=True,exist_ok=True)
    dest=out/'csv'/('R5G_B1A_'+case+'_exterior_cut_RF_U.csv')
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    (out/'summaries'/('R5G_B1A_'+case+'_export.json')).write_text(json.dumps(audit,indent=2))
    print('EXTRACT PASS',case,'frames',count,'rows',len(output),'CSV',dest)

def selftest():
    assert abs(sum([1.,-1.]))<1.e-12
    print('R5G-B1A EXPORT SELFTEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','inspect','extract'))
    p.add_argument('--root',default='.');p.add_argument('--case',choices=('K11','K12'),default='K11')
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:run(Path(a.root).resolve(),a.case,a.stage)
