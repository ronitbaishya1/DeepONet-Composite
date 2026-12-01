from __future__ import print_function
import argparse
import csv
import json
from pathlib import Path

STAGE = 'H5C9I_D10P_R5A'
OLD = 'H5C9I_D10P_R1'
JOB = OLD+'_nx144_CENTER_080'
XS = (3.5,9.0,11.5,12.5,15.0,20.5)

def fail(message):
    raise RuntimeError(message)

def parse_mesh(path):
    if not path.is_file(): fail('Missing original input: '+str(path))
    rows=path.read_text().splitlines()
    nodes={}; in_node=False; rp=None
    for i,line in enumerate(rows):
        q=line.strip()
        if not q or q.startswith('**'):continue
        if q.startswith('*'):
            u=q.upper(); in_node=(u=='*NODE' and not nodes)
            if u.startswith('*NSET, NSET=RP_LOAD'):
                rp=int(rows[i+1].strip().split(',')[0])
            continue
        if in_node:
            p=[t.strip() for t in q.split(',')]
            if len(p)==4: nodes[int(p[0])]=tuple(float(t) for t in p[1:])
    if len(nodes)!=13050 or rp is None:
        fail('Input incompatible with original nx144 healthy mesh')
    cuts=[]
    for j,x in enumerate(XS,1):
        sel=sorted((k,p) for k,p in nodes.items() if abs(p[0]-x)<1.e-6)
        if len(sel)!=90:fail('Expected 90 node labels at cut %.3f; found %d'%(x,len(sel)))
        distinct=set((round(p[1],7),round(p[2],7)) for _,p in sel)
        if len(distinct)!=85:fail('Expected cohesive duplicate coordinates retained at cut %.3f'%(x))
        for label,p in sel:
            cuts.append(dict(boundary_id=j,x_mm=x,node_label=label,y_mm=p[1],z_mm=p[2]))
    return rp,cuts

def save_csv(path,headers,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=headers)
        wr.writeheader();wr.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('selftest','inspect','extract'),required=True)
    p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).resolve()
    inp=root/(OLD+'_MODELS')/(JOB+'.inp')
    rp,cuts=parse_mesh(inp)
    print('R5A INPUT PASS: %d interfaces, %d node-label entries, 85 unique y-z locations per interface, loading RP %d'%
          (len(XS),len(cuts),rp))
    if a.stage=='selftest':return
    odbfile=root/'results'/OLD/'solver'/(JOB+'.odb')
    if not odbfile.is_file():fail('Original nx144 ODB missing: '+str(odbfile))
    from odbAccess import openOdb
    odb=openOdb(path=str(odbfile),readOnly=True)
    try:
        if 'D10P_R1_HEALTHY' not in odb.steps.keys():fail('Missing healthy step')
        step=odb.steps['D10P_R1_HEALTHY']
        print('R5A INSPECT: %d frames, end time %.6f'%(len(step.frames),step.frames[-1].frameValue))
        if a.stage=='inspect':return
        if len(step.frames)<20 or abs(float(step.frames[-1].frameValue)-.054)>.0002:
            fail('ODB incomplete or insufficient field frames')
        outroot=root/'results'/STAGE
        headers=['boundary_id','x_mm','node_label','y_mm','z_mm']
        save_csv(outroot/'csv'/'R5A_interface_node_map.csv',headers,cuts)
        cutlabels=set(int(z['node_label']) for z in cuts)
        grouped={int(z['node_label']):[] for z in cuts}
        # Nodes on different sides of a cohesive layer can share coordinates; never deduplicate labels.
        data=[]; force=[]
        for frame_i,frame in enumerate(step.frames):
            if not all(k in frame.fieldOutputs.keys() for k in ('U','RF')):
                if frame_i==0:continue
                fail('Missing U/RF in field frame %d'%frame_i)
            u={int(v.nodeLabel):tuple(float(w) for w in v.data)
               for v in frame.fieldOutputs['U'].values if hasattr(v,'nodeLabel') and
               (int(v.nodeLabel) in cutlabels or int(v.nodeLabel)==rp)}
            rf={int(v.nodeLabel):tuple(float(w) for w in v.data)
                for v in frame.fieldOutputs['RF'].values if hasattr(v,'nodeLabel') and int(v.nodeLabel)==rp}
            if rp not in u or rp not in rf:fail('RP_LOAD missing at frame '+str(frame_i))
            if len(set(u).intersection(cutlabels))!=len(cutlabels):
                fail('Missing interface nodal displacement at frame '+str(frame_i))
            t=float(frame.frameValue); disp=abs(u[rp][1]);load=abs(rf[rp][1])
            force.append(dict(frame=frame_i,time_s=t,imposed_displacement_mm=disp,load_force_N=load))
            for z in cuts:
                uid=u[int(z['node_label'])]
                data.append(dict(frame=frame_i,time_s=t,imposed_displacement_mm=disp,
                    boundary_id=z['boundary_id'],x_mm=z['x_mm'],node_label=z['node_label'],
                    y_mm=z['y_mm'],z_mm=z['z_mm'],U1_mm=uid[0],U2_mm=uid[1],U3_mm=uid[2]))
        if not data:fail('No interface reference data extracted')
        save_csv(outroot/'csv'/'R5A_interface_U_history.csv',
            ['frame','time_s','imposed_displacement_mm','boundary_id','x_mm','node_label','y_mm','z_mm','U1_mm','U2_mm','U3_mm'],data)
        save_csv(outroot/'csv'/'R5A_reference_force_history.csv',
            ['frame','time_s','imposed_displacement_mm','load_force_N'],force)
        audit={'step':STAGE,'source_job':JOB,'source_odb':str(odbfile),'scope':'Full-domain oracle boundary U; NOT coupled FE-NO solve',
               'cut_coordinates_x_mm':list(XS),'boundary_count':len(XS),
               'nodes_per_cut':90,'unique_yz_per_cut':85,'kept_duplicate_cohesive_nodes':True,
               'frames_with_data':len(force),'U_rows':len(data),
               'note':'RF at interior nodes is NOT an interface traction. Reaction at load RP only.'}
        outfile=outroot/'summaries'/'R5A_windows_export_audit.json'
        outfile.parent.mkdir(parents=True,exist_ok=True)
        outfile.write_text(json.dumps(audit,indent=2))
        print('R5A EXTRACT PASS: frames %d, interface U rows %d, output %s'%(len(force),len(data),str(outroot)))
    finally:
        odb.close()

if __name__=='__main__':main()
