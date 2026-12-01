from __future__ import print_function
import argparse, csv, json
from pathlib import Path

ROOT_TAG='H5C9I_D10P_R5B'
FULL='H5C9I_D10P_R1_nx144_CENTER_080'
XMIN=3.5
XMAX=9.0
YCUT=3.0

def fail(message): raise RuntimeError(message)

def mesh_nodes(path):
    if not path.is_file():fail('Missing original R1 input '+str(path))
    lines=path.read_text(errors='replace').splitlines()
    start=lines.index('*NODE')+1
    nodes={}
    for line in lines[start:]:
        if line.strip().startswith('*'):break
        bits=[x.strip() for x in line.split(',')]
        if len(bits)!=4:fail('Unexpected node record')
        nodes[int(bits[0])]=tuple(float(x) for x in bits[1:])
    if len(nodes)!=13050:fail('Wrong original nx144 node count')
    cut={n:(x,y,z) for n,(x,y,z) in nodes.items()
         if XMIN-1e-8<=x<=XMAX+1e-8 and abs(y-YCUT)<1e-8}
    if len(cut)!=170 or len({(x,z) for x,y,z in cut.values()})!=170:
        fail('Expected 170 upper-ply nodes on Y=3 cut; got '+str(len(cut)))
    return cut

def save(path,records):
    if not records:fail('No records')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('selftest','inspect','extract'))
    p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).resolve()
    original=root/'H5C9I_D10P_R1_MODELS'/(FULL+'.inp')
    cut=mesh_nodes(original)
    xhist=root/'H5C9I_D10P_R5B_SOURCE'/'R5A_interface_U_history.csv'
    if not xhist.is_file():fail('Missing R5A X-plane traces '+str(xhist))
    frame_meta={}
    with xhist.open(newline='') as f:
        for r in csv.DictReader(f):
            if int(r['boundary_id']) not in (1,2):continue
            k=int(r['frame']);value=(float(r['time_s']),float(r['imposed_displacement_mm']))
            if k in frame_meta and any(abs(frame_meta[k][i]-value[i])>1e-8 for i in (0,1)):
                fail('Inconsistent R5A frame')
            frame_meta[k]=value
    frames=sorted(f for f,(t,u) in frame_meta.items() if u<=0.045+1e-8)
    if len(frames)!=52 or frames!=list(range(52)):fail('Unexpected pre-onset frames')
    print('R5B X-Y source checked: Y=3 nodes=%d, frames=%d, end time=%.8g'%
          (len(cut),len(frames),frame_meta[frames[-1]][0]))
    if a.stage=='selftest':return
    odbpath=root/'results'/'H5C9I_D10P_R1'/'solver'/(FULL+'.odb')
    if not odbpath.is_file():fail('Missing full FEM ODB '+str(odbpath))
    from odbAccess import openOdb
    odb=openOdb(path=str(odbpath),readOnly=True)
    try:
        if 'D10P_R1_HEALTHY' not in odb.steps.keys():fail('Original healthy step missing')
        step=odb.steps['D10P_R1_HEALTHY']
        print('R5B Y-plane ODB: frames=%d endtime=%.8g'%(len(step.frames),step.frames[-1].frameValue))
        if a.stage=='inspect':return
        if len(step.frames)<max(frames)+1:fail('Full ODB lacks required field frames')
        records=[]
        labset=set(cut)
        for fi in frames:
            fr=step.frames[fi];t,u=frame_meta[fi]
            if abs(float(fr.frameValue)-t)>3e-6:fail('R5A/ODB time mismatch at frame '+str(fi))
            if 'U' not in fr.fieldOutputs.keys():fail('Missing U in frame '+str(fi))
            vals={int(v.nodeLabel):tuple(float(z) for z in v.data[:3]) for v in fr.fieldOutputs['U'].values
                  if hasattr(v,'nodeLabel') and int(v.nodeLabel) in labset}
            if len(vals)!=170:fail('Missing Y-plane U in frame %d, got %d'%(fi,len(vals)))
            for nid in sorted(cut):
                x,y,z=cut[nid];v=vals[nid]
                records.append(dict(frame=fi,time_s=t,imposed_displacement_mm=u,node_label=nid,
                                    x_mm=x,y_mm=y,z_mm=z,U1_mm=v[0],U2_mm=v[1],U3_mm=v[2]))
        out=root/'H5C9I_D10P_R5B_SOURCE'/'R5B_Y3_U_history.csv'
        save(out,records)
        audit={'source_odb':str(odbpath),'cut_y_mm':YCUT,'x_range_mm':[XMIN,XMAX],
               'nodes_on_y_cut':170,'frames':len(frames),'rows':len(records),
               'note':'Oracle displacement trace ONLY. Not FE-NO coupled prediction.'}
        auditp=root/'results'/ROOT_TAG/'summaries'/'R5B_Y3_export_audit.json'
        auditp.parent.mkdir(parents=True,exist_ok=True)
        auditp.write_text(json.dumps(audit,indent=2))
        print('Y-PLANE EXPORT PASS:',str(out),len(records),'rows')
    finally:odb.close()
if __name__=='__main__':main()
