from __future__ import print_function
"""R5F-B2A: Read-only Abaqus 2025 extraction of complete healthy 3D U and cut-plane U.
Only local scripts. Inputs/ODBs and previous R5F-B1 exports are never modified.
No traction labels are reconstructed by this script.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

SRC='H5C9I_D10P_R5F_B1'
DST='H5C9I_D10P_R5F_B2A'
STEP='D10P_R1_HEALTHY'
XS=(3.5,9.0,11.5,12.5,15.0,20.5)
EXPECTED_NODES=13050
MAX_TIME=.054

def die(s):raise RuntimeError(s)
def job(case):return SRC+'_nx144_'+case+'_080'
def srcinp(root,case):return root/(SRC+'_MODELS')/(job(case)+'.inp')
def load_design(root):
    p=root/'results'/SRC/'summaries'/'R5F_B1_design.json'
    if not p.is_file():die('Missing design manifest '+str(p))
    j=json.loads(p.read_text())
    return {r['job']:r for r in j['cases']}

def parse_nodes(path):
    if not path.is_file():die('Missing input '+str(path))
    labels=[];coords=[];state=False;already=False;rp=None
    lines=path.read_text(errors='replace').splitlines()
    for i,line in enumerate(lines):
        s=line.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            up=s.upper();state=(up=='*NODE' and not already)
            if state:already=True
            if up.startswith('*NSET, NSET=RP_LOAD'):
                rp=int(lines[i+1].strip().split(',')[0])
            continue
        if state:
            parts=[x.strip() for x in s.split(',')]
            if len(parts)!=4:die('Unexpected node record '+s)
            labels.append(int(parts[0]));coords.append([float(v) for v in parts[1:]])
    labels=np.array(labels,dtype=np.int32)
    coords=np.array(coords,dtype=np.float64)
    if len(labels)!=EXPECTED_NODES or len(np.unique(labels))!=len(labels):die('Unexpected or duplicate beam labels')
    if rp is None:die('Missing RP_LOAD set in input')
    return labels,coords,rp

def build_cuts(labels,coords):
    entries=[];all_ids=[]
    for x in XS:
        ix=np.where(np.abs(coords[:,0]-x)<1.e-6)[0]
        if len(ix)!=90:die('X cut %.2f: %d != 90 nodes'%(x,len(ix)))
        unique=set((round(coords[i,1],7),round(coords[i,2],7)) for i in ix)
        if len(unique)!=85:die('Cohesive twin-node identities not preserved at X=%.2f'%x)
        cut_id='X_%04.1f'%x
        for i in ix:
            entries.append((cut_id,int(labels[i]),int(i),*coords[i]));all_ids.append(int(i))
    yc=np.where((coords[:,0]>=3.5-1.e-6)&(coords[:,0]<=9.+1.e-6)&(np.abs(coords[:,1]-3.)<1.e-6))[0]
    if len(yc)!=170:die('Y=3.0 cut needs 170 nodes; got %d'%len(yc))
    for i in yc:
        entries.append(('Y_3.0_LEFT',int(labels[i]),int(i),*coords[i]));all_ids.append(int(i))
    uniq=np.array(sorted(set(all_ids)),dtype=np.int32)
    if len(entries)!=710 or len(uniq)!=700:die('Cut intersection count wrong (expected 710 records / 700 unique nodes)')
    return entries,uniq

def geometry_check(root,cases):
    design=load_design(root)
    ref=None
    for case in cases:
        path=srcinp(root,case);lbl,xyz,rp=parse_nodes(path)
        manifest=design.get(job(case))
        if not manifest:die('Missing case in design manifest '+case)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=manifest['input_sha256']:die('Input checksum differs from R5F-B1 design for '+case)
        entries,uniq=build_cuts(lbl,xyz)
        sig=hashlib.sha256(lbl.tobytes()+xyz.tobytes()).hexdigest()
        if ref is None:ref=sig
        elif sig!=ref:die('Meshes differ across material cases')
        print('MESH PASS',case,'nodes',len(lbl),'cut records',len(entries),'unique cut nodes',len(uniq))
    return ref

def csvwrite(path,cols,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)

def select_instance(frame,labels):
    # Abaqus U includes rigid reference points and may include different assembly instances.
    # Count unique labels for each instance and reject ambiguous 13050-label matches.
    labels_set=set(int(x) for x in labels)
    groups={}
    for v in frame.fieldOutputs['U'].values:
        if not hasattr(v,'nodeLabel') or int(v.nodeLabel) not in labels_set:continue
        inst=getattr(v,'instance',None)
        name=str(getattr(inst,'name','<assembly>'))
        group=groups.setdefault(name,set());group.add(int(v.nodeLabel))
    good=[name for name,nums in groups.items() if len(nums)==len(labels_set)]
    if len(good)!=1:die('Cannot uniquely identify beam U instance: '+str([(k,len(v)) for k,v in groups.items()]))
    return good[0]

def extract(root,case,overwrite):
    path=srcinp(root,case)
    labels,coords,rp=parse_nodes(path)
    entries,unique_cut=build_cuts(labels,coords)
    geo_sig=hashlib.sha256(labels.tobytes()+coords.tobytes()).hexdigest()
    p=root/'results'/SRC/'solver'/(job(case)+'.odb')
    if not p.is_file():die('Missing saved full-model ODB: '+str(p))
    out=root/'results'/DST
    target=out/'npz'/('R5F_B2A_'+case+'_full3D_U.npz')
    auditpath=out/'summaries'/('R5F_B2A_'+case+'_audit.json')
    if (target.exists() or auditpath.exists()) and not overwrite:
        die('R5F-B2A output exists for '+case+'; use --overwrite only if intentionally replacing')
    from odbAccess import openOdb
    odb=openOdb(path=str(p),readOnly=True)
    try:
        if STEP not in odb.steps.keys():die('Missing Abaqus step '+STEP)
        step=odb.steps[STEP]
        if len(step.frames)<80 or abs(float(step.frames[-1].frameValue)-MAX_TIME)>0.0002:
            die('ODB incomplete, observed last frame '+str(float(step.frames[-1].frameValue)))
        # Verify the first frame with U, then use the same instance for every frame.
        first=next((fr for fr in step.frames if 'U' in fr.fieldOutputs.keys()),None)
        if first is None:die('No nodal U fields in ODB')
        beam_instance=select_instance(first,labels)
        print('ODB',case,'frames',len(step.frames),'beam instance',beam_instance)
        lookup={int(v):i for i,v in enumerate(labels)}
        all_u=[];times=[];frames=[];disp=[];loads=[]
        for fi,fr in enumerate(step.frames):
            if 'U' not in fr.fieldOutputs.keys() or 'RF' not in fr.fieldOutputs.keys():
                if fi==0:
                    print('SKIP first frame without U/RF')
                    continue
                die('Missing U or RF at field frame '+str(fi))
            arr=np.empty((len(labels),3),dtype=np.float32)
            seen=np.zeros(len(labels),dtype=np.uint8)
            rp_values=[];force_values=[]
            for v in fr.fieldOutputs['U'].values:
                if not hasattr(v,'nodeLabel'):continue
                lab=int(v.nodeLabel)
                inst=str(getattr(getattr(v,'instance',None),'name','<assembly>'))
                if lab==rp:rp_values.append((inst,float(v.data[1])))
                k=lookup.get(lab)
                if k is None or inst!=beam_instance:continue
                if seen[k]:die('Duplicate U at node '+str(lab)+' at frame '+str(fi))
                seen[k]=1;arr[k,:]=v.data[:3]
            if not np.all(seen):die('Missing %d beam nodes in U frame %d'%(int(np.sum(1-seen)),fi))
            for v in fr.fieldOutputs['RF'].values:
                if hasattr(v,'nodeLabel') and int(v.nodeLabel)==rp:
                    force_values.append(float(v.data[1]))
            # Use same RP convention as successful R5F-B1 exporter; reject ambiguous differing values.
            if not rp_values or not force_values:die('Missing RP load U/RF frame '+str(fi))
            if max(v for _,v in rp_values)-min(v for _,v in rp_values)>1.e-7:
                die('Ambiguous RP U across instances')
            if max(force_values)-min(force_values)>1.e-5:die('Ambiguous RP reaction')
            all_u.append(arr);times.append(float(fr.frameValue));frames.append(fi)
            disp.append(abs(rp_values[0][1]));loads.append(abs(force_values[0]))
        if len(all_u)<80:die('Too few valid displacement field frames')
        U=np.stack(all_u,axis=0)
        times=np.array(times,dtype=np.float64)
        if np.any(np.diff(times)<=0):die('Field times not strictly increasing')
        # Compare directly against the R5F-B1 exported history as independent provenance.
        history=root/'results'/SRC/'csv'/(job(case)+'_history.csv')
        if not history.is_file():die('Missing B1 source history '+str(history))
        with history.open(newline='') as f:
            rows={int(r['frame']):r for r in csv.DictReader(f)}
        for k,(fi,t,u,f) in enumerate(zip(frames,times,disp,loads)):
            if fi not in rows:die('B1 history missing frame '+str(fi))
            r=rows[fi]
            if abs(float(r['time_s'])-t)>2.e-7:die('History/ODB time mismatch at frame '+str(fi))
            if abs(float(r['displacement_mm'])-u)>1.e-6:die('History/ODB load U mismatch at frame '+str(fi))
            if abs(float(r['force_N'])-f)>2.e-3:die('History/ODB load force mismatch at frame '+str(fi))
        out.mkdir(parents=True,exist_ok=True);target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+'.part')
        with tmp.open('wb') as fh:
            np.savez_compressed(fh,node_labels=labels,coordinates_mm=coords,
                frame_indices=np.array(frames,dtype=np.int32),times_s=times,
                imposed_displacement_mm=np.array(disp,dtype=np.float64),
                load_force_N=np.array(loads,dtype=np.float64),
                U_mm=U,cut_node_labels=labels[unique_cut],
                cut_U_mm=U[:,unique_cut,:])
        tmp.replace(target)
        # One geometry map reused across cases; no force or traction targets are invented.
        geomap=out/'csv'/'R5F_B2A_cut_node_map.csv'
        if not geomap.is_file():
            csvwrite(geomap,['cut_id','node_label','global_index','x_mm','y_mm','z_mm'],entries)
        else:
            with geomap.open(newline='') as fh:
                prev=list(csv.DictReader(fh))
            if len(prev)!=len(entries) or any(int(a['node_label'])!=b[1] or a['cut_id']!=b[0] for a,b in zip(prev,entries)):
                die('Existing cut map conflicts with this case')
        manifest=load_design(root)[job(case)]
        info=dict(case=case,job=job(case),source_odb=str(p),source_input=str(path),
            geometry_sha256=geo_sig,frames=len(frames),start_time_s=float(times[0]),
            last_time_s=float(times[-1]),beam_nodes=len(labels),unique_coordinate_count=len(set(map(tuple,coords))),
            cut_memberships=len(entries),cut_unique_nodes=len(unique_cut),
            separate_cohesive_node_labels_preserved=True,U_unit='mm',time_unit='s',
            U_npz=target.name,U_npz_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            case_parameters=manifest,maximum_abs_U_mm=float(np.max(np.abs(U))),
            limitations='Healthy elastic fields only; no verified cut tractions or post-delamination response')
        auditpath.parent.mkdir(parents=True,exist_ok=True)
        auditpath.write_text(json.dumps(info,indent=2))
        print('EXPORT PASS',case,len(frames),'frames; U shape',U.shape,'size_mb',round(target.stat().st_size/1.e6,2))
    finally:odb.close()

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--stage',choices=['selftest','inspect','extract'],required=True)
    pa.add_argument('--root',default='.')
    pa.add_argument('--cases',default='J01,J02,J03,J04,J05,J06')
    pa.add_argument('--overwrite',action='store_true')
    a=pa.parse_args();root=Path(a.root).resolve()
    cases=[x.strip().upper() for x in a.cases.split(',') if x.strip()]
    if not cases or any(x not in ['J0%d'%i for i in range(1,7)] for x in cases):die('Invalid cases')
    geometry_check(root,cases)
    if a.stage=='selftest':return
    if a.stage=='inspect':
        from odbAccess import openOdb
        for c in cases:
            p=root/'results'/SRC/'solver'/(job(c)+'.odb')
            if not p.is_file():die('Missing ODB '+str(p))
            odb=openOdb(path=str(p),readOnly=True)
            try:
                step=odb.steps[STEP]
                fr=step.frames[-1]
                print('INSPECT',c,'frames',len(step.frames),'end time',fr.frameValue,
                      'U',('U' in fr.fieldOutputs.keys()),'RF',('RF' in fr.fieldOutputs.keys()))
                if 'U' not in fr.fieldOutputs.keys() or 'RF' not in fr.fieldOutputs.keys():die('Incomplete fields')
            finally:odb.close()
        return
    for c in cases:extract(root,c,a.overwrite)

if __name__=='__main__':main()
