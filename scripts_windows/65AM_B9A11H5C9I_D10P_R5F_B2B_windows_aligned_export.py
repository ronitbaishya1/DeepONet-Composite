from __future__ import print_function
"""Read-only Abaqus 2025 ODB export: frame-aligned full 3D U, cohesive IP S and Q."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

TAG='H5C9I_D10P_R5F_B2B'
OLD='H5C9I_D10P_R5F_B1'
STEP='D10P_R1_HEALTHY'
XS=(3.5,9.0,11.5,12.5,15.0,20.5)
STRENGTH=(20.,8.,8.)     # Trial strengths; not calibrated fracture properties.

def die(s):raise RuntimeError(s)
def tag_for(c):return OLD if c.startswith('J') else TAG
def job(c):return tag_for(c)+'_nx144_'+c+'_080'
def inpath(root,c):return root/(tag_for(c)+'_MODELS')/(job(c)+'.inp')
def odbpath(root,c):return root/'results'/tag_for(c)/'solver'/(job(c)+'.odb')
def sha(b):return hashlib.sha256(b).hexdigest()

def manifest(root,c):
    path=root/'results'/tag_for(c)/'summaries'/('R5F_B1_design.json' if c.startswith('J') else 'R5F_B2B_design.json')
    if not path.is_file():die('Missing source case design '+str(path))
    rows=json.loads(path.read_text())['cases']
    found=[r for r in rows if r['job']==job(c)]
    if len(found)!=1:die('No unique manifest entry for '+c)
    return found[0]

def parse_geometry(root,c):
    path=inpath(root,c)
    if not path.is_file():die('Missing input '+str(path))
    expected=manifest(root,c)['input_sha256']
    if sha(path.read_bytes())!=expected:die('Input checksum mismatch for '+c)
    lines=path.read_text(errors='replace').splitlines()
    nodes=[];cohesives=[];node_state=False;coh_state=False;seen_nodes=False;rp=None
    for i,line in enumerate(lines):
        s=line.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            up=s.upper();node_state=(up=='*NODE' and not seen_nodes);coh_state=up.startswith('*ELEMENT, TYPE=COH3D8')
            if node_state:seen_nodes=True
            if up.startswith('*NSET, NSET=RP_LOAD'):
                rp=int(lines[i+1].strip().split(',')[0])
            continue
        if node_state:
            a=[x.strip() for x in s.split(',')]
            if len(a)!=4:die('Malformed node record '+s)
            nodes.append((int(a[0]),float(a[1]),float(a[2]),float(a[3])))
        if coh_state:
            a=[int(x.strip()) for x in s.split(',') if x.strip()]
            if len(a)!=9:die('Malformed COH3D8 record '+s)
            cohesives.append((a[0],tuple(a[1:])))
    labels=np.array([r[0] for r in nodes],dtype=np.int32)
    xyz=np.array([r[1:] for r in nodes],dtype=np.float64)
    if len(labels)!=13050 or len(np.unique(labels))!=13050 or len(cohesives)!=576:die('Wrong geometry dimensions for '+c)
    if rp is None:die('No RP_LOAD')
    eids=np.array([r[0] for r in cohesives],dtype=np.int32)
    if len(np.unique(eids))!=576:die('Duplicate cohesive IDs')
    ni={int(l):i for i,l in enumerate(labels)}
    xz=[]
    for eid,conn in cohesives:
        if any(n not in ni for n in conn):die('Cohesive connectivity not in beam nodes')
        pts=xyz[[ni[n] for n in conn]]
        xz.append((float(np.mean(pts[:,0])),float(np.mean(pts[:,2]))))
    cuts=[]
    for x in XS:
        ids=np.where(np.abs(xyz[:,0]-x)<1e-6)[0]
        if len(ids)!=90:die('Wrong cut count at X '+str(x))
        for i in ids:cuts.append(('X_%04.1f'%x,int(labels[i]),int(i)))
    ids=np.where((xyz[:,0]>=3.5-1e-6)&(xyz[:,0]<=9.+1e-6)&(np.abs(xyz[:,1]-3.)<1e-6))[0]
    if len(ids)!=170:die('Wrong Y cut count')
    for i in ids:cuts.append(('Y_3.0_LEFT',int(labels[i]),int(i)))
    unique=np.array(sorted(set(v[2] for v in cuts)),dtype=np.int32)
    if len(cuts)!=710 or len(unique)!=700:die('Unexpected cut intersections')
    return labels,xyz,eids,np.array(xz,dtype=np.float32),rp,cuts,unique

def beam_instance_for(frame,labels):
    wanted=set(map(int,labels));groups={}
    for v in frame.fieldOutputs['U'].values:
        if not hasattr(v,'nodeLabel') or int(v.nodeLabel) not in wanted:continue
        name=str(getattr(getattr(v,'instance',None),'name','<assembly>'))
        groups.setdefault(name,set()).add(int(v.nodeLabel))
    candidates=[n for n,vals in groups.items() if len(vals)==len(wanted)]
    if len(candidates)!=1:die('Beam instance ambiguity '+str([(n,len(v)) for n,v in groups.items()]))
    return candidates[0]

def stress_cohesive(v, labels):
    """Recover cohesive local S33, S13, S23 without assuming S has length 3.

    Abaqus ODB S may expose six stress components for this model. Match
    component labels when length agrees. A length-three cohesive result
    is handled in the convention used by the verified B1 exporter.
    """
    values=tuple(float(x) for x in v.data)
    names=tuple(str(x).upper().strip() for x in labels)
    needed=('S33','S13','S23')
    if len(values)==len(names) and all(k in names for k in needed):
        lookup=dict(zip(names,values))
        return tuple(lookup[k] for k in needed)
    if len(values)==3 and len(names)!=3:
        # Same fallback as the already successful R5F-B1 Windows exporter.
        # R5F-B1 max_Q per frame is cross-checked before this code saves output.
        return values
    die('Unrecognized cohesive S record: %d values; field labels=%s'%(
        len(values),str(names)))

def q_from_stress(S):
    return (np.maximum(S[...,0],0.)/STRENGTH[0])**2 + (S[...,1]/STRENGTH[1])**2 + (S[...,2]/STRENGTH[2])**2

def inspect_case(root,c):
    labels,xyz,eids,xz,rp,cuts,cut_ix=parse_geometry(root,c)
    p=odbpath(root,c)
    if not p.is_file():die('Missing completed ODB '+str(p))
    from odbAccess import openOdb
    odb=openOdb(path=str(p),readOnly=True)
    try:
        if STEP not in odb.steps.keys():die('Missing '+STEP)
        frames=odb.steps[STEP].frames
        last=frames[-1]
        if len(frames)<100 or abs(float(last.frameValue)-.054)>2.e-4:die('Incomplete run')
        if not all(x in last.fieldOutputs.keys() for x in ('U','RF','S')):die('Missing field output U/RF/S')
        beam=beam_instance_for(last,labels)
        fld=last.fieldOutputs['S']; names=tuple(fld.componentLabels)
        expected=set(map(int,eids)); seen=set(); shapes={}; instances={}
        for v in fld.values:
            eid=int(getattr(v,'elementLabel',-1))
            if eid not in expected:continue
            inst=str(getattr(getattr(v,'instance',None),'name','<assembly>'))
            k=(inst,len(v.data))
            shapes[k]=shapes.get(k,0)+1
            instances[inst]=instances.get(inst,0)+1
            if inst!=beam:continue
            ip=int(getattr(v,'integrationPoint',0))
            if ip not in (1,2,3,4):die('Unexpected cohesive IP '+str(ip))
            if (eid,ip) in seen:die('Duplicate cohesive stress at element %d IP %d'%(eid,ip))
            stress_cohesive(v,names)
            seen.add((eid,ip))
        print('ODB STRESS',c,'component labels',names,'cohesive record shapes',shapes)
        if len(seen)!=2304:
            die('Cohesive IP records for beam instance %s: %d != 2304; instances %s'%(
                beam,len(seen),str(instances)))
        print('ODB PASS',c,'frames',len(frames),'beam instance',beam,'cohesive IP',len(seen))
    finally:odb.close()

def extract_case(root,c,overwrite=False):
    labels,xyz,eids,xz,rp,cuts,cut_ix=parse_geometry(root,c)
    out=root/'results'/TAG
    target=out/'npz'/('R5F_B2B_'+c+'_aligned_U_S.npz')
    apath=out/'summaries'/('R5F_B2B_'+c+'_audit.json')
    if (target.exists() or apath.exists()) and not overwrite:die('Output exists; protect old data '+str(target))
    p=odbpath(root,c)
    if not p.is_file():die('Missing ODB '+str(p))
    from odbAccess import openOdb
    odb=openOdb(path=str(p),readOnly=True)
    try:
        if STEP not in odb.steps.keys():die('Missing step')
        step=odb.steps[STEP]
        frames=step.frames
        if len(frames)<100 or abs(float(frames[-1].frameValue)-.054)>2e-4:die('ODB incomplete')
        first=next((f for f in frames if all(k in f.fieldOutputs.keys() for k in ('U','RF','S'))),None)
        if first is None:die('No complete frame')
        beam=beam_instance_for(first,labels)
        ni={int(label):i for i,label in enumerate(labels)}
        ei={int(eid):i for i,eid in enumerate(eids)}
        uu=[];ss=[];idxs=[];tt=[];disp=[];load=[];qmax=[];eidpeak=[];ippeak=[]
        for fi,fr in enumerate(frames):
            if not all(k in fr.fieldOutputs.keys() for k in ('U','RF','S')):
                if fi==0:continue
                die('Missing U/S/RF field in frame '+str(fi))
            ar=np.zeros((len(labels),3),dtype=np.float32);seen=np.zeros(len(labels),dtype=np.uint8)
            rp_u=[];rp_f=[]
            for v in fr.fieldOutputs['U'].values:
                if not hasattr(v,'nodeLabel'):continue
                lab=int(v.nodeLabel)
                if lab==rp:rp_u.append(float(v.data[1]))
                ix=ni.get(lab)
                if ix is None:continue
                inst=str(getattr(getattr(v,'instance',None),'name','<assembly>'))
                if inst!=beam:continue
                if seen[ix]:die('Duplicate U label '+str(lab))
                ar[ix,:]=tuple(float(x) for x in v.data[:3]);seen[ix]=1
            if not np.all(seen):die('Missing %d U nodes frame %d'%(int(np.sum(1-seen)),fi))
            for v in fr.fieldOutputs['RF'].values:
                if hasattr(v,'nodeLabel') and int(v.nodeLabel)==rp:rp_f.append(float(v.data[1]))
            if not rp_u or not rp_f:die('RP U/RF absent')
            if max(rp_u)-min(rp_u)>1e-7 or max(rp_f)-min(rp_f)>1e-5:die('RP data ambiguous')
            sar=np.zeros((len(eids),4,3),dtype=np.float32)
            sseen=np.zeros((len(eids),4),dtype=np.uint8)
            sf=fr.fieldOutputs['S']
            for v in sf.values:
                e=ei.get(int(getattr(v,'elementLabel',-1)))
                if e is None:continue
                inst=str(getattr(getattr(v,'instance',None),'name','<assembly>'))
                if inst!=beam:continue
                ip=int(getattr(v,'integrationPoint',0))
                if ip not in (1,2,3,4):die('Unexpected cohesive integration point '+str(ip))
                if sseen[e,ip-1]:die('Duplicate cohesive IP record')
                sar[e,ip-1,:]=stress_cohesive(v,sf.componentLabels)
                sseen[e,ip-1]=1
            if not np.all(sseen):die('Missing %d cohesive IP records frame %d'%(int(np.sum(1-sseen)),fi))
            if not np.isfinite(ar).all() or not np.isfinite(sar).all():die('Non-finite FE fields')
            q=q_from_stress(sar)
            arg=np.unravel_index(int(np.argmax(q)),q.shape)
            uu.append(ar);ss.append(sar);idxs.append(fi);tt.append(float(fr.frameValue))
            disp.append(abs(float(rp_u[0])));load.append(abs(float(rp_f[0])))
            qmax.append(float(q[arg]));eidpeak.append(int(eids[arg[0]]));ippeak.append(int(arg[1])+1)
        times=np.asarray(tt,dtype=np.float64)
        if len(times)<100 or np.any(np.diff(times)<=0):die('Not enough aligned frames or bad time ordering')
        U=np.stack(uu);S=np.stack(ss)
        qmax=np.asarray(qmax,dtype=np.float32)
        onset=None
        j=np.where(qmax>=1)[0]
        if len(j):
            k=int(j[0]);
            if k==0:onset=float(disp[0])
            else:
                q0,q1=float(qmax[k-1]),float(qmax[k]);d0,d1=disp[k-1],disp[k]
                onset=float(d0+(1-q0)/(q1-q0)*(d1-d0)) if abs(q1-q0)>1e-12 else float(d1)
        assert len(S)==len(U)
        # Cross-check the original B1 exporter to catch component/order/instance mistakes.
        if c.startswith('J'):
            hp=root/'results'/OLD/'csv'/(job(c)+'_history.csv')
            if not hp.is_file():die('Missing original B1 history for independent Q check '+str(hp))
            with hp.open(newline='') as fh:
                byframe={int(r['frame']):r for r in csv.DictReader(fh)}
            for k,fi in enumerate(idxs):
                if fi not in byframe:die('Missing B1 history frame '+str(fi))
                old=byframe[fi]
                if (abs(float(old['time_s'])-times[k])>2e-7 or
                    abs(float(old['max_Q'])-float(qmax[k]))>1e-4 or
                    abs(float(old['force_N'])-float(load[k]))>2e-3):
                    die('Existing B1 force/Q/time disagree at case %s frame %d'%(c,fi))
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+'.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f,node_labels=labels,coordinates_mm=xyz,
                cohesive_element_labels=eids,cohesive_xz_mm=xz,cohesive_IP_labels=np.array([1,2,3,4],dtype=np.int8),
                frame_indices=np.asarray(idxs,dtype=np.int16),times_s=times,
                imposed_displacement_mm=np.asarray(disp,dtype=np.float32),reaction_force_N=np.asarray(load,dtype=np.float32),
                U_mm=U,cohesive_S_MPa=S,max_Q=qmax,
                peak_element_labels=np.asarray(eidpeak,dtype=np.int32),peak_IP_labels=np.asarray(ippeak,dtype=np.int8),
                cut_node_labels=labels[cut_ix],cut_U_mm=U[:,cut_ix,:])
        tmp.replace(target)
        energies=[]
        for region in step.historyRegions.values():
            if all(k in region.historyOutputs.keys() for k in ('ALLIE','ALLKE','ALLWK','ETOTAL')):
                energies.append(region)
        if not energies:die('Missing whole-model energy histories')
        r=energies[0]
        last=lambda k:float(r.historyOutputs[k].data[-1][1])
        ie,ke,wk,et=(last(k) for k in ('ALLIE','ALLKE','ALLWK','ETOTAL'))
        quality=dict(final_KE_over_IE_pct=(100*ke/ie if ie>1e-14 else None),
                     final_abs_ETOTAL_over_work_pct=(100*abs(et)/abs(wk) if abs(wk)>1e-14 else None))
        meta=manifest(root,c)
        info=dict(case=c,job=job(c),source_input=str(inpath(root,c)),source_odb=str(p),
            input_sha256=meta['input_sha256'],source_field_frames=len(frames),aligned_frames=len(times),
            U_shape=list(U.shape),S_shape=list(S.shape),cut_unique_nodes=len(cut_ix),
            cohesive_trial_strengths_MPa=list(STRENGTH),healthy_model=True,
            interpolated_trial_onset_mm=onset,peak_Q=float(np.max(qmax)),
            peak_xz_mm=list(map(float,xz[ei[eidpeak[int(np.argmax(qmax))]]])),
            last_imposed_displacement_mm=float(disp[-1]),energy_quality=quality,
            source_case_parameters=meta,output_npz=target.name,output_npz_sha256=sha(target.read_bytes()),
            warning='Q=1 is a trial strength threshold, NOT simulated crack initiation; post-Q>1 fields remain artificially intact.')
        apath.parent.mkdir(parents=True,exist_ok=True)
        apath.write_text(json.dumps(info,indent=2))
        # One shared cut-node-membership CSV, with each cohesive ply node preserved separately.
        cm=out/'csv'/'R5F_B2B_cut_node_map.csv'
        if not cm.is_file():
            cm.parent.mkdir(parents=True,exist_ok=True)
            with cm.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['cut_id','node_label','global_index','x_mm','y_mm','z_mm'])
                for cut,label,ind in cuts:w.writerow([cut,label,ind]+list(xyz[ind]))
        print('EXTRACT PASS',c,'frames',len(times),'U',U.shape,'S',S.shape,
              'onset_mm',onset,'Qmax',float(np.max(qmax)), 'output',str(target))
    finally:odb.close()

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',choices=['selftest','inspect','extract'],required=True)
    a.add_argument('--root',default='.')
    a.add_argument('--cases',default='J01,J02')
    a.add_argument('--overwrite',action='store_true')
    b=a.parse_args();root=Path(b.root).resolve()
    cases=[x.strip().upper() for x in b.cases.split(',') if x.strip()]
    allowed=['J%02d'%i for i in range(1,7)]+['K%02d'%i for i in range(7,13)]
    if not cases or len(set(cases))!=len(cases) or any(x not in allowed for x in cases):die('Invalid cases')
    for c in cases:
        labels,xyz,eids,xz,rp,cuts,cutix=parse_geometry(root,c)
        print('GEOMETRY PASS',c,len(labels),'nodes',len(eids),'cohesive elements',len(cutix),'cut nodes')
    if b.stage=='selftest':
        sample=np.array([[-5.,8.,0.],[20.,0.,0.]],dtype=np.float32)
        assert abs(float(q_from_stress(sample)[0])-1.)<1e-9
        assert abs(float(q_from_stress(sample)[1])-1.)<1e-9
        class Mock(object):pass
        mock=Mock();mock.data=(10.,11.,12.,13.,14.,15.)
        assert stress_cohesive(mock,('S11','S22','S33','S12','S13','S23'))==(12.,14.,15.)
        mock.data=(12.,14.,15.)
        assert stress_cohesive(mock,('S11','S22','S33','S12','S13','S23'))==(12.,14.,15.)
        assert stress_cohesive(mock,('S23','S33','S13'))==(14.,15.,12.)
        print('STRESS COMPONENT SELFTEST PASS')
        return
    for c in cases:
        if b.stage=='inspect':inspect_case(root,c)
        else:extract_case(root,c,b.overwrite)
if __name__=='__main__':main()
