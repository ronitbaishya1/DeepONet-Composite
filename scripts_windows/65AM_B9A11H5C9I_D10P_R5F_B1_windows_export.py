from __future__ import print_function
import argparse
import csv
import json
import math
from pathlib import Path

TAG='H5C9I_D10P_R5F_B1'
SUPPORTED=['nx144_J0%d'%i for i in range(1,7)]
TN,TS,TT=20.,8.,8.   # TRIAL strengths, NOT calibrated glass-epoxy data

def fail(t):raise RuntimeError(t)

def save_csv(p,rows):
    if not rows:fail('Empty output '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def geometry(inp,nx):
    if not inp.is_file():fail('Missing '+str(inp))
    lines=inp.read_text().splitlines();nodes={};coh={};rps={};state=None
    for i,line in enumerate(lines):
        s=line.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            u=s.upper();state=None
            if u=='*NODE' and not nodes:state='nodes'
            elif u.startswith('*ELEMENT, TYPE=COH3D8'):state='coh'
            elif u.startswith('*NSET, NSET=RP_'):
                tag=u.split('NSET=')[1].split(',')[0].strip();rps[tag]=int(lines[i+1].strip().split(',')[0])
            continue
        if state=='nodes':
            q=[x.strip() for x in s.split(',')]
            if len(q)==4:nodes[int(q[0])]=tuple(float(x) for x in q[1:])
        elif state=='coh':
            q=[int(x.strip()) for x in s.split(',') if x.strip()]
            if len(q)!=9:fail('Malformed COH3D8 connectivity')
            coh[q[0]]=tuple(q[1:])
    if len(nodes)!=(nx+1)*90 or len(coh)!=nx*4:fail('Unexpected node or cohesive-element count')
    if not all(k in rps for k in ('RP_LEFT','RP_LOAD','RP_RIGHT')):fail('Missing RP sets')
    center={}
    for eid,conn in coh.items():
        xyz=[nodes[i] for i in conn]
        center[eid]=(sum(p[0] for p in xyz)/8.,sum(p[2] for p in xyz)/8.)
    sensors={}
    for y,side in [(0.,'bottom'),(4.,'top')]:
        for x in [4.,8.,12.,16.,20.]:
            target=(x,y,4.)
            dist,label=min((sum((c[k]-target[k])**2 for k in range(3)),n) for n,c in nodes.items())
            if dist>1e-7:fail('Missing exact surface sensor at '+str(target))
            sensors['%s_%02d'%(side,int(x))]=label
    return nodes,center,rps,sensors

def stress(v,labels):
    q=[float(z) for z in v.data]
    if len(q)==3 and set(str(z).upper() for z in labels)!=set(('S33','S13','S23')):
        return q[0],q[1],q[2] # verified D10O cohesive ordering for length-three fields
    d={str(k).upper():x for k,x in zip(labels,q)}
    if all(z in d for z in ('S33','S13','S23')):return d['S33'],d['S13'],d['S23']
    fail('Unrecognized cohesive S labels '+str(labels))

def qindex(tn,ts,tt):return (max(tn,0.)/TN)**2+(ts/TS)**2+(tt/TT)**2

def scalar(x):
    try:return float(x.data)
    except (TypeError,ValueError):return float(x.data[0])

def process(root,name,stage):
    nx=int(name[2:5]);job=TAG+'_'+name+'_080'
    inp=root/(TAG+'_MODELS')/(job+'.inp')
    nodes,coh,rps,sensors=geometry(inp,nx)
    print('GEOMETRY PASS',job,'nodes',len(nodes),'cohesive',len(coh))
    if stage=='selftest':return
    path=root/'results'/TAG/'solver'/(job+'.odb')
    if not path.is_file():fail('Missing ODB '+str(path))
    from odbAccess import openOdb
    odb=openOdb(path=str(path),readOnly=True)
    try:
        if 'D10P_R1_HEALTHY' not in odb.steps.keys():fail('Missing D10P_R1_HEALTHY Abaqus step')
        step=odb.steps['D10P_R1_HEALTHY']
        if len(step.frames)<3:fail('Insufficient field frames')
        tail=step.frames[-1]
        print('ODB',job,'frames',len(step.frames),'last time',tail.frameValue,'fields',list(tail.fieldOutputs.keys()))
        if stage=='inspect':return
        if abs(float(tail.frameValue)-0.054)>.00015:fail('Incomplete run')
        if not all(z in tail.fieldOutputs.keys() for z in ('S','U','RF')):fail('Missing S/U/RF fields')
        # No Abaqus initiation output requested: compute trial Q from cohesive S at each integration point.
        selected_times=[round(.0048*i,8) for i in range(11)]+[.052,.054]
        selected={min(range(len(step.frames)),key=lambda i:abs(float(step.frames[i].frameValue)-t)) for t in selected_times}
        hist=[];fieldrows=[];sensors_out=[]
        first=None;peak_entire={'q':-1.}
        for fi,frame in enumerate(step.frames):
            t=float(frame.frameValue)
            fields=frame.fieldOutputs
            if not all(z in fields.keys() for z in ('S','U','RF')):
                if fi==0:continue
                fail('Missing S/U/RF in field frame '+str(fi))
            uf={int(v.nodeLabel):tuple(float(c) for c in v.data) for v in fields['U'].values if hasattr(v,'nodeLabel')}
            rf={int(v.nodeLabel):tuple(float(c) for c in v.data) for v in fields['RF'].values if hasattr(v,'nodeLabel')}
            if rps['RP_LOAD'] not in uf or rps['RP_LOAD'] not in rf:fail('Missing load reference point U/RF')
            load_u=abs(uf[rps['RP_LOAD']][1]);load_rf=abs(rf[rps['RP_LOAD']][1])
            byelem={};maxval=-1.;best=None;valid=0
            sfield=fields['S']
            for v in sfield.values:
                eid=getattr(v,'elementLabel',None)
                if eid not in coh:continue
                tn,ts,tt=stress(v,sfield.componentLabels)
                if not all(math.isfinite(c) for c in (tn,ts,tt)):fail('Invalid stress')
                q=qindex(tn,ts,tt)
                ip=getattr(v,'integrationPoint',0)
                if q>maxval:maxval=q;best=(eid,ip,tn,ts,tt)
                if fi in selected:
                    x,z=coh[eid]
                    fieldrows.append(dict(frame=fi,time_s=t,displacement_mm=load_u,
                        element=eid,integration_point=ip,x_mm=x,z_mm=z,
                        t_normal_MPa=tn,t_shear1_MPa=ts,t_shear2_MPa=tt,Q_initiation=q))
                valid+=1
            if valid<4*len(coh):fail('Incomplete cohesive integration data: %d of >=%d'%(valid,4*len(coh)))
            if best is None:fail('No cohesive stress values')
            eid,ip,tn,ts,tt=best;x,z=coh[eid]
            row=dict(frame=fi,time_s=t,displacement_mm=load_u,force_N=load_rf,
                     max_Q=maxval,x_at_peak_mm=x,z_at_peak_mm=z,element_at_peak=eid,
                     normal_at_peak_MPa=tn,shear1_at_peak_MPa=ts,shear2_at_peak_MPa=tt)
            row['max_Abaqus_QUADSCRT']=None  # unavailable without Abaqus damage initiation/evolution
            hist.append(row)
            if maxval>peak_entire['q']:peak_entire=dict(q=maxval,time_s=t,x_mm=x,z_mm=z,displacement_mm=load_u,element=eid)
            if first is None and maxval>=1.:first=dict(time_s=t,displacement_mm=load_u,force_N=load_rf,x_mm=x,z_mm=z,element=eid,frame=fi)
            if fi in selected:
                for sid,nid in sensors.items():
                    if nid not in uf:fail('Missing displacement for sensor '+sid)
                    u=uf[nid]
                    sensors_out.append(dict(frame=fi,time_s=t,displacement_mm=load_u,
                                sensor=sid,node=nid,x_mm=nodes[nid][0],y_mm=nodes[nid][1],z_mm=nodes[nid][2],
                                U1_mm=u[0],U2_mm=u[1],U3_mm=u[2],force_N=load_rf))
        dest=root/'results'/TAG
        save_csv(dest/'csv'/(job+'_history.csv'),hist)
        save_csv(dest/'csv'/(job+'_cohesive_fields.csv'),fieldrows)
        save_csv(dest/'csv'/(job+'_sensors.csv'),sensors_out)
        # Quasi-static acceptance diagnostics from the full-model energy history.
        energies=[]
        for regname in step.historyRegions.keys():
            r=step.historyRegions[regname]
            keys=r.historyOutputs.keys()
            if all(k in keys for k in ('ALLIE','ALLKE','ALLWK','ETOTAL')):
                energies.append(r)
        if not energies:fail('Missing whole-model energy history (ALLIE/ALLKE/ALLWK/ETOTAL)')
        er=energies[0]
        ene={k:list(er.historyOutputs[k].data) for k in ('ALLIE','ALLKE','ALLWK','ETOTAL')}
        def lastval(z):return float(z[-1][1])
        ie=lastval(ene['ALLIE']);ke=lastval(ene['ALLKE']);wk=lastval(ene['ALLWK'])
        et=lastval(ene['ETOTAL'])
        quality={'final_KE_over_IE_pct':(100.*ke/ie if ie>1.e-12 else None),
                 'final_abs_ETOTAL_over_work_pct':(100.*abs(et)/abs(wk) if abs(wk)>1.e-12 else None),
                 'energy_history_present':True}
        design_file=root/'results'/TAG/'summaries'/'R5F_B1_design.json'
        if not design_file.is_file():fail('Missing R5F_B1_design.json; copy the packaged summaries folder')
        design=json.loads(design_file.read_text())
        candidates=[x for x in design['cases'] if x['job']==job]
        if len(candidates)!=1:fail('Missing unique case in R5F_B1_design.json')
        import hashlib
        raw=inp.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=candidates[0]['input_sha256']:
            fail('Input SHA256 changed since generator: '+str(inp))
        audit=dict(job=job,nx=nx,case_parameters=candidates[0],damage_evolution=False,abaqus_damage_initiation=False,offline_trial_Q=True,cohesive_trial_strengths_MPa=[TN,TS,TT],
                   energy_quality=quality,
                   source='Abaqus/Explicit ODB',frames=len(hist),field_snapshots=len(selected),
                   first_trial_initiation=first,overall_peak=peak_entire,
                   final=hist[-1],claim_limit='Threshold crossing only; not crack growth or experimental failure')
        out=dest/'summaries'/(job+'_audit.json');out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(audit,indent=2))
        print('EXPORT PASS:',job,'peak Q %.4f'%peak_entire['q'],'first Q>=1:',first)
        print('QUALITY',job,'KE/IE %',quality['final_KE_over_IE_pct'],'ETOTAL/WK %',quality['final_abs_ETOTAL_over_work_pct'])
    finally:odb.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('selftest','inspect','extract'),required=True)
    p.add_argument('--root',default='.')
    p.add_argument('--cases',default='nx144_CENTER,nx192_CENTER')
    a=p.parse_args();root=Path(a.root).resolve()
    cases=[v.strip() for v in a.cases.split(',') if v.strip()]
    if not cases or any(v not in SUPPORTED for v in cases):fail('Unknown cases '+str(cases))
    for name in cases:process(root,name,a.stage)
if __name__=='__main__':main()
