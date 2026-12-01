from __future__ import print_function
import argparse
import bisect
import csv
import json
import math
import re
from pathlib import Path

TAG='H5C9I_D10K'
STEP='D10D_ELASTIC_CONTACT'
ENERGIES=('ALLWK','ALLIE','ALLSE','ALLAE','ALLCD','ALLCCDW','ALLCCE','ALLCCSD','ALLFD','ALLSD','ETOTAL')
CASES={'nx192_original_energy':192,'nx192_center_gauge':192,
       'nx144_center_gauge':144,'nx192_fine_step':192}


def model(root,case):
    if case not in CASES:raise RuntimeError('Unknown case '+case)
    job=TAG+'_'+case+'_050'
    return job,root/(TAG+'_MODELS')/(job+'.inp'),root/'results'/TAG/'solver'/(job+'.odb')


def mesh(inp,nx):
    if not inp.is_file():raise RuntimeError('Missing model: '+str(inp))
    nodes={};sets={};inbeam=False;beamdone=False
    lines=inp.read_text().splitlines()
    for i,line in enumerate(lines):
        s=line.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            if s.upper()=='*NODE' and not beamdone:
                inbeam=True
                continue
            if inbeam:beamdone=True
            inbeam=False
            m=re.match(r'^\*NSET,\s*NSET=(RP_(?:LEFT|RIGHT|LOAD))\s*$',s,re.I)
            if m:
                j=i+1
                while j<len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith('**')):j+=1
                sets[m.group(1).upper()]=int(lines[j].split(',')[0])
            continue
        if inbeam:
            p=s.split(',')
            if len(p)!=4:raise RuntimeError('Unexpected node line '+s)
            nodes[int(p[0])]=tuple(float(z) for z in p[1:])
    if len(nodes)!=(nx+1)*90:raise RuntimeError('Wrong beam node count')
    if set(sets)!=set(('RP_LEFT','RP_RIGHT','RP_LOAD')):raise RuntimeError('Missing RPs '+str(sets))
    wanted={}
    for z in (0.,4.,8.):
        key=(12.,4.,z)
        hits=[n for n,xyz in nodes.items() if all(abs(a-b)<1e-6 for a,b in zip(xyz,key))]
        if len(hits)!=1:raise RuntimeError('Missing/duplicate top width node '+str(key))
        wanted['TOP_Z%d'%int(z)]=hits[0]
    return nodes,sets,wanted


def energy_region(step):
    options=[]
    for k in step.historyRegions.keys():
        reg=step.historyRegions[k]
        keys=list(reg.historyOutputs.keys())
        score=sum(x in keys for x in ENERGIES)
        if score:options.append((score,str(k),reg))
    if not options:return None,None
    options.sort(key=lambda x:x[0],reverse=True)
    return options[0][1],options[0][2]


def as_energy_samples(region):
    if region is None:return {}
    out={}
    keys=region.historyOutputs.keys()
    for name in ENERGIES:
        if name in keys:
            out[name]=[(float(t),float(y)) for t,y in region.historyOutputs[name].data]
    return out


def value_at(data,time):
    if not data:return ''
    times=[q[0] for q in data]
    i=bisect.bisect_left(times,time)
    near=[j for j in (i-1,i) if 0<=j<len(data)]
    if not near:return ''
    j=min(near,key=lambda a:abs(times[a]-time))
    if abs(times[j]-time)>1e-5:return ''
    return data[j][1]


def fields(frame,sets,wanted,nodes):
    allfields=frame.fieldOutputs
    if 'U' not in allfields.keys() or 'RF' not in allfields.keys():raise RuntimeError('U/RF missing')
    sample=set(wanted.values())|set(sets.values())
    u={v.nodeLabel:tuple(float(a) for a in v.data) for v in allfields['U'].values if v.nodeLabel in sample}
    rf={v.nodeLabel:tuple(float(a) for a in v.data) for v in allfields['RF'].values if v.nodeLabel in sets.values()}
    if not sample.issubset(set(u)) or not set(sets.values()).issubset(set(rf)):
        raise RuntimeError('Missing sampled U/RF node labels in ODB')
    for idx in wanted.values():
        if len(u[idx])<3:raise RuntimeError('U vector missing component 3')
    force={role:rf[n][1] for role,n in sets.items()}
    pressure={}
    for k in allfields.keys():
        if not str(k).upper().startswith('CPRESS'):continue
        for v in allfields[k].values:
            n=getattr(v,'nodeLabel',None)
            if n not in nodes:continue
            try:q=float(v.data)
            except (TypeError,ValueError,OverflowError):continue
            if not math.isfinite(q) or q<=0 or q>1e15:continue
            pressure[n]=max(q,pressure.get(n,0))
    values=[q for q in pressure.values()]
    left=u[wanted['TOP_Z0']][2];right=u[wanted['TOP_Z8']][2]
    return dict(U2_load_mm=u[sets['RP_LOAD']][1],RF2_load_N=force['RP_LOAD'],
                RF2_left_N=force['RP_LEFT'],RF2_right_N=force['RP_RIGHT'],
                RF2_sum_N=sum(force.values()),
                U3_top_z0_mm=left,U3_top_z4_mm=u[wanted['TOP_Z4']][2],
                U3_top_z8_mm=right,
                U3_width_even_mm=(left+right)/2.0,U3_width_odd_mm=(right-left)/2.0,
                top_U2_edge_difference_mm=u[wanted['TOP_Z8']][1]-u[wanted['TOP_Z0']][1],
                active_contact_nodes=len(values),max_CPRESS_MPa=max(values) if values else 0.)


def run(root,case,stage):
    nx=CASES[case]
    job,inp,odbfile=model(root,case)
    nodes,sets,wanted=mesh(inp,nx)
    if stage=='selftest':
        print('SELFTEST PASS',job,len(nodes),'beam nodes',sets,'ODB exists',odbfile.is_file())
        return
    if not odbfile.is_file():raise FileNotFoundError('Missing ODB '+str(odbfile))
    from odbAccess import openOdb
    odb=openOdb(path=str(odbfile),readOnly=True)
    try:
        if STEP not in odb.steps.keys():raise RuntimeError('Missing step '+STEP)
        step=odb.steps[STEP]
        frames=step.frames
        if len(frames)<3:raise RuntimeError('Insufficient field frames')
        region_name,eregion=energy_region(step)
        energy=as_energy_samples(eregion)
        print('ODB',job,'field frames',len(frames),'last',frames[-1].frameValue,
              'energy region',region_name,'energy variables',sorted(energy))
        if stage=='inspect':return
        if abs(float(frames[-1].frameValue)-1.0)>1e-5:raise RuntimeError('ODB incomplete')
        if any(x not in energy for x in ('ALLIE','ALLWK','ALLCCDW','ETOTAL')):
            raise RuntimeError('Required energy output missing; inspect Abaqus .dat/.msg')
        rows=[]
        for frame in frames:
            t=float(frame.frameValue)
            row={'step_time':t}
            row.update(fields(frame,sets,wanted,nodes))
            for e in ENERGIES:row[e]=value_at(energy.get(e),t)
            wk=row['ALLWK'];ie=row['ALLIE'];dw=row['ALLCCDW'];total=row['ETOTAL']
            if any(v=='' for v in (wk,ie,dw,total)):
                raise RuntimeError('Energy histories cannot be matched to field time '+str(t))
            row['work_minus_internal_Nmm']=wk-ie
            row['raw_gap_pct']=100*(wk-ie)/max(abs(wk),1e-12)
            row['contact_work_pct']=100*abs(dw)/max(abs(wk),1e-12)
            row['total_energy_residual_pct']=100*abs(total)/max(abs(wk),1e-12)
            row['delta_force_N']=abs(row['RF2_load_N'])-abs(rows[-1]['RF2_load_N']) if rows else ''
            rows.append(row)
        if abs(rows[-1]['U2_load_mm']+.05)>5e-4:raise RuntimeError('Incorrect imposed displacement')
        if abs(rows[-1]['RF2_load_N'])<.01:raise RuntimeError('No load force')
        result=root/'results'/TAG
        csv_file=result/'csv'/(job+'_history.csv')
        csv_file.parent.mkdir(parents=True,exist_ok=True)
        with csv_file.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            writer.writeheader();writer.writerows(rows)
        event=[r for r in rows if .041<=abs(r['U2_load_mm'])<=.046]
        summary={
          'case':case,'job':job,'nx':nx,'field_frames':len(rows),
          'source':'Abaqus ODB history, not simulated values',
          'energy_region':region_name,'energy_variables':sorted(energy),
          'final':rows[-1],
          'event_max_even_U3_mm':max([abs(r['U3_width_even_mm']) for r in event] or [0]),
          'event_max_raw_gap_pct':max([abs(r['raw_gap_pct']) for r in event] or [0]),
          'event_max_contact_work_pct':max([r['contact_work_pct'] for r in event] or [0]),
          'negative_force_increments':sum(1 for r in rows[1:] if isinstance(r['delta_force_N'],float) and r['delta_force_N'] < -1e-4),
          'note':'ALLCCDW and ETOTAL are whole-model Abaqus energy histories. CPRESS is nodal diagnostic, not force.'}
        s=result/'summaries'/(job+'_audit.json')
        s.parent.mkdir(parents=True,exist_ok=True);s.write_text(json.dumps(summary,indent=2))
        print('EXTRACT PASS',job,'RF2',rows[-1]['RF2_load_N'],'gap%',rows[-1]['raw_gap_pct'],
              'ALLCCDW',rows[-1]['ALLCCDW'],'ETOTAL',rows[-1]['ETOTAL'])
    finally:odb.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--stage',required=True,choices=['selftest','inspect','extract'])
    p.add_argument('--cases',default='nx192_original_energy,nx192_center_gauge,nx144_center_gauge')
    a=p.parse_args();cases=[x.strip() for x in a.cases.split(',') if x.strip()]
    if not cases or any(x not in CASES for x in cases):raise RuntimeError('Available '+','.join(CASES))
    for case in cases:run(Path(a.root).resolve(),case,a.stage)

if __name__=='__main__':main()
