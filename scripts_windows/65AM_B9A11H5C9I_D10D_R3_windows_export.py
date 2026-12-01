from __future__ import print_function
import argparse
import csv
import json
import re
from pathlib import Path

STEP='D10D_ELASTIC_CONTACT'
JOBS={
    '010': ('H5C9I_D10D_R3_nx48_gauge_010', 0.01),
    '050': ('H5C9I_D10D_R3_nx48_gauge_050', 0.05),
}
ROLES=('RP_LEFT','RP_LOAD','RP_RIGHT')


def labels_from_inp(path):
    lines=path.read_text(errors='replace').splitlines()
    found={}
    for i,line in enumerate(lines):
        m=re.match(r'^\*NSET\s*,\s*NSET\s*=\s*(RP_(?:LEFT|LOAD|RIGHT))\s*$',line.strip(),re.I)
        if not m: continue
        vals=[]
        for sub in lines[i+1:]:
            if sub.lstrip().startswith('*'):break
            vals.extend(int(v.strip()) for v in sub.split(',') if v.strip())
        if len(vals)!=1: raise RuntimeError('Nonunique RP label: '+line)
        found[m.group(1).upper()]=vals[0]
    if set(found)!=set(ROLES) or len(set(found.values()))!=3:
        raise RuntimeError('Missing/duplicate RPs in '+str(path))
    return found


def region_for(odb,label):
    matches=[]
    for key in odb.rootAssembly.nodeSets.keys():
        k=str(key)
        if 'REFERENCE_POINT' in k.upper() and re.search(r'(?<!\d)'+str(label)+r'\s*$',k):
            matches.append(odb.rootAssembly.nodeSets[key])
    if len(matches)!=1:raise RuntimeError('ODB reference point label %d ambiguous: %d candidates' %(label,len(matches)))
    return matches[0]


def component(output,region,label,dof0):
    v=[x for x in output.getSubset(region=region).values if x.nodeLabel==label]
    if len(v)!=1:raise RuntimeError('Reference point field missing/nonunique: %s' %label)
    return float(v[0].data[dof0])


def beam_component(output,label,dof0):
    v=[x for x in output.values if x.nodeLabel==label]
    if len(v)!=1:raise RuntimeError('Beam node field missing/nonunique: %s'%label)
    return float(v[0].data[dof0])


def pressure(frame):
    values=[]
    n=0
    for name in frame.fieldOutputs.keys():
        if not str(name).upper().startswith('CPRESS'):continue
        for v in frame.fieldOutputs[name].values:
            try:
                p=float(v.data)
            except (TypeError,ValueError):continue
            if 0<=p<1e20:
                values.append(p)
                n+=1
    return (max(values),n) if values else (None,0)


def max_reported_abs_S22(frame):
    if 'S' not in frame.fieldOutputs:return None
    a=[]
    for v in frame.fieldOutputs['S'].values:
        if v.elementLabel>3264:continue
        try:
            a.append(abs(float(v.data[1])))
        except (ValueError,TypeError,IndexError):pass
    return max(a) if a else None


def inspect_job(root,tag,write):
    from odbAccess import openOdb
    job,target=JOBS[tag]
    inp=root/'H5C9I_D10D_R3_MODELS'/(job+'.inp')
    solver=root/'results'/'H5C9I_D10D_R3'/'solver'
    odbpath=solver/(job+'.odb')
    sta=solver/(job+'.sta')
    if not inp.is_file():raise RuntimeError('Missing input: '+str(inp))
    if not odbpath.is_file():
        print('NOT RUN:',job)
        return False
    if not sta.is_file() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='replace').upper():
        print('NOT COMPLETE:',job,'check .msg and .sta; not exporting')
        return False
    labels=labels_from_inp(inp)
    odb=openOdb(str(odbpath),readOnly=True)
    try:
        if STEP not in odb.steps:raise RuntimeError('Missing step '+STEP)
        regs={k:region_for(odb,labels[k]) for k in ROLES}
        rows=[]
        for frame in odb.steps[STEP].frames:
            fo=frame.fieldOutputs
            if 'RF' not in fo or 'U' not in fo:raise RuntimeError('U or RF field unavailable')
            U,RF=fo['U'],fo['RF']
            row={'step_time':float(frame.frameValue)}
            for k in ROLES:
                row[k+'_U2_mm']=component(U,regs[k],labels[k],1)
                row[k+'_RF2_N']=component(RF,regs[k],labels[k],1)
            row['RF2_sum_N']=sum(row[k+'_RF2_N'] for k in ROLES)
            row['max_CPRESS_MPa'],row['CPRESS_samples']=pressure(frame)
            row['U2_node25_mm']=beam_component(U,25,1)
            row['U3_node25_mm']=beam_component(U,25,2)
            row['RF3_gauge_node49_N']=beam_component(RF,49,2)
            row['max_abs_U3_beam_mm']=max(abs(float(v.data[2])) for v in U.values if 1<=v.nodeLabel<=4410)
            row['max_abs_S22_reported_MPa']=max_reported_abs_S22(frame)
            rows.append(row)
        if len(rows)<2:raise RuntimeError('Insufficient frames')
        end=rows[-1]
        if abs(end['RP_LOAD_U2_mm']+target)>max(target*0.01,1e-5):
            raise RuntimeError('Wrong final U2 for %s: %.6g mm' %(job,end['RP_LOAD_U2_mm']))
        if end['max_CPRESS_MPa'] is None:
            raise RuntimeError('CPRESS not present; contact validation cannot proceed')
        if end['max_CPRESS_MPa']<=0:
            raise RuntimeError('Final CPRESS is zero; check roller contact')
        if abs(end['RP_LOAD_RF2_N'])<=1e-6:
            raise RuntimeError('Final loading reaction is zero; check roller contact')
        print('JOB',job,'nframes',len(rows),'U2',end['RP_LOAD_U2_mm'],'RF2',end['RP_LOAD_RF2_N'],
              'Pmax',end['max_CPRESS_MPa'],'force_sum',end['RF2_sum_N'],'gauge_RF3',end['RF3_gauge_node49_N'])
        if write:
            out=root/'results'/'H5C9I_D10D_R3'
            csv_dir=out/'csv';json_dir=out/'summaries'
            csv_dir.mkdir(parents=True,exist_ok=True)
            json_dir.mkdir(parents=True,exist_ok=True)
            dest=csv_dir/(job+'_history.csv')
            with dest.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
                w.writeheader();w.writerows(rows)
            (json_dir/(job+'_summary.json')).write_text(json.dumps({
                'job':job,'frames':len(rows),'target_U2_mm':-target,'final':end,'RP_labels':labels,
                'note':'Elastic-contact diagnostic only; not delamination/failure prediction'
            },indent=2))
            print('SAVED',dest)
        return True
    finally:odb.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['selftest','inspect','extract'])
    p.add_argument('--root',default='.')
    a=p.parse_args()
    if a.stage=='selftest':
        assert len(JOBS)==2
        assert len(set(x[0] for x in JOBS.values()))==2
        print('SELFTEST PASS: two distinct elastic contact jobs')
        return
    root=Path(a.root).resolve()
    completed=0
    for tag in JOBS:
        if inspect_job(root,tag,a.stage=='extract'):completed+=1
    if not completed:raise RuntimeError('No completed R3 Abaqus simulations available')
    print('COMPLETED JOBS:',completed,'of',len(JOBS))

if __name__=='__main__':main()
