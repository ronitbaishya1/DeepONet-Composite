from __future__ import print_function
"""Generate six unchanged-physics healthy Explicit B2B cases. Source is immutable; no README."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

TAG='H5C9I_D10P_R5F_B2B'
SOURCE='H5C9I_D10P_R1_nx144_CENTER_080_REFERENCE.inp'
SOURCE_SHA='c40c0b83f2c67635e7c02bbcdd6a31a588df07519b2ddf197dc4bc93eb657f20'
E1=22620.0
G13=3100.0
# Non-repeated, jointly varied points; all within +/-5% baseline box.
CASES=[('K07',0.950,0.950),('K08',1.050,1.050),('K09',0.975,1.035),
       ('K10',1.025,0.965),('K11',0.995,1.045),('K12',1.005,0.955)]

def die(s):raise RuntimeError(s)
def sha(b):return hashlib.sha256(b).hexdigest()
def job(case):return TAG+'_nx144_'+case+'_080'

def source_data(root):
    p=root/(TAG+'_SOURCE')/SOURCE
    if not p.is_file():die('Missing source '+str(p))
    raw=p.read_bytes()
    if sha(raw)!=SOURCE_SHA:die('Reference input checksum differs; do not use altered reference')
    lines=raw.decode('utf-8').splitlines(keepends=True)
    matches=[i for i,l in enumerate(lines) if l.strip().upper()=='*MATERIAL, NAME=PLY_MAT']
    if len(matches)!=1:die('Expected one PLY_MAT')
    i=matches[0]
    if lines[i+1].strip().upper()!='*DENSITY' or lines[i+3].strip().upper()!='*ELASTIC, TYPE=ENGINEERING CONSTANTS':
        die('Unexpected material block')
    row_idx=i+4
    a=[float(x) for x in lines[row_idx].strip().split(',')]
    b=[float(x) for x in lines[row_idx+1].strip().split(',')]
    if len(a)!=8 or len(b)!=1 or abs(a[0]-E1)>1e-5 or abs(a[7]-G13)>1e-5 or abs(a[6]-6130)>1e-5:
        die('Original engineering constants do not match baseline')
    txt=''.join(lines).upper()
    if ('*DYNAMIC, EXPLICIT' not in txt or '*ELEMENT, TYPE=C3D8I' not in txt or
        '*ELEMENT, TYPE=COH3D8' not in txt or '*OUTPUT, FIELD, NUMBER INTERVAL=108' not in txt or
        '*ELEMENT OUTPUT, ELSET=COH_ALL' not in txt or 'RP_LOAD, 2, 2, -0.08' not in txt or
        '*DAMAGE INITIATION' in txt or '*DAMAGE EVOLUTION' in txt):
        die('Source is not the validated healthy Explicit input with cohesive field output')
    return lines,row_idx,a

def generate(root):
    lines,idx,row=source_data(root)
    out=[]
    for case,f1,f13 in CASES:
        change=list(row)
        change[0]=E1*f1;change[7]=G13*f13
        copy=list(lines)
        copy[idx]=', '.join('{:.10g}'.format(x) for x in change)+'\n'
        preface='** R5F-B2B '+case+' | HEALTHY | E1={:.7f} G13={:.7f} MPa | keep 108 aligned S/U intervals\n'.format(change[0],change[7])
        data=(preface+''.join(copy)).encode('utf-8')
        meta=dict(case=case,job=job(case),mesh='nx144',E1_MPa=round(change[0],6),G13_MPa=round(change[7],6),
            E1_multiplier=f1,G13_multiplier=f13,E2_MPa=10810,E3_MPa=10810,G12_MPa=6130,G23_MPa=3100,
            independent_case=True,preassigned_split='unassigned',healthy_elastic=True,
            trial_cohesive_strength_MPa=[20.,8.,8.],source_sha256=SOURCE_SHA,
            input_sha256=sha(data))
        out.append((case,data,meta))
    return out

def run(root,stage,cases):
    records=generate(root)
    models=root/(TAG+'_MODELS')
    summaries=root/'results'/TAG/'summaries'
    for c,data,meta in records:
        if c not in cases:continue
        path=models/(job(c)+'.inp')
        if stage=='build':
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() and path.read_bytes()!=data:die('Refusing to overwrite modified input '+str(path))
            if not path.exists():path.write_bytes(data)
        if not path.is_file() or path.read_bytes()!=data:die('Missing/modified '+str(path)+'; run --stage build')
        print('MODEL PASS',c,'E1',meta['E1_MPa'],'G13',meta['G13_MPa'])
    if stage=='build':
        summaries.mkdir(parents=True,exist_ok=True)
        doc=dict(stage='R5F-B2B first six of proposed expansion',source=SOURCE,source_sha256=SOURCE_SHA,
            stress_output_interval_count=108,cohesive_damage=False,trial_strengths_only=True,
            split_policy='No final split until entire design is generated; split by whole case',
            cases=[r[2] for r in records])
        for filename,bytes_ in [('R5F_B2B_design.json',json.dumps(doc,indent=2).encode('utf-8'))]:
            p=summaries/filename
            if p.exists() and p.read_bytes()!=bytes_:die('Refusing to overwrite modified manifest '+str(p))
            if not p.exists():p.write_bytes(bytes_)
        p=summaries/'R5F_B2B_design.csv'
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0][2].keys()));w.writeheader()
            for _,_,meta in records:
                m=dict(meta);m['trial_cohesive_strength_MPa']='20;8;8';w.writerow(m)
    print(stage.upper(),'PASS',len(cases))

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',choices=['build','selftest'],required=True)
    a.add_argument('--root',default='.')
    a.add_argument('--cases',default=','.join(c for c,_,_ in CASES))
    args=a.parse_args()
    cases=[c.strip().upper() for c in args.cases.split(',') if c.strip()]
    if not cases or len(cases)!=len(set(cases)) or any(c not in [v[0] for v in CASES] for c in cases):die('Invalid case names')
    run(Path(args.root).resolve(),args.stage,cases)
if __name__=='__main__':main()
