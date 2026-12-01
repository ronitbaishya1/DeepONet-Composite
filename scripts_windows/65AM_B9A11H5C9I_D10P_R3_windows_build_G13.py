from __future__ import print_function
"""D10P-R3: generate healthy G13 LOW/HIGH jobs from the validated R1 nx144 CENTER.
Only the eighth engineering elastic constant (local G13) changes; the rest of the
geometry, contact, hold amplitude, cohesive stiffness, step, and outputs are kept.
These are +/-5% sensitivity tests, not neural-operator training data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

PREFIX='H5C9I_D10P_R1'
CASES={'nx144_G13_LOW':0.95,'nx144_G13_HIGH':1.05}
REF=[22620.,10810.,10810.,.3,.3,.4,6130.,3100.,3100.]

def fail(msg):raise RuntimeError(msg)

def generate(src,factor):
    rows=src.splitlines()
    key='*ELASTIC, TYPE=ENGINEERING CONSTANTS'
    if rows.count(key)!=1:fail('Expected a single orthotropic material row')
    i=rows.index(key)
    v=[float(x.strip()) for x in rows[i+1].split(',') if x.strip()]+[float(x.strip()) for x in rows[i+2].split(',') if x.strip()]
    if len(v)!=9 or any(abs(a-b)>1.e-7*max(1.,abs(b)) for a,b in zip(v,REF)):
        fail('R1 CENTER ply elastic constants no longer match validated reference')
    if rows.count('*ELASTIC, TYPE=TRACTION')!=1:fail('Missing cohesive stiffness definition')
    j=rows.index('*ELASTIC, TYPE=TRACTION')
    if rows[j+1].replace(' ','')!='162150,162150,162150':fail('Unknown cohesive stiffness')
    up=src.upper()
    if any(tok in up for tok in ('*DAMAGE INITIATION','*DAMAGE EVOLUTION','QUADSCRT','SDEG')):
        fail('The baseline has active damage or unsupported outputs')
    if '*DYNAMIC, EXPLICIT' not in up or '*STEP, NAME=D10P_R1_HEALTHY' not in up:
        fail('Expected healthy Explicit step')
    if 'RP_LOAD, 2, 2, -0.08' not in src:fail('Unexpected prescribed displacement')
    if src.count('*CONTACT PAIR')<1:fail('Missing roller contact')
    v[7]=REF[7]*factor
    rows[i+1]=', '.join('%g'%x for x in v[:8])
    rows[i+2]='%g'%v[8]
    new='\n'.join(rows)+'\n'
    chk=new.splitlines()
    k=chk.index(key)
    back=[float(x.strip()) for x in chk[k+1].split(',')]+[float(chk[k+2])]
    if any(abs(a-b)>1.e-9*max(1.,abs(b)) for a,b in zip(back,v)):
        fail('Reconstruction of elastic constants failed')
    return new, {'varied':'G13','baseline_G13_MPa':REF[7], 'G13_MPa':v[7],
                  'variation_fraction':factor-1, 'all_others_unchanged':True,
                  'sha256':hashlib.sha256(new.encode()).hexdigest()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('build','selftest'),required=True)
    p.add_argument('--root',default='.')
    p.add_argument('--cases',default='nx144_G13_LOW,nx144_G13_HIGH')
    a=p.parse_args();root=Path(a.root).resolve()
    base=root/(PREFIX+'_MODELS')/(PREFIX+'_nx144_CENTER_080.inp')
    if not base.is_file():fail('Missing validated R1 CENTER input: '+str(base))
    raw=base.read_text()
    chosen=[x.strip() for x in a.cases.split(',') if x.strip()]
    if not chosen or any(x not in CASES for x in chosen):fail('Unknown case names: '+str(chosen))
    audit=[]
    for case in chosen:
        content,info=generate(raw,CASES[case])
        path=root/(PREFIX+'_MODELS')/(PREFIX+'_'+case+'_080.inp')
        info['case']=case
        if a.stage=='build':
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(content)
        else:
            if not path.exists() or path.read_text()!=content:
                fail('Wrong or missing generated G13 model '+str(path))
        audit.append(info)
        print('PASS',case,'G13 =',info['G13_MPa'],'MPa')
    if a.stage=='build':
        out=root/'results'/'H5C9I_D10P_R3'/'summaries'
        out.mkdir(parents=True,exist_ok=True)
        (out/'D10P_R3_G13_build_audit.json').write_text(json.dumps(audit,indent=2))

if __name__=='__main__':main()
