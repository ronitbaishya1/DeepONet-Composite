from __future__ import print_function
import argparse, hashlib, json
from pathlib import Path

SOURCE='H5C9I_D10L_nx144_T010_050_REFERENCE.inp'
JOB='H5C9I_D10N_nx144_T030_H034_050'
SOURCE_SHA='86b74be1f54cde13c187fe639f5426e9787cca8ffcbf6167b7ee80e2fcf1801b'

def render(source):
    if hashlib.sha256(source.encode('utf-8')).hexdigest()!=SOURCE_SHA:
        raise RuntimeError('D10L nx144 input checksum mismatch; baseline source changed')
    u=source.upper()
    if u.count('*DYNAMIC, EXPLICIT')!=1 or u.count('*CONTACT PAIR')!=1:
        raise RuntimeError('Input must be single-step Explicit analytical roller model')
    if '*DAMAGE' in u or '*MASS SCALING' in u:
        raise RuntimeError('Source contains damage or mass scaling: do not proceed')
    changes=[
      ('*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP\n0., 0.\n0.01, 1.\n',
       '*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP\n0., 0.\n0.03, 1.\n0.034, 1.\n'),
      ('*STEP, NAME=D10L_EXPLICIT_CONTACT, NLGEOM=YES', '*STEP, NAME=D10N_EXPLICIT_HOLD, NLGEOM=YES'),
      ('*DYNAMIC, EXPLICIT\n, 0.01\n','*DYNAMIC, EXPLICIT\n, 0.034\n'),
      ('*OUTPUT, FIELD, NUMBER INTERVAL=40','*OUTPUT, FIELD, NUMBER INTERVAL=136'),
      ('*OUTPUT, HISTORY, TIME INTERVAL=5e-05','*OUTPUT, HISTORY, TIME INTERVAL=0.0001')
    ]
    for old,new in changes:
        if source.count(old)!=1: raise RuntimeError('Expected one matching source block: '+repr(old))
        source=source.replace(old,new)
    assert source.count('RP_LOAD, 2, 2, -0.05')==1
    assert source.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS')==1
    assert source.count('0.034, 1.')==1
    return source

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--stage',required=True,choices=('selftest','build'))
    a=p.parse_args();root=Path(a.root).resolve()
    reference=root/'H5C9I_D10N_SOURCE'/SOURCE
    if not reference.is_file():raise RuntimeError('Missing source '+str(reference))
    product=render(reference.read_text(encoding='utf-8'))
    target=root/'H5C9I_D10N_MODELS'/(JOB+'.inp')
    if a.stage=='build':
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(product,encoding='utf-8')
    else:
        if not target.is_file():raise RuntimeError('Missing model '+str(target))
        if target.read_text(encoding='utf-8')!=product:
            raise RuntimeError('Model differs from independently regenerated input')
    report={'job':JOB,'nx':144,'source_sha256':SOURCE_SHA,
            'model_sha256':hashlib.sha256(product.encode()).hexdigest(),
            'source':'D10L nx144 T010 Abaqus/Explicit input',
            'ramp_end_s':0.030,'hold_end_s':0.034,'prescribed_U2_mm':-0.050,
            'changed_only':['amplitude duration and hold','step time','step name','field/history sampling'],
            'no_damage':True,'no_mass_scaling':True}
    if a.stage=='build':
        f=root/'results'/'H5C9I_D10N'/'summaries'/'D10N_build_audit.json'
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(json.dumps(report,indent=2))
    print('PASS',a.stage,JOB,'model SHA',report['model_sha256'])
if __name__=='__main__':main()
