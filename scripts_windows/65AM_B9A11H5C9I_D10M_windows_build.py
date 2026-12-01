from __future__ import print_function
import argparse
import hashlib
import json
from pathlib import Path

SOURCE='H5C9I_D10L_nx192_T030_050_REFERENCE.inp'
JOB='H5C9I_D10M_nx192_T030_H034_050'
ORIGINAL_SHA='64e8f81612a6aedc3676eea31bd209324af67433ff814e1373d2cbeff99a87e6'

def render(txt):
    if hashlib.sha256(txt.encode('utf-8')).hexdigest()!=ORIGINAL_SHA:
        raise RuntimeError('D10L source checksum changed; do not overwrite baseline')
    if txt.upper().count('*DYNAMIC, EXPLICIT')!=1 or txt.upper().count('*CONTACT PAIR')!=1:
        raise RuntimeError('Unexpected D10L source step/contact')
    if '*DAMAGE' in txt.upper() or '*MASS SCALING' in txt.upper():
        raise RuntimeError('Source no longer elastic/unscaled')
    pairs=[
        ('*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP\n0., 0.\n0.03, 1.\n',
         '*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP\n0., 0.\n0.03, 1.\n0.034, 1.\n'),
        ('*STEP, NAME=D10L_EXPLICIT_CONTACT, NLGEOM=YES',
         '*STEP, NAME=D10M_EXPLICIT_HOLD, NLGEOM=YES'),
        ('*DYNAMIC, EXPLICIT\n, 0.03\n', '*DYNAMIC, EXPLICIT\n, 0.034\n'),
        ('*OUTPUT, FIELD, NUMBER INTERVAL=40', '*OUTPUT, FIELD, NUMBER INTERVAL=136'),
        ('*OUTPUT, HISTORY, TIME INTERVAL=0.00015', '*OUTPUT, HISTORY, TIME INTERVAL=0.0001')]
    for old,new in pairs:
        if txt.count(old)!=1:raise RuntimeError('Expected exactly one: '+repr(old))
        txt=txt.replace(old,new)
    if txt.count('0.034, 1.')!=1 or txt.count('RP_LOAD, 2, 2, -0.05')!=1:
        raise RuntimeError('Hold amplitude or displacement missing')
    return txt

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','build'],required=True);p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).resolve();sp=root/'H5C9I_D10M_SOURCE'/SOURCE
    if not sp.is_file():raise RuntimeError('Missing '+str(sp))
    model=render(sp.read_text());mp=root/'H5C9I_D10M_MODELS'/(JOB+'.inp')
    if a.stage=='build':
        mp.parent.mkdir(parents=True,exist_ok=True);mp.write_text(model)
    else:
        if not mp.is_file():raise RuntimeError('Missing generated input '+str(mp))
        if mp.read_text()!=model:raise RuntimeError('Generated input differs from audited source')
    rec={'job':JOB,'source':SOURCE,'source_sha256':ORIGINAL_SHA,
        'generated_sha256':hashlib.sha256(model.encode()).hexdigest(),
        'loading_end_s':0.03,'hold_end_s':0.034,
        'loading_displacement_mm':-0.05,'material_damage':False,'mass_scaling':False,
        'purpose':'Check force/reaction convergence at constant load-RP displacement'}
    if a.stage=='build':
        out=root/'results'/'H5C9I_D10M'/'summaries'/'D10M_build_audit.json'
        out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(rec,indent=2))
    print('PASS',a.stage,JOB,'sha256',rec['generated_sha256'],'HOLD end',rec['hold_end_s'])

if __name__=='__main__':main()
