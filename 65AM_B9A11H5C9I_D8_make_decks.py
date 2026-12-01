#!/usr/bin/env python3
"""Generate H5-C9I-D8 controlled two-step postpeak Abaqus decks.
No surrogate damage histories are generated.
"""
import argparse, hashlib, json, re, sys, zipfile
from pathlib import Path

JOB_PREFIX='H5C9I_D8_postpeak_'
VISCOSITIES=[('1e-5',1e-5),('3e-5',3e-5),('1e-4',1e-4)]

def extract_seed(path):
    if path.suffix.lower()=='.inp':
        return path.read_text(encoding='utf-8', errors='replace')
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('/H5C9I_D1_diag_visco_1e-5.inp')]
            if len(names)!=1: raise RuntimeError('Expected exactly one D1 visco 1e-5 .inp inside ZIP')
            return z.read(names[0]).decode('utf-8')
    raise RuntimeError('Source must be .inp or D1 diagnostics .zip')

def derive(seed, viscosity):
    if '*SECTION CONTROLS, NAME=D1_VISCO' not in seed.upper():
        raise RuntimeError('Seed must be the actual D1 visco diagnostic deck (cohesive viscosity controls missing)')
    # Modify solely viscosity, loading schedule and output frequency.
    seed,n=re.subn(r'(?im)^\*SECTION CONTROLS, NAME=D1_VISCO, VISCOSITY\s*=\s*[^\r\n]+',
                    '*SECTION CONTROLS, NAME=D1_VISCO, VISCOSITY=%.8g'%viscosity,seed)
    if n!=1:raise RuntimeError('Expected one D1 viscosity definition, found %d'%n)
    start=list(re.finditer(r'(?im)^\*STEP\b',seed));end=list(re.finditer(r'(?im)^\*END STEP\s*$',seed))
    if len(start)!=1 or len(end)!=1:raise RuntimeError('Expected exactly one step in the D1 seed')
    head=seed[:start[0].start()]
    old=seed[start[0].start():end[0].end()]
    if 'LOAD_NODES, 3, 3, -0.5' not in old:raise RuntimeError('Missing exact original 0.5 mm prescribed displacement')
    if '25, 2, 2, 0.' not in old:raise RuntimeError('Use corrected D1 seed: missing support B transverse restraint')
    if 'SUPPORT_A, 3, 3, 0.' not in old or 'SUPPORT_B, 3, 3, 0.' not in old:raise RuntimeError('Support sets missing')
    # Compare detailed step keywords with original and preserve all material, mesh, BC lines.
    boundary=old.split('*BOUNDARY',1)[1].split('*OUTPUT',1)[0].strip()
    pre_bc=boundary.replace('LOAD_NODES, 3, 3, -0.5','LOAD_NODES, 3, 3, -0.48')
    if pre_bc==boundary:raise RuntimeError('Loading replacement did not occur')
    field='''*NODE OUTPUT
U, RF
*ELEMENT OUTPUT, ELSET=PLY_ALL
S, LE
*ELEMENT OUTPUT, ELSET=COH_ALL
S, SDEG, DMICRT, QUADSCRT, STATUS
'''
    energy='''*OUTPUT, HISTORY, FREQUENCY=1
*ENERGY OUTPUT
ALLIE, ALLSE, ALLWK, ALLCD
'''
    # Abaqus boundary values are total (not incremental) specified displacements.
    pre='''*STEP, NAME=PRELOAD, NLGEOM=YES, INC=20000
*STATIC
0.00048, 0.96, 1.e-09, 0.0024
*BOUNDARY
%s
*OUTPUT, FIELD, NUMBER INTERVAL=96, TIME MARKS=NO
%s%s*END STEP
'''%(pre_bc,field,energy)
    post='''*STEP, NAME=POSTPEAK, NLGEOM=YES, INC=20000
*STATIC
0.00004, 0.04, 1.e-10, 0.00020
*BOUNDARY
LOAD_NODES, 3, 3, -0.5
*OUTPUT, FIELD, NUMBER INTERVAL=160, TIME MARKS=NO
%s%s*END STEP
'''%(field,energy)
    # 0.48 / 0.96 = (0.5-0.48) / 0.04 = 0.5 mm per step-time.
    result=head+pre+post+'\n'
    for line in ('*DAMAGE INITIATION, CRITERION=QUADS','*DAMAGE EVOLUTION, TYPE=ENERGY','*COHESIVE SECTION,','25, 2, 2, 0.'):
        if line not in result:raise RuntimeError('Preserved-model keyword missing: '+line)
    return result

def selftest(seed):
    for name,mu in VISCOSITIES:
        out=derive(seed,mu)
        assert out.count('*STEP,')==2 and out.count('*END STEP')==2
        assert out.count('*OUTPUT, HISTORY, FREQUENCY=1')==2
        assert out.count('QUADSCRT, STATUS')==2
        assert out.count('LOAD_NODES, 3, 3, -0.48')==1
        assert out.count('LOAD_NODES, 3, 3, -0.5')==1
        assert 'VISCOSITY=%.8g'%mu in out
    print('SELFTEST PASS: three deck variants, exact mesh/material preservation, two-step load, corrected constraints')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['selftest','generate'])
    p.add_argument('--seed',required=True,help='Corrected D1 visco .inp or original diagnostic ZIP')
    p.add_argument('--out',default='H5C9I_D8_POSTPEAK')
    a=p.parse_args()
    seed=extract_seed(Path(a.seed));selftest(seed)
    if a.stage=='selftest':return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    m={'source_input_sha256':hashlib.sha256(seed.encode()).hexdigest(), 'cases':{},'geometry':'unchanged from D1','material':'unchanged from D1','boundary':'corrected D1','loading':'0 to 0.48 mm over time 0.96; 0.48 to 0.50 mm over time 0.04','notes':'Not a calibrated failure model; no solver run in this generator'}
    for name,mu in VISCOSITIES:
        job=JOB_PREFIX+name;target=out/(job+'.inp')
        if target.exists():
            raise RuntimeError('Existing input protected; rename/clear output folder manually: '+str(target))
        content=derive(seed,mu);target.write_text(content,encoding='utf-8')
        m['cases'][job]={'viscosity':mu,'sha256':hashlib.sha256(content.encode()).hexdigest()}
        print('GENERATED',target)
    (out/'H5C9I_D8_manifest.json').write_text(json.dumps(m,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as e:print('NOT READY:',e);sys.exit(2)
