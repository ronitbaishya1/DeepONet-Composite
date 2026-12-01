from __future__ import print_function
import argparse, csv, hashlib, json, re
from pathlib import Path

TAG = 'H5C9I_D10P_R5F_B1'
SRC = 'H5C9I_D10P_R1_nx144_CENTER_080_REFERENCE.inp'
SRC_SHA = 'c40c0b83f2c67635e7c02bbcdd6a31a588df07519b2ddf197dc4bc93eb657f20'
BASE_E1, BASE_G13 = 22620.0, 3100.0
CASES = [
    ('J01', 0.955, 1.025, 'train_pilot'),
    ('J02', 0.970, 0.960, 'train_pilot'),
    ('J03', 0.985, 1.045, 'train_pilot'),
    ('J04', 1.015, 0.955, 'train_pilot'),
    ('J05', 1.030, 1.005, 'validation_pilot'),
    ('J06', 1.045, 0.985, 'test_pilot'),
]

def fail(message):
    raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def job(case):
    return TAG + '_nx144_' + case + '_080'

def paths(root):
    return (root / (TAG + '_SOURCE') / SRC, root / (TAG + '_MODELS'), root / 'results' / TAG / 'summaries')

def parse_source(root):
    source, _, _ = paths(root)
    if not source.is_file():
        fail('Missing packaged source input: ' + str(source))
    raw = source.read_bytes()
    if sha(raw) != SRC_SHA:
        fail('Source input SHA256 differs. Do not generate from a changed baseline.')
    s = raw.decode('utf-8')
    lines = s.splitlines(keepends=True)
    ply = [i for i, v in enumerate(lines) if v.strip().upper() == '*MATERIAL, NAME=PLY_MAT']
    if len(ply) != 1:
        fail('Expected exactly one PLY_MAT')
    i = ply[0]
    if lines[i+1].strip().upper() != '*DENSITY' or lines[i+3].strip().upper() != '*ELASTIC, TYPE=ENGINEERING CONSTANTS':
        fail('Unexpected PLY_MAT density/elastic block')
    row_index = i+4
    row2_index = i+5
    row = [float(x.strip()) for x in lines[row_index].strip().split(',')]
    row2 = [float(x.strip()) for x in lines[row2_index].strip().split(',')]
    if len(row) != 8 or len(row2) != 1:
        fail('Expected eight + one engineering constants')
    if abs(row[0] - BASE_E1) > 1e-6 or abs(row[7] - BASE_G13) > 1e-6 or abs(row[6]-6130.) > 1e-6 or abs(row2[0]-3100.) > 1e-6:
        fail('Original material constants are not expected E1, G12, G13, G23')
    if s.upper().count('*DYNAMIC, EXPLICIT') != 1 or 'RP_LOAD, 2, 2, -0.08' not in s:
        fail('Healthy Explicit step or 0.08 mm loading missing')
    if '*DAMAGE INITIATION' in s.upper() or '*DAMAGE EVOLUTION' in s.upper():
        fail('Source is not the healthy undamaged input')
    if not all(v in s for v in ('*ELEMENT, TYPE=C3D8I', '*ELEMENT, TYPE=COH3D8', 'SURF_LOAD, BEAM_TOP')):
        fail('Expected solid/cohesive/roller contact information missing')
    return lines, row_index, row

def make_model(lines, idx, row, case, e1_factor, g13_factor):
    copy = list(lines)
    updated = list(row)
    updated[0] = BASE_E1 * e1_factor
    updated[7] = BASE_G13 * g13_factor
    copy[idx] = ', '.join(('{:.8g}'.format(x) for x in updated)) + '\n'
    note = '** R5F-B1 joint healthy pilot '+case+' E1={:.5f} G13={:.5f} MPa; no cohesive damage evolution\n'.format(updated[0], updated[7])
    return (note + ''.join(copy)).encode('utf-8')

def design(root):
    lines, i, row = parse_source(root)
    output = []
    for case, f1, f13, role in CASES:
        data = make_model(lines, i, row, case, f1, f13)
        output.append((case, data, {
            'case':case, 'job':job(case), 'mesh_nx':144, 'split':role,
            'E1_MPa':round(BASE_E1*f1,6), 'G13_MPa':round(BASE_G13*f13,6),
            'E1_multiplier':f1, 'G13_multiplier':f13,
            'E2_MPa':10810, 'E3_MPa':10810, 'G12_MPa':6130, 'G23_MPa':3100,
            'healthy_undamaged':True,'prescribed_load_mm':0.08,
            'input_sha256':sha(data)}))
    return output

def run(root,stage,cases,overwrite):
    _,modeldir,summarydir = paths(root)
    selected=set(cases)
    records=design(root)
    for case, content, meta in records:
        if case not in selected:
            continue
        p=modeldir/(job(case)+'.inp')
        if stage == 'build':
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.is_file() and p.read_bytes()!=content and not overwrite:
                fail('Input exists but differs; inspect first or add --overwrite: '+str(p))
            p.write_bytes(content)
        if not p.is_file():
            fail('Missing generated model '+str(p)+'; run --stage build')
        if p.read_bytes()!=content:
            fail('Model differs from deterministic design '+str(p))
        print('INPUT PASS', case, 'E1=',meta['E1_MPa'], 'G13=',meta['G13_MPa'], 'SHA=',meta['input_sha256'][:12])
    if stage=='build':
        summarydir.mkdir(parents=True,exist_ok=True)
        data={'stage':'R5F-B1 joint material pilot','source_sha256':SRC_SHA,
              'trial_cohesive_strengths_MPa':[20.,8.,8.],
              'cohesive_damage_active':False,
              'purpose':'Independent healthy 3D full FEM cases; case-level splits, pilot only',
              'cases':[meta for _,_,meta in records]}
        (summarydir/'R5F_B1_design.json').write_text(json.dumps(data,indent=2))
        with (summarydir/'R5F_B1_design.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(records[0][2].keys()))
            writer.writeheader();writer.writerows([meta for _,_,meta in records])
    print(stage.upper(),'PASS',len(selected),'models')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['selftest','build'])
    p.add_argument('--root',default='.')
    p.add_argument('--cases',default=','.join(c[0] for c in CASES))
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args()
    cases=[s.strip() for s in a.cases.split(',') if s.strip()]
    if not cases or len(set(cases))!=len(cases) or any(c not in [v[0] for v in CASES] for c in cases):
        fail('Invalid --cases; choose J01..J06')
    run(Path(a.root).resolve(),a.stage,cases,a.overwrite)

if __name__=='__main__':main()
