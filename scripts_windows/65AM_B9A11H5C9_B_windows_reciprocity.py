# -*- coding: utf-8 -*-
r"""H5-C9B: 4 NEW Abaqus prescribed-q probes, q5/q14 only.
Run in ODBS with verified H5C5 and B9A3 helper scripts installed.
Never overwrites prior Abaqus jobs or alters original 65V checkpoints.
"""
from __future__ import print_function
import argparse,csv,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
ROOT=Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
HERE=ROOT/'scripts';PLAN=ROOT/'H5C9_plan';JOBS=ROOT/'H5C9_ODB';EXPORT=ROOT/'H5C9_exports'
REGIONS={'inner_left':5,'inner_right':14}

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def script(name,modname):
    p=HERE/name
    if not p.is_file():raise FileNotFoundError('Copy existing verified script to ODBS\\scripts: '+str(p))
    spec=importlib.util.spec_from_file_location(modname,str(p));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def context():
    if not ROOT.is_dir():raise FileNotFoundError('Wrong Windows project location: '+str(ROOT))
    m=script('65AM_B9A3_W_reference_NO.py','c9_b9a3')
    c5=script('65AM_B9A11H5C5_B_windows_Abaqus.py','c9_c5_safe_boundary')
    d,ah=m.anchor();p=PLAN/'H5C9_plan.json';h=PLAN/'H5C9_plan.sha256'
    if not p.is_file() or not h.is_file():raise FileNotFoundError('Copy TWO H5C9_plan files from Mac to '+str(PLAN))
    if digest(p)!=h.read_text().strip():raise RuntimeError('C9 plan checksum mismatch')
    plan=json.loads(p.read_text())
    if plan['stage']!='H5-C9-A-reciprocity-plan' or plan['anchor_sha256']!=ah or len(plan['cases'])!=4:raise RuntimeError('C9 plan/anchor mismatch')
    expected=set(('C9_'+('L' if r=='inner_left' else 'R')+'_Q%02d_'%q+('M' if sign<0 else 'P'),r,q,round(sign*.01,8)) for r,q in REGIONS.items() for sign in (-1,1))
    found=set((c['job'],c['region'],int(c['input_q_index_0based']),round(float(c['signed_normalized_shift']),8)) for c in plan['cases'])
    if found!=expected:raise RuntimeError('Unexpected C9 q column or perturbation')
    with np.load(str(m.ANCHOR),allow_pickle=False) as z:
        q=np.asarray(z['q'],float).ravel();cs=np.asarray(z['c_scale'],float).ravel()
    if q.shape!=(26,) or cs.shape!=(26,) or np.any(cs<=0):raise RuntimeError('Anchor q/c_scale inconsistent')
    for r in REGIONS:
        f=m.INP_DIR/('B9A3_'+r+'.inp')
        if not f.is_file():raise FileNotFoundError('Original Abaqus input missing '+str(f))
    return m,c5,d,cs,plan,digest(p)

def selftest():
    assert sorted(REGIONS.values())==[5,14]
    for r,q in REGIONS.items():
        for s in (-1,1):assert abs(s*.01)<.1
    print('H5-C9B SELFTEST PASS: q5/q14 four-probe design')

def check():
    m,c5,d,cs,plan,ph=context()
    print('H5-C9B CHECK PASS | original verified anchor and 4-case plan')
    return m,c5,d,cs,plan,ph

def generate():
    m,c5,d,cs,plan,ph=check()
    if JOBS.exists() and any(JOBS.iterdir()):raise RuntimeError('Protected H5C9_ODB already nonempty: '+str(JOBS))
    JOBS.mkdir(parents=True,exist_ok=True)
    created=[]
    for c in plan['cases']:
        r=c['region'];src=m.INP_DIR/('B9A3_'+r+'.inp')
        lines=src.read_text(encoding='utf-8').splitlines(keepends=True)
        lines,face,mode=c5.boundary_patch(m,d,cs,r,int(c['input_q_index_0based']),float(c['signed_normalized_shift']),lines)
        path=JOBS/(c['job']+'.inp')
        path.write_text('** H5-C9 reciprocity; same B9A3 geometry/material; shifted PCA boundary only\n'+''.join(lines),encoding='utf-8')
        created.append({'job':c['job'],'region':r,'input_sha256':digest(path),'source_sha256':digest(src),'input_q':int(c['input_q_index_0based']),'face':face,'mode':mode})
    manifest={'stage':'H5-C9-B-generated','plan_sha256':ph,'anchor_sha256':plan['anchor_sha256'],'cases':created}
    (JOBS/'H5C9_generation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('\nGENERATED 4 Abaqus decks in: '+str(JOBS))
    print('Run the following from H5C9_ODB, ONE AFTER ANOTHER:')
    for c in created:print('abaqus job='+c['job']+' input='+c['job']+'.inp cpus=4 interactive')

def status():
    _,_,_,_,plan,_=check()
    ready=0
    for c in plan['cases']:
        job=c['job'];p=JOBS/(job+'.odb');s=JOBS/(job+'.sta')
        good=p.is_file() and s.is_file() and 'COMPLETED SUCCESSFULLY' in s.read_text(errors='ignore').upper()
        print(job,'verified ODB+successful STA:',good)
        if good:ready+=1
        else:
            for typ in ('.odb','.sta','.msg','.log'):
                if (ROOT/(job+typ)).exists():print('  POSSIBLE MISPLACED FILE IN ODBS:',ROOT/(job+typ))
    print('%d/4 verified jobs'%ready)
    if ready<4:print('Run missing jobs inside '+str(JOBS)+' before --stage export')

def export():
    m,c5,d,cs,plan,ph=check()
    genfile=JOBS/'H5C9_generation.json'
    if not genfile.is_file():raise FileNotFoundError('Run --stage generate first')
    gen=json.loads(genfile.read_text())
    if gen['plan_sha256']!=ph or len(gen['cases'])!=4:raise RuntimeError('Generation provenance mismatch')
    if EXPORT.exists() and any(EXPORT.iterdir()):raise RuntimeError('Protected output exists: '+str(EXPORT))
    rows=[];verified={r['job']:r for r in gen['cases']};jobs=[]
    for region in REGIONS:c5.memo_grid[region]=m.grid(d,region)
    # Check all jobs BEFORE writing any export files.
    for c in plan['cases']:
        job=c['job'];r=c['region'];qi=int(c['input_q_index_0based']);qshift=float(c['signed_normalized_shift'])
        inp=JOBS/(job+'.inp');odb=JOBS/(job+'.odb');sta=JOBS/(job+'.sta');src=m.INP_DIR/('B9A3_'+r+'.inp')
        if job not in verified or digest(inp)!=verified[job]['input_sha256'] or digest(src)!=verified[job]['source_sha256']:
            raise RuntimeError('Source/input changed since generation: '+job)
        if not odb.is_file() or not sta.is_file() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='ignore').upper():
            raise RuntimeError('Job lacks successful ODB and STA: '+job)
        # Reuse C5 verified imposed-U and nodal-RF/PCA projector.
        target=c5.modified_state(d,cs,r,qi,qshift)
        g,ugap,geomgap=c5.project_reactions(m,d,target,r,odb)
        if len(g)!=9:raise RuntimeError('Expected nine projected modes per region')
        for face,idx,value in g:
            rows.append({'job':job,'region':r,'input_q_index_0based':qi,'fd_sign':int(c['sign']),
                 'signed_normalized_shift':qshift,'face':face,'output_q_index_0based':idx,
                 'Abaqus_g_N':float(value)})
        jobs.append({'job':job,'odb_sha256':digest(odb),'sta_sha256':digest(sta),
                     'max_U_gap_mm':ugap,'max_geometry_gap_mm':geomgap})
        print('VALIDATED',job)
    if len(rows)!=36:raise RuntimeError('Expected 36 generalized force values')
    EXPORT.mkdir(parents=True,exist_ok=True)
    path=EXPORT/'H5C9_Abaqus_reciprocity_forces.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'stage':'H5-C9-B-export','anchor_sha256':plan['anchor_sha256'],'plan_sha256':ph,
             'csv_sha256':digest(path),'jobs':jobs,'n_odb':4,'n_rows':36,'no_seven_region_solve':True}
    (EXPORT/'H5C9_windows_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('H5-C9B EXPORT PASS: copy complete H5C9_exports folder from Windows ODBS to Mac project root')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','generate','status','export']);a=ap.parse_args()
    {'selftest':selftest,'check':check,'generate':generate,'status':status,'export':export}[a.stage]()
