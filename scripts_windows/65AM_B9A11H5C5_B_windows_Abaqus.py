# -*- coding: utf-8 -*-
r"""H5-C5B, Windows/Abaqus: 8 NEW prescribed-q C3D8R holdout ODBs.

Place at C:\Users\rrb225_lehigh\Pictures\ODBS\scripts
next to scripts/65AM_B9A3_W_reference_NO.py.
Requires original B9_anchor and verified B9A3_ODB/*.inp, and a transferred
ODBS/H5C5_plan/{H5C5_plan.json,H5C5_plan.sha256} from Mac C5A.

  abaqus python scripts\\65AM_B9A11H5C5_B_windows_Abaqus.py --stage selftest
  abaqus python scripts\\65AM_B9A11H5C5_B_windows_Abaqus.py --stage check
  abaqus python scripts\\65AM_B9A11H5C5_B_windows_Abaqus.py --stage generate
  [run 8 printed commands, one at a time, from ODBS/H5C5_ODB]
  abaqus python scripts\\65AM_B9A11H5C5_B_windows_Abaqus.py --stage export

No editing original B9A3 input, saved 65V, or trained weights.
"""
from __future__ import print_function
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

WINDOWS_ROOT = Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
ROOT = WINDOWS_ROOT
HERE = ROOT/'scripts'
PLAN=ROOT/'H5C5_plan'
JOBS=ROOT/'H5C5_ODB'
EXPORT=ROOT/'H5C5_exports'
FACE_SLICES={'left_outer':(0,4),'left_inner':(4,8),'center_left':(8,13),
             'center_right':(13,18),'right_inner':(18,22),'right_outer':(22,26)}
REGION_INFO={'inner_left':(6,('left_inner','center_left')),
             'inner_right':(15,('center_right','right_inner'))}


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def get_reference():
    fn=HERE/'65AM_B9A3_W_reference_NO.py'
    if not fn.is_file():raise FileNotFoundError('Missing original B9A3 Windows reference: '+str(fn))
    spec=importlib.util.spec_from_file_location('c5_verified_b9a3',str(fn))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def get_plan():
    fn=PLAN/'H5C5_plan.json';hf=PLAN/'H5C5_plan.sha256'
    if not fn.is_file() or not hf.is_file():raise FileNotFoundError('Copy two C5A plan files to '+str(PLAN))
    if digest(fn)!=hf.read_text().strip():raise RuntimeError('STOP: plan SHA mismatch')
    p=json.loads(fn.read_text())
    if p['stage']!='H5-C5-A' or p['jobs_expected']!=8 or len(p['cases'])!=8:
        raise RuntimeError('Unexpected H5C5 plan type / number of jobs')
    if p['q_columns']!=[6,15] or abs(float(p['finite_difference_normalized_q'])-.01)>1e-12:
        raise RuntimeError('Wrong derivative plan settings')
    exp=set()
    for r,(qi,_) in REGION_INFO.items():
        for center in (-.04,.04):
            for sign in (-1,1):
                job='C5_'+('L' if r=='inner_left' else 'R')+'_'+('N04' if center<0 else 'P04')+'_'+('M' if sign<0 else 'P')
                exp.add((job,r,qi,center,sign,round(center+sign*.01,8)))
    found={(v['job'],v['region'],int(v['input_q_index_0based']),
        float(v['center_normalized_q_shift']),int(v['fd_sign']),
        round(float(v['total_normalized_q_shift']),8)) for v in p['cases']}
    if found!=exp:raise RuntimeError('Unexpected holdout shifts/jobs; stop')
    return p,digest(fn)


def inputs():
    if not ROOT.is_dir() or not HERE.is_dir():
        raise FileNotFoundError('Windows Abaqus project root/scripts not found: '+str(ROOT))
    installed=HERE/Path(__file__).name
    if not installed.is_file() or installed.resolve()!=Path(__file__).resolve():
        raise RuntimeError('Install script inside actual ODBS\\scripts; expected '+str(installed))
    m=get_reference();d,sha=m.anchor();plan,psha=get_plan()
    if sha!=plan['anchor_sha256']:raise RuntimeError('STOP: original 65V anchor differs from Mac C4 anchor')
    with np.load(str(m.ANCHOR),allow_pickle=False) as z:
        q=np.asarray(z['q'],float).reshape(-1)
        scale=np.asarray(z['c_scale'],float).reshape(-1)
    if q.shape!=(26,) or scale.shape!=(26,) or np.any(scale<=0):
        raise RuntimeError('Invalid anchored normalized-q coefficient scale')
    co=np.concatenate([d[n]['coeff'] for n in m.INTERFACE_ORDER])
    if not np.allclose(co,q*scale,atol=1e-8,rtol=1e-6):
        raise RuntimeError('Original anchor q and PCA physical coefficients differ')
    sources={}
    for region in REGION_INFO:
        fp=m.INP_DIR/('B9A3_'+region+'.inp')
        if not fp.is_file():raise FileNotFoundError('Run original B9A3 generation: '+str(fp))
        t=fp.read_text(encoding='utf-8')
        if t.upper().count('*BOUNDARY')!=1 or '*ELEMENT, TYPE=C3D8R' not in t.upper():
            raise RuntimeError('B9A3 source deck unexpected: '+str(fp))
        sources[region]={'path':fp,'sha256':digest(fp)}
    return m,d,scale,plan,psha,sources


def boundary_patch(m,d,scale,region,qi,normalized_shift,lines):
    """Modify one PCA mode of one of the two verified B9A3 *BOUNDARY faces."""
    desc=m.grid(d,region)
    face=None;mode=None
    for name,(st,en) in FACE_SLICES.items():
        if st<=qi<en:
            face=name;mode=qi-st;break
    if face not in desc['interfaces']:
        raise RuntimeError('q column not on selected NO subdomain '+str((region,qi,face)))
    if abs(normalized_shift)>.10:raise RuntimeError('Out-of-range diagnostic q shift')
    change=(float(normalized_shift)*float(scale[qi])*d[face]['basis'][:,mode]).reshape(112,3)
    index_by_label={}
    for side,nm in [('left',desc['interfaces'][0]),('right',desc['interfaces'][1])]:
        for i,pair in enumerate(desc['map']):
            j=pair[0 if side=='left' else 1]
            lab=desc['faces'][side][i]
            index_by_label[int(lab)]=(nm,j)
    if len(index_by_label)!=224:raise RuntimeError('Expected 224 unique boundary nodes')
    starts=[i for i,line in enumerate(lines) if line.strip().upper()=='*BOUNDARY']
    if len(starts)!=1:raise RuntimeError('Expected exactly one boundary block')
    a=starts[0]+1; b=next((i for i in range(a,len(lines)) if lines[i].lstrip().startswith('*')),None)
    if b is None:raise RuntimeError('Boundary block never closed')
    out=list(lines);checked=set();n_changed=0
    for i in range(a,b):
        if not lines[i].strip() or lines[i].lstrip().startswith('**'):continue
        cells=[z.strip() for z in lines[i].split(',')]
        if len(cells)!=4 or not cells[0].upper().startswith('BLOCK-1.'):
            raise RuntimeError('Unexpected boundary line: '+lines[i])
        lab=int(cells[0].split('.')[-1]);c1=int(cells[1]);c2=int(cells[2]);old=float(cells[3]);
        if c1!=c2 or c1 not in (1,2,3) or lab not in index_by_label:raise RuntimeError('Bad boundary DOF')
        key=(lab,c1)
        if key in checked:raise RuntimeError('Duplicate boundary constraint '+str(key))
        checked.add(key)
        nm,j=index_by_label[lab]
        base=float(d[nm]['u'][j,c1-1])
        if abs(old-base)>2e-7:raise RuntimeError('Original B9A3 BC fails saved anchor check')
        if nm==face:
            corrected=base+float(change[j,c1-1]);n_changed+=1
            out[i]='BLOCK-1.%d, %d, %d, %.12e\n'%(lab,c1,c2,corrected)
    if len(checked)!=224*3 or n_changed!=112*3:
        raise RuntimeError('Wrong BC count, checked=%d changed=%d'%(len(checked),n_changed))
    return out,face,mode


def modified_state(d,scale,region,qi,shift):
    desc=memo_grid[region]  # set only in export(), after checking original anchor
    face=None;mode=None
    for nm,(st,en) in FACE_SLICES.items():
        if st<=qi<en:face=nm;mode=qi-st;break
    if face not in desc['interfaces']:raise RuntimeError('Shift region mismatch')
    target={nm:np.asarray(d[nm]['u'],float).copy() for nm in desc['interfaces']}
    target[face]+=(shift*float(scale[qi])*d[face]['basis'][:,mode]).reshape(112,3)
    return target

memo_grid={}


def generate():
    m,d,scale,plan,psha,sources=inputs()
    if JOBS.exists() and any(JOBS.iterdir()):raise RuntimeError('Refusing to overwrite existing H5C5_ODB')
    JOBS.mkdir(parents=True,exist_ok=True)
    out=[]
    for case in plan['cases']:
        region=case['region'];qi=int(case['input_q_index_0based']);shift=float(case['total_normalized_q_shift'])
        src=sources[region]['path'];lines=src.read_text(encoding='utf-8').splitlines(keepends=True)
        result,face,mode=boundary_patch(m,d,scale,region,qi,shift,lines)
        fn=JOBS/(case['job']+'.inp')
        fn.write_text('** H5-C5 heldout fixed-q | original B9A3 mesh/material unchanged\n'+''.join(result),encoding='utf-8')
        out.append(dict(job=case['job'],region=region,face=face,mode=mode,
                        shift=shift,source_sha256=sources[region]['sha256'],input_sha256=digest(fn)))
    gen={'stage':'H5-C5-B-generated','anchor_sha256':plan['anchor_sha256'],
         'plan_sha256':psha,'cases':out,'no_original_files_modified':True}
    (JOBS/'H5C5_generation.json').write_text(json.dumps(gen,indent=2)+'\n')
    print('H5C5 GENERATED 8 INPUTS. Run from '+str(JOBS)+' one job at a time:')
    for row in out:
        print('abaqus job=%s input=%s.inp cpus=4 interactive'%(row['job'],row['job']))
    print('Once all .sta say COMPLETED SUCCESSFULLY, run --stage export.')


def project_reactions(m,d,expected_U,region,odb_path):
    from odbAccess import openOdb
    desc=memo_grid[region]
    sta=odb_path.with_suffix('.sta')
    if not sta.is_file() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='ignore').upper():
        raise RuntimeError('Job has no verified successful STA: '+str(odb_path))
    if not odb_path.is_file():raise FileNotFoundError(odb_path)
    odb=openOdb(path=str(odb_path.resolve()),readOnly=True)
    try:
        if 'Loading' not in odb.steps:raise RuntimeError('Loading step missing '+str(odb_path))
        frame=odb.steps['Loading'].frames[-1]
        if abs(float(frame.frameValue)-1.)>1e-7:raise RuntimeError('Incomplete loading '+str(odb_path))
        if 'RF' not in frame.fieldOutputs or 'U' not in frame.fieldOutputs:
            raise RuntimeError('RF or U missing')
        inst=m.get_instance(odb)
        coords={int(n.label):np.asarray(n.coordinates,float) for n in inst.nodes}
        if len(coords)!=len(desc['nodes']):raise RuntimeError('Node count mismatch')
        gapgeo=max(float(np.max(np.abs(coords[lab]-[x,y,z]))) for lab,x,y,z in desc['nodes'])
        if gapgeo>2e-5:raise RuntimeError('ODB geometry mismatch')
        rf={int(v.nodeLabel):np.asarray(v.data,float).reshape(-1)[:3] for v in frame.fieldOutputs['RF'].getSubset(region=inst).values}
        u={int(v.nodeLabel):np.asarray(v.data,float).reshape(-1)[:3] for v in frame.fieldOutputs['U'].getSubset(region=inst).values}
        results=[];max_gap=0.
        for side,nm in [('left',desc['interfaces'][0]),('right',desc['interfaces'][1])]:
            f=np.zeros((112,3))
            for i,pair in enumerate(desc['map']):
                j=pair[0 if side=='left' else 1];lab=desc['faces'][side][i]
                if lab not in rf or lab not in u:raise RuntimeError('Missing U/RF at prescribed node '+str(lab))
                f[j]=rf[lab]
                max_gap=max(max_gap,float(np.max(np.abs(u[lab]-expected_U[nm][j]))))
            g=d[nm]['basis'].T.dot(f.ravel())
            if not np.all(np.isfinite(g)):
                raise RuntimeError('Abaqus projected reactions are nonfinite: '+nm)
            start,end=FACE_SLICES[nm]
            if len(g)!=end-start:raise RuntimeError('Output PCA rank mismatch')
            for k,v in enumerate(g):results.append((nm,start+k,float(v)))
        if max_gap>1e-5:raise RuntimeError('Abaqus displacement BC validation failed: '+str(max_gap))
        return results,max_gap,gapgeo
    finally:odb.close()


def export():
    m,d,scale,plan,psha,sources=inputs()
    generation=JOBS/'H5C5_generation.json'
    if not generation.is_file():raise FileNotFoundError('Run --stage generate first')
    record=json.loads(generation.read_text())
    if record['plan_sha256']!=psha or record['anchor_sha256']!=plan['anchor_sha256']:
        raise RuntimeError('Generation plan hash mismatch')
    if EXPORT.exists() and any(EXPORT.iterdir()):raise RuntimeError('Refusing overwrite existing H5C5_exports')
    EXPORT.mkdir(parents=True,exist_ok=True)
    for region in REGION_INFO:memo_grid[region]=m.grid(d,region)
    verified={c['job']:c for c in record['cases']}
    rows=[];odb_meta=[]
    for case in plan['cases']:
        job=case['job'];region=case['region'];qi=int(case['input_q_index_0based']);shift=float(case['total_normalized_q_shift'])
        if job not in verified:raise RuntimeError('Generation manifest missing '+job)
        src=sources[region]['path'];inp=JOBS/(job+'.inp');odb=JOBS/(job+'.odb')
        if digest(src)!=verified[job]['source_sha256'] or digest(inp)!=verified[job]['input_sha256']:
            raise RuntimeError('An Abaqus source/input was modified after generation')
        expected_U=modified_state(d,scale,region,qi,shift)
        g,max_gap,geo_gap=project_reactions(m,d,expected_U,region,odb)
        for face,outidx,value in g:
            rows.append({'job':job,'region':region,'input_q_index_0based':qi,
                'center_normalized_q_shift':float(case['center_normalized_q_shift']),
                'fd_sign':int(case['fd_sign']), 'total_normalized_q_shift':shift,
                'face':face,'output_q_index_0based':outidx,'Abaqus_g_N':value,
                'max_prescribed_U_gap_mm':max_gap})
        odb_meta.append({'job':job,'odb_sha256':digest(odb),
           'sta_sha256':digest(odb.with_suffix('.sta')),'max_U_gap_mm':max_gap,
           'max_geometry_gap_mm':geo_gap})
        print('PASS',job,'mode values',len(g),'BC gap',max_gap)
    if len(rows)!=72 or len(odb_meta)!=8:raise RuntimeError('Unexpected number of exported reaction values')
    fn=EXPORT/'H5C5_Abaqus_holdout_forces.csv'
    with fn.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={'stage':'H5-C5-B-exported','plan_sha256':psha,
        'anchor_sha256':plan['anchor_sha256'], 'new_odb_count':8,
        'matched_reaction_rows':len(rows),'Abaqus_csv_sha256':digest(fn),
        'cases':odb_meta,'fixed_q_subdomains_only':True}
    (EXPORT/'H5C5_windows_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('C5B EXPORT PASS | transfer BOTH files under H5C5_exports back to Mac')


def selftest():
    assert FACE_SLICES['left_inner']==(4,8)
    assert FACE_SLICES['center_right']==(13,18)
    assert 6 in range(*FACE_SLICES['left_inner']) and 15 in range(*FACE_SLICES['center_right'])
    assert (4+5)*4*2==72
    print('H5C5 WINDOWS SELFTEST PASS')

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',required=True,choices=('selftest','check','generate','export'))
    z=a.parse_args()
    if z.stage=='selftest':return selftest()
    if z.stage=='check':
        m,d,scale,p,ps,src=inputs()
        for r in src:
            lines=src[r]['path'].read_text(encoding='utf-8').splitlines(keepends=True)
            boundary_patch(m,d,scale,r,REGION_INFO[r][0],0.0,lines)
        print('C5B CHECK PASS | Windows root:',ROOT)
        print('B9_anchor, original B9A3 decks, q normalization and C5 plan verified; no writes.');return
    if z.stage=='generate':return generate()
    export()
if __name__=='__main__':main()
