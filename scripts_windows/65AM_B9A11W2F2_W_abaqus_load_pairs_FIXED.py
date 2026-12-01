# -*- coding: utf-8 -*-
"""B9A11W2-F2: controlled +/- nodal-load perturbations, same prescribed q.

Windows Abaqus Python in ODBS/scripts. NO replacement of B9A3 source data.
prepare: create 8 inputs (2 regions x 2 patterns x +/- load)
check:   verify existing successful jobs / input hashes
export:  read new ODB files, export U/RF pairs + FEM baseline

Use direct `abaqus job=... input=... cpus=4 interactive` commands; no .cmd.
This benchmarks fixed-q, near-equilibrium tangent ACTIONS along FEM response
vectors. It is NOT the full tangent matrix or full seven-region coupling.
"""
from __future__ import print_function
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
IN=ROOT/'B9A11W2F2_inputs'
EX=ROOT/'B9A11W2F2_exports'
REGIONS=('inner_left','inner_right')
PATTERNS=('mid_u2','offset_u1')

def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def module():
    path=HERE/'65AM_B9A3_W_reference_NO.py'
    if not path.is_file():raise FileNotFoundError('Missing existing source: '+str(path))
    s=importlib.util.spec_from_file_location('b9a3_f2_source',str(path))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m

def load_config(load=2.0):
    m=module();anchor,anch_sha=m.anchor()
    config={}
    for region in REGIONS:
        grid=m.grid(anchor,region)
        source=m.INP_DIR/('B9A3_'+region+'.inp')
        srcodb=m.INP_DIR/('B9A3_'+region+'.odb')
        if not source.is_file() or not srcodb.is_file():raise FileNotFoundError('Missing B9A3 baseline .inp/.odb for '+region)
        nodes=np.asarray(grid['nodes'],dtype=float)
        if nodes.shape!=(1008,4):raise RuntimeError('Unexpected 1008-node B9A3 mesh')
        xyz=nodes[:,1:];x=np.unique(xyz[:,0]); y=np.unique(xyz[:,1]);z=np.unique(xyz[:,2])
        def pick(xv,yv,zv):
            dd=np.linalg.norm(xyz-np.asarray([xv,yv,zv]),axis=1)
            j=int(np.argmin(dd))
            if dd[j]>1e-4:raise RuntimeError('Failed exact interior node choice')
            label=int(nodes[j,0]);ends=set(grid['faces']['left']+grid['faces']['right'])
            if label in ends:raise RuntimeError('Selected a prescribed node')
            return label
        config[region]={
            'source_inp':str(source),'source_sha256':sha(source),
            'source_odb':str(srcodb),'source_odb_sha256':sha(srcodb),
            'patterns':{
                'mid_u2':dict(node=pick(x[len(x)//2],y[len(y)//2],z[len(z)//2]),component=2),
                'offset_u1':dict(node=pick(x[2],y[max(1,(3*len(y))//4)],z[len(z)//2]),component=1)
            },'node_labels':[int(v) for v in nodes[:,0]]}
    return m,anchor,anch_sha,config

def job(region,pattern,sign):
    return 'F2_'+('L' if region=='inner_left' else 'R')+'_'+pattern+'_'+('P' if sign==1 else 'M')

def append_cload(source,label,component,newton):
    # No modifications to old decks, materials, or prescribed interface q.
    lines=source.splitlines(keepends=True)
    targets=[i for i,s in enumerate(lines) if s.strip().upper().startswith('*OUTPUT')]
    if not targets:raise RuntimeError('Original input missing *OUTPUT')
    k=targets[0]
    if not any(s.strip().upper().startswith('*BOUNDARY') for s in lines[:k]):raise RuntimeError('Missing original boundary')
    if any(s.strip().upper().startswith('*CLOAD') for s in lines):raise RuntimeError('Unexpected pre-existing CLOAD; reject')
    extra=['*CLOAD\n','BLOCK-1.%d, %d, %.12g\n'%(label,component,float(newton))]
    return ''.join(lines[:k]+extra+lines[k:])

def selftest():
    x='*STEP, NAME=Loading\n*STATIC\n1.,1.\n*BOUNDARY\nA,1,1,0\n*OUTPUT, FIELD\n*NODE OUTPUT\nU, RF\n*END STEP\n'
    y=append_cload(x,123,2,-2.0)
    assert y.count('*CLOAD')==1 and 'BLOCK-1.123, 2, -2' in y
    assert y.index('*CLOAD')<y.index('*OUTPUT')
    assert x.replace('*OUTPUT, FIELD','*OUTPUT, FIELD')==x
    print('B9A11W2F2 WINDOWS SELFTEST PASS | load-card insertion | no source overwrite')

def prepare(force):
    m,a,h,conf=load_config(force)
    if IN.exists():raise FileExistsError('Existing F2 input folder protected: '+str(IN))
    IN.mkdir(parents=True)
    entries=[]
    for region in REGIONS:
        v=conf[region]
        src=Path(v['source_inp']).read_text(encoding='utf-8')
        for pattern in PATTERNS:
            spec=v['patterns'][pattern]
            for sign in (-1,1):
                name=job(region,pattern,sign)
                target=IN/(name+'.inp')
                content=append_cload(src,spec['node'],spec['component'],sign*force)
                target.write_text(content,encoding='utf-8')
                if sha(target)==v['source_sha256']:raise RuntimeError('No load inserted')
                entries.append(dict(job=name,region=region,pattern=pattern,sign=sign,
                    load_N=float(sign*force),node=int(spec['node']),component=int(spec['component']),
                    inp_sha256=sha(target),source_sha256=v['source_sha256']))
                print('GENERATED',target)
    report=dict(stage='B9A11W2-F2',anchor_sha256=h,load_amplitude_N=force,
        baseline_original_inputs_preserved=True,material_state_unchanged=True,
        prescribed_q_unchanged=True,is_exact_fixed_U_tangent_matrix=False,
        description='Central +/- concentrated-load FEM solution secant, fixed q',
        regions=conf,entries=entries)
    (IN/'B9A11W2F2_manifest.json').write_text(json.dumps(report,indent=2))
    print('\nPREPARED 8 new input decks at',str(IN))
    print('Run direct Abaqus jobs (not .cmd) before --stage export')

def verify_jobs(report,finished):
    for e in report['entries']:
        name=e['job']; p=IN/(name+'.inp')
        if not p.is_file() or sha(p)!=e['inp_sha256']:raise RuntimeError('Input hash mismatch: '+name)
        if finished:
            ob=IN/(name+'.odb'); st=IN/(name+'.sta')
            if not ob.is_file() or not st.is_file():raise FileNotFoundError('Missing ODB/STA: '+name)
            if 'COMPLETED SUCCESSFULLY' not in st.read_text(errors='ignore').upper():
                raise RuntimeError('Abaqus analysis not successful '+name)
    print('F2 CHECK PASS | input integrity | analyses complete:',finished)

def extract_frame(m,region,odb):
    from odbAccess import openOdb
    db=openOdb(path=str(odb.resolve()),readOnly=True)
    try:
        # Abaqus OdbRepository is not a Python dict: .get() is unsupported.
        if 'Loading' not in db.steps:
            raise RuntimeError('Missing Loading step '+str(odb))
        st=db.steps['Loading']
        if len(st.frames)==0:raise RuntimeError('Missing Loading frames '+str(odb))
        frame=st.frames[-1]
        if abs(float(frame.frameValue)-1.)>1e-6:raise RuntimeError('Wrong final frame time')
        inst=m.get_instance(db)
        nodes={int(v.label):np.asarray(v.coordinates,float) for v in inst.nodes}
        U={int(v.nodeLabel):np.asarray(v.data,float)[:3] for v in frame.fieldOutputs['U'].getSubset(region=inst).values}
        RF={int(v.nodeLabel):np.asarray(v.data,float)[:3] for v in frame.fieldOutputs['RF'].getSubset(region=inst).values}
        labels=np.asarray(sorted(nodes),dtype=np.int32)
        X=np.asarray([nodes[int(k)] for k in labels],dtype=np.float64)
        uv=np.asarray([U[int(k)] for k in labels],dtype=np.float64)
        rf=np.asarray([RF.get(int(k),np.zeros(3)) for k in labels],dtype=np.float64)
        gd=m.grid(m.anchor()[0],region)
        expected=np.asarray([[x,y,z] for _,x,y,z in gd['nodes']],float)
        expect_labels=np.asarray([t[0] for t in gd['nodes']],int)
        if not np.array_equal(labels,expect_labels) or np.max(abs(expected-X))>2e-5:
            raise RuntimeError('F2 mesh mismatch '+str(odb))
        conn=np.asarray([t[1:] for t in gd['elements']],int)  # NODE LABELS (not zero-based indices)
        return labels,X,conn,uv,rf,float(frame.frameValue)
    finally: db.close()

def export():
    if not (IN/'B9A11W2F2_manifest.json').is_file():raise FileNotFoundError('Run prepare first')
    report=json.loads((IN/'B9A11W2F2_manifest.json').read_text())
    m,a,h,conf=load_config(report['load_amplitude_N'])
    if h!=report['anchor_sha256']:raise RuntimeError('Anchor changed')
    for region in REGIONS:
        if conf[region]['source_sha256']!=report['regions'][region]['source_sha256'] or conf[region]['source_odb_sha256']!=report['regions'][region]['source_odb_sha256']:
            raise RuntimeError('B9A3 source changed '+region)
    verify_jobs(report,True)
    # A previous export may have failed *after* creating an empty directory.
    # Reuse only an empty directory; refuse to overwrite ANY existing outputs.
    if EX.exists():
        if not EX.is_dir() or any(EX.iterdir()):
            raise FileExistsError('Existing nonempty exports protected: '+str(EX))
        print('REUSING empty export directory left by a previous failed export:',EX)
    else:
        EX.mkdir()
    arrays={'load_amplitude_N':np.asarray(report['load_amplitude_N']),'anchor_sha256':np.asarray(h)}
    details=[]
    for region in REGIONS:
        prefix='L' if region=='inner_left' else 'R';baseline=Path(conf[region]['source_odb'])
        labels,X,conn,U0,RF0,_=extract_frame(m,region,baseline)
        arrays.update({f'labels_{prefix}':labels,f'X_{prefix}':X,f'conn_{prefix}':conn,
                       f'U0_{prefix}':U0,f'RF0_{prefix}':RF0})
        interface_ids=set(m.grid(a,region)['faces']['left']+m.grid(a,region)['faces']['right'])
        bc=np.isin(labels,list(interface_ids))
        for pattern in PATTERNS:
            for sign in (-1,1):
                name=job(region,pattern,sign)
                lab,x,c,u,rf,t=extract_frame(m,region,IN/(name+'.odb'))
                if not np.array_equal(lab,labels) or not np.allclose(x,X,atol=1e-9,rtol=0):raise RuntimeError('Wrong mesh')
                if np.max(abs(u[bc]-U0[bc]))>2e-6:raise RuntimeError('Changed imposed interface q: '+name)
                suffix=('P' if sign==1 else 'M')
                arrays[f'U_{prefix}_{pattern}_{suffix}']=u
                arrays[f'RF_{prefix}_{pattern}_{suffix}']=rf
                details.append(dict(job=name,region=region,pattern=pattern,step_time=t,
                                    odb_sha256=sha(IN/(name+'.odb')),
                                    max_boundary_U_shift_mm=float(np.max(abs(u[bc]-U0[bc])))))
                print('EXPORTED',name,flush=True)
    target=EX/'B9A11W2F2_FEM_load_pairs.npz'
    np.savez_compressed(str(target),**arrays)
    metadata=dict(stage='B9A11W2-F2',source_manifest_sha256=sha(IN/'B9A11W2F2_manifest.json'),
        payload_sha256=sha(target),anchor_sha256=h,load_amplitude_N=report['load_amplitude_N'],
        paired_jobs=8,not_a_full_tangent_matrix=True,not_full_7region_coupling=True,
        zero_new_training=True,regions=conf,entries=details)
    (EX/'B9A11W2F2_windows_summary.json').write_text(json.dumps(metadata,indent=2))
    print('EXPORT DONE:',EX)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['selftest','prepare','check','export'])
    p.add_argument('--load-N',type=float,default=2.0)
    a=p.parse_args()
    if not .05<=a.load_N<=10:p.error('Choose load between 0.05 and 10 N')
    if a.stage=='selftest':selftest();return
    if a.stage=='prepare':prepare(a.load_N);return
    if not (IN/'B9A11W2F2_manifest.json').is_file():raise FileNotFoundError('F2 manifest missing')
    info=json.loads((IN/'B9A11W2F2_manifest.json').read_text())
    if a.stage=='check':verify_jobs(info,True)
    else:export()
if __name__=='__main__':main()
