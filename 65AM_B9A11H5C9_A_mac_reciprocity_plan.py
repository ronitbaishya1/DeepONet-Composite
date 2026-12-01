#!/usr/bin/env python3
"""H5-C9A: read-only C4 tangent audit, 2 additional q-column FEM probe plan.
No solver changes, training, or claims of full Jacobian verification.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
RESULT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9/reciprocity_pilot01')
COLS={'inner_left':(5,6,'left_inner'),'inner_right':(14,15,'center_right')}
SCHEMA=['input_q_index_0based','output_q_index_0based','face','Abaqus_dg_dq_N_per_q','old_NO_dg_dq_N_per_q','trained_B5_Galerkin_dg_dq_N_per_q','force_scale_N']

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''): h.update(part)
    return h.hexdigest()

def sources(root):
    c4candidates=[root/'H5C5_source_C4/H5C4_component_derivatives.csv',
                  root/'H5C9_source_C4/H5C4_component_derivatives.csv']
    c4=next((p for p in c4candidates if p.is_file()),None)
    if c4 is None: raise FileNotFoundError('Missing H5C4_component_derivatives.csv. Copy H5C9_source_C4 folder from ZIP to Mac project root.')
    anc=root/'B9_coupled_anchor/B9_65V_anchor.npz'
    meta=root/'B9_coupled_anchor/B9_65V_anchor_manifest.json'
    for p in (anc,meta):
        if not p.is_file():raise FileNotFoundError('Missing original B9 anchor: '+str(p))
    m=json.loads(meta.read_text());ah=digest(anc)
    if ah!=m['anchor_sha256']:raise RuntimeError('Mac anchor/manifest SHA-256 mismatch')
    with np.load(anc,allow_pickle=False) as z:
        if 'c_scale' not in z:raise RuntimeError('65V anchor missing c_scale; use original B9 export, not a synthetic fixture')
        q=np.asarray(z['q'],float).reshape(-1);cs=np.asarray(z['c_scale'],float).reshape(-1)
    if q.shape!=(26,) or cs.shape!=(26,) or np.any(cs<=0):raise RuntimeError('Unexpected 26-mode q/c_scale')
    d=pd.read_csv(c4)
    if set(SCHEMA)-set(d):raise RuntimeError('C4 missing columns: '+str(set(SCHEMA)-set(d)))
    if len(d)!=18 or set(d.input_q_index_0based)!={6,15}:raise RuntimeError('Expected 18 C4 tangent modes for columns 6 and 15')
    if d[['input_q_index_0based','output_q_index_0based']].duplicated().any():raise RuntimeError('C4 duplicated indices')
    for region,(new,old,face) in COLS.items():
        sub=d[(d.input_q_index_0based==old)&(d.output_q_index_0based.isin([new,old]))]
        if len(sub)!=2 or set(sub.face)!={face}:raise RuntimeError('C4 lacks pairing rows '+region)
    return c4,d,anc,ah,q,cs

def selftest():
    D=np.array([[4.,2.],[2.,7.]]);s=np.linalg.eigvalsh(D)
    assert np.all(s>0) and abs(np.linalg.norm(D-D.T))<1e-12
    assert [(n,o) for n,o,_ in COLS.values()]==[(5,6),(14,15)]
    print('H5-C9A SELFTEST PASS: paired q indices and reciprocity algebra')

def audit(root,stage):
    c4,d,anc,ah,q,cs=sources(root)
    print('H5-C9A CHECK PASS | verified Mac 65V anchor; C4 columns q6 and q15; next q5 and q14')
    if stage=='check':return
    out=root/RESULT
    if out.exists():raise RuntimeError('Protected output exists; do not overwrite: '+str(out))
    out.mkdir(parents=True)
    rows=[]
    for region,(new,old,face) in COLS.items():
        seg=d[(d.input_q_index_0based==old)&(d.face==face)]
        for t in seg.itertuples():
            r={'region':region,'face':face,'input_q':old,'output_q':int(t.output_q_index_0based),
               'FEM_dg_dq_N':float(t.Abaqus_dg_dq_N_per_q),
               'old_dg_dq_N':float(t.old_NO_dg_dq_N_per_q),
               'trained_dg_dq_N':float(t.trained_B5_Galerkin_dg_dq_N_per_q),
               'c_scale_output_mm':float(cs[int(t.output_q_index_0based)]),
               'c_scale_input_mm':float(cs[old]),
               'K_FEM_energy_units':float(cs[int(t.output_q_index_0based)]*t.Abaqus_dg_dq_N_per_q)}
            rows.append(r)
    pd.DataFrame(rows).to_csv(out/'H5C9A_existing_column_audit.csv',index=False)
    # These are design-only columns: no 26x26 symmetric/PSD claim is possible yet.
    plan={'stage':'H5-C9-A-reciprocity-plan','anchor_sha256':ah,'c4_source_sha256':digest(c4),
          'q_indexing':'zero_based','normalized_shift':0.01,'expected_jobs':4,
          'probe_pairs':{'inner_left':[5,6],'inner_right':[14,15]},
          'focus_faces':{'inner_left':'left_inner','inner_right':'center_right'},
          'no_training':True,'no_baseline_modification':True,
          'cases':[{'job':'C9_'+('L' if r=='inner_left' else 'R')+'_Q%02d_'%j+('M' if sign<0 else 'P'),
                    'region':r,'input_q_index_0based':j,'signed_normalized_shift':sign*.01,
                    'sign':sign} for r,(j,_,_) in COLS.items() for sign in (-1,1)]}
    path=out/'H5C9_plan.json';path.write_text(json.dumps(plan,indent=2)+'\n')
    (out/'H5C9_plan.sha256').write_text(digest(path)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # 26x26 matrix: explicitly mark missing entries as NaN; no imputation.
    fig,ax=plt.subplots(figsize=(9,7));jmat=np.full((26,26),np.nan)
    for t in d.itertuples():jmat[int(t.output_q_index_0based),int(t.input_q_index_0based)]=float(t.Abaqus_dg_dq_N_per_q)
    v=np.ma.masked_invalid(jmat);im=ax.imshow(v,aspect='equal',cmap='coolwarm');ax.set(xlabel='Input normalized q index (0-based)',ylabel='Output q mode index (0-based)',title='Measured FEM tangent coverage: 2/26 columns')
    ax.scatter([5,14],[5,14],marker='x',c='k',s=120,label='Next q columns');ax.legend(loc='upper left')
    fig.colorbar(im,ax=ax,label='dg/dq [N / normalized q]');fig.tight_layout();fig.savefig(out/'H5C9A_01_sparse_26x26_coverage.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));names=[];vold=[];vnew=[]
    for region,(new,old,face) in COLS.items():
        chunk=d[d.input_q_index_0based==old]
        for kind,key,dest in [('old','old_NO_dg_dq_N_per_q',vold),('trained','trained_B5_Galerkin_dg_dq_N_per_q',vnew)]:
            val=np.sqrt(np.mean(np.square((chunk[key]-chunk.Abaqus_dg_dq_N_per_q)/chunk.force_scale_N)));dest.append(float(val))
        names.append(region)
    x=np.arange(len(names));ax.bar(x-.18,vold,.36,label='Original NO');ax.bar(x+.18,vnew,.36,label='B5 + Galerkin');ax.set_xticks(x,names)
    ax.set(ylabel='Scaled derivative RMS error',title='Existing C4 data; do not mistake this for a complete Jacobian');ax.legend();fig.tight_layout();fig.savefig(out/'H5C9A_02_C4_error_baseline.png',dpi=200);plt.close(fig)
    print('H5-C9A GENERATED',out)
    print('TRANSFER to Windows ODBS\\H5C9_plan: H5C9_plan.json, H5C9_plan.sha256')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','plan']);ap.add_argument('--project',default=str(ROOT))
    a=ap.parse_args();selftest() if a.stage=='selftest' else audit(Path(a.project).expanduser().resolve(),a.stage)
