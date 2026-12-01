#!/usr/bin/env python3
"""H5-C6D: explain trained B5 H5-C4 anchor-Jacobian mismatch.

READ ONLY with respect to original 65V, H5-C4, H5-C5, H5-C6A/B,
all checkpoints and all Abaqus outputs. Only NEW diagnostic folders are written.

Stages:
  selftest: no inputs required
  audit: compare the already-generated 18 anchor tangent entries and 36 held-out
         raw fresh model derivatives. Does not approve a blend.
  probe: recompute trained B5 anchor tangent at 4 finite-difference steps to
         investigate numerical differentiation; requires original B5 research files.

Mac root: /Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C6')
KEY=['input_q_index_0based','face','output_q_index_0based']
FD_STEPS=(0.005,0.01,0.02,0.04)

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def rms(values):
    a=np.asarray(values,dtype=float)
    if len(a)==0 or not np.isfinite(a).all():raise RuntimeError('Empty/nonfinite diagnostics')
    return float(np.sqrt(np.mean(a*a)))

def write_new(folder,tables,summary):
    if folder.exists():
        raise RuntimeError('Diagnostic output already exists; original kept unchanged: '+str(folder))
    folder.mkdir(parents=True)
    for name,frame in tables.items():
        frame.to_csv(folder/name,index=False)
    (folder/'H5C6_D_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('DIAGNOSTIC OUTPUT:',folder)

def inputs(root):
    paths={
      'plan':root/'H5C5_plan'/'H5C5_plan.json',
      'plan_sha':root/'H5C5_plan'/'H5C5_plan.sha256',
      'c4':root/'H5C5_source_C4'/'H5C4_component_derivatives.csv',
      'c5':root/BASE.parent/'B9A11H5C5'/'holdout01'/'H5C5_heldout_component_derivatives.csv',
      'old':root/'H5C6_original_NO_export'/'H5C6_original_NO_fresh_derivatives.csv',
      'old_meta':root/'H5C6_original_NO_export'/'H5C6_original_NO_summary.json',
      'b5':root/BASE/'B5_fresh_q01'/'H5C6_trained_B5_fresh_derivatives.csv',
      'b5_meta':root/BASE/'B5_fresh_q01'/'H5C6_trained_B5_summary.json',
    }
    # Correct H5C5 location is a sibling of H5C6 beneath the research tree.
    paths['c5']=root/'results'/'65AM_B9_coupled_feasibility'/'B9A11H5C5'/'holdout01'/'H5C5_heldout_component_derivatives.csv'
    for name,p in paths.items():
        if not p.is_file():raise FileNotFoundError('%s missing: %s'%(name,p))
    if digest(paths['plan'])!=paths['plan_sha'].read_text().strip():
        raise RuntimeError('Locked H5-C5 plan SHA mismatch')
    plan=json.loads(paths['plan'].read_text())
    if digest(paths['c4'])!=plan['source_sha256']['components_sha256']:
        raise RuntimeError('H5-C4 source checksum mismatch')
    for lab in ('old','b5'):
        meta=json.loads(paths[lab+'_meta'].read_text())
        if meta.get('csv_sha256')!=digest(paths[lab]) or meta.get('plan_sha256')!=digest(paths['plan']):
            raise RuntimeError('%s H5-C6 metadata checksum mismatch'%lab)
        if meta.get('anchor_sha256')!=plan.get('anchor_sha256') or int(meta.get('derivative_rows',-1))!=54:
            raise RuntimeError('%s H5-C6 anchor/count mismatch'%lab)
    frames={k:pd.read_csv(paths[k]) for k in ('c4','c5','old','b5')}
    for k,n in [('c4',18),('c5',36),('old',54),('b5',54)]:
        if len(frames[k])!=n:raise RuntimeError('Unexpected %s entries: %d'%(k,len(frames[k])))
    return plan,frames

def anchor_rows(frames):
    c4=frames['c4'].copy()
    old=frames['old'].loc[frames['old'].center_normalized_q_shift==0].copy()
    b5=frames['b5'].loc[frames['b5'].center_normalized_q_shift==0].copy()
    d=c4.merge(old[KEY+['fresh_old_NO_dg_dq_N_per_q']],on=KEY,how='left',validate='one_to_one')
    d=d.merge(b5[KEY+['fresh_trained_B5_Galerkin_dg_dq_N_per_q']],on=KEY,how='left',validate='one_to_one')
    if len(d)!=18 or d[['fresh_old_NO_dg_dq_N_per_q','fresh_trained_B5_Galerkin_dg_dq_N_per_q']].isna().any().any():
        raise RuntimeError('Incomplete anchor B5 / original NO matching')
    d['old_scaled_reproduction']=(d.fresh_old_NO_dg_dq_N_per_q-d.old_NO_dg_dq_N_per_q)/d.force_scale_N
    d['B5_scaled_reproduction']=(d.fresh_trained_B5_Galerkin_dg_dq_N_per_q-d.trained_B5_Galerkin_dg_dq_N_per_q)/d.force_scale_N
    d['abs_B5_scaled_reproduction']=d.B5_scaled_reproduction.abs()
    return d

def audit(root):
    plan,frames=inputs(root)
    d=anchor_rows(frames)
    group=[]
    for face,g in d.groupby('face',sort=True):
        x=g.trained_B5_Galerkin_dg_dq_N_per_q.to_numpy(float)
        y=g.fresh_trained_B5_Galerkin_dg_dq_N_per_q.to_numpy(float)
        denom=float(np.dot(x,x))
        group.append(dict(face=face,n_modes=len(g),old_anchor_RMS=rms(g.old_scaled_reproduction),
                          B5_anchor_RMS=rms(g.B5_scaled_reproduction),
                          B5_max_abs_scaled=float(g.abs_B5_scaled_reproduction.max()),
                          best_scalar_y_over_x=float(np.dot(x,y)/denom) if denom>1e-20 else None))
    gd=pd.DataFrame(group)
    c5=frames['c5'].copy()
    old=frames['old'].loc[frames['old'].center_normalized_q_shift!=0]
    b5=frames['b5'].loc[frames['b5'].center_normalized_q_shift!=0]
    fullkey=['input_q_index_0based','center_normalized_q_shift','face','output_q_index_0based']
    z=c5[fullkey+['Abaqus_newcenter_slope_N_per_q','force_scale_N']].merge(
        old[fullkey+['fresh_old_NO_dg_dq_N_per_q']],on=fullkey,validate='one_to_one').merge(
        b5[fullkey+['fresh_trained_B5_Galerkin_dg_dq_N_per_q']],on=fullkey,validate='one_to_one')
    if len(z)!=36:raise RuntimeError('Incomplete H5-C5 heldout rows')
    z['old_fresh_scaled_error']=(z.fresh_old_NO_dg_dq_N_per_q-z.Abaqus_newcenter_slope_N_per_q)/z.force_scale_N
    z['B5_fresh_scaled_error']=(z.fresh_trained_B5_Galerkin_dg_dq_N_per_q-z.Abaqus_newcenter_slope_N_per_q)/z.force_scale_N
    held=[]
    for (face,shift),g in z.groupby(['face','center_normalized_q_shift'],sort=True):
        held.append(dict(face=face,center_shift=float(shift),n_modes=len(g),
                         original_fresh_RMS=rms(g.old_fresh_scaled_error),
                         B5_fresh_RMS=rms(g.B5_fresh_scaled_error)))
    held=pd.DataFrame(held)
    o=rms(d.old_scaled_reproduction); b=rms(d.B5_scaled_reproduction)
    summary=dict(stage='H5-C6-D-audit',anchor_old_RMS=o,anchor_B5_RMS=b,
        required_anchor_tolerance_RMS=0.005,
        C4_B5_reproduction_pass=bool(b<=.005),
        old_fresh_vs_heldout_Abaqus_RMS=rms(z.old_fresh_scaled_error),
        B5_fresh_vs_heldout_Abaqus_RMS=rms(z.B5_fresh_scaled_error),
        C5_frozen_blend_weights_reused=False,
        solver_approved=False,
        note='These are direct descriptive comparisons only. B5 does not reproduce the C4 reference, so the guarded H5-C5 blend must NOT be promoted as independently validated H5-C6 until source mismatch is explained.')
    folder=root/BASE/'mismatch_audit01'
    write_new(folder,{
      'H5C6_D_anchor_row_mismatches.csv':d.sort_values('abs_B5_scaled_reproduction',ascending=False),
      'H5C6_D_anchor_face_mismatches.csv':gd,
      'H5C6_D_heldout_raw_model_errors.csv':z,
      'H5C6_D_heldout_face_errors.csv':held,
    },summary)
    print('\nH5-C6D Anchor RMS: old=%.8g B5=%.8g (tolerance 0.005)'%(o,b))
    print('\nAnchor per face:\n'+gd.to_string(index=False,float_format=lambda a:'%.6f'%a))
    print('\nRaw fresh candidates at shifted FEM centers:\n'+held.to_string(index=False,float_format=lambda a:'%.6f'%a))
    print('\nNo blend gate has been passed or changed.')

def probe(root):
    plan,frames=inputs(root)
    anchor=anchor_rows(frames)
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    B=importlib.import_module('65AM_B9A11H5C6_B_mac_trained_B5')
    _,q,scale,_=B.load(root)
    evaluate=B.evaluator(root)
    face_order=B.FACES;counts=B.COUNTS
    starts={};start=0
    for face,n in zip(face_order,counts):starts[face]=start;start+=n
    rows=[]
    for qi in (6,15):
        for step in FD_STEPS:
            plus=q.copy();minus=q.copy()
            plus[qi]+=step;minus[qi]-=step
            qp=evaluate(plus,scale);qm=evaluate(minus,scale)
            for face in B.SELECT[qi]:
                for mode in range(counts[face_order.index(face)]):
                    rows.append(dict(input_q_index_0based=qi,face=face,
                         output_q_index_0based=starts[face]+mode,fd_step=step,
                         probe_B5_tangent_N_per_q=float((qp[face][mode]-qm[face][mode])/(2*step))))
            print('PROBE DONE q=%d step=%.4f'%(qi,step),flush=True)
    probe=pd.DataFrame(rows)
    joined=probe.merge(anchor[KEY+['trained_B5_Galerkin_dg_dq_N_per_q','fresh_trained_B5_Galerkin_dg_dq_N_per_q','force_scale_N']],
                       on=KEY,validate='many_to_one')
    joined['probe_vs_C4_scaled']=(joined.probe_B5_tangent_N_per_q-joined.trained_B5_Galerkin_dg_dq_N_per_q)/joined.force_scale_N
    joined['probe_vs_C6_B_scaled']=(joined.probe_B5_tangent_N_per_q-joined.fresh_trained_B5_Galerkin_dg_dq_N_per_q)/joined.force_scale_N
    stats=[]
    for step,g in joined.groupby('fd_step'):
        stats.append(dict(fd_step=float(step),n_modes=len(g),
             RMS_vs_C4=rms(g.probe_vs_C4_scaled),RMS_vs_C6_B=rms(g.probe_vs_C6_B_scaled)))
    stats=pd.DataFrame(stats)
    best=stats.loc[stats.RMS_vs_C4.idxmin()]
    summary=dict(stage='H5-C6-D-step-probe',steps=list(FD_STEPS),
        probe_0p01_matches_C6_B=bool(float(stats.loc[np.isclose(stats.fd_step,.01),'RMS_vs_C6_B'].iloc[0])<0.0005),
        smallest_C4_difference_step=float(best.fd_step),
        smallest_C4_difference_RMS=float(best.RMS_vs_C4),
        note='Finite-difference step consistency diagnostic only; changing the step to fit C4 is not validation. Do not overwrite any original H5-C6 outputs or use these data to refit frozen blending weights.')
    write_new(root/BASE/'fd_probe01',{
        'H5C6_D_fd_probe_per_mode.csv':joined,
        'H5C6_D_fd_probe_summary.csv':stats,
    },summary)
    print('\nFinite difference step audit:\n'+stats.to_string(index=False,float_format=lambda a:'%.8g'%a))

def selftest():
    assert abs(rms([3.,4.])-np.sqrt(12.5))<1e-12
    assert sum([4,4,5,5,4,4])==26
    print('H5C6D SELFTEST PASS')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','audit','probe'],required=True)
    p.add_argument('--project',default=str(DEFAULT_ROOT))
    args=p.parse_args()
    if args.stage=='selftest':return selftest()
    root=Path(args.project).expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    if args.stage=='audit':return audit(root)
    return probe(root)

if __name__=='__main__':main()
