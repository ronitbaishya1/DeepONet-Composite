#!/usr/bin/env python3
"""H5-C6C: compare FRESH old NO and B5 force Jacobians vs held-out H5-C5 Abaqus.
No training, no FEM jobs, no use of holdout for choosing face blend weights.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
MAC=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
SRC_C5=Path('results/65AM_B9_coupled_feasibility/B9A11H5C5/holdout01')
SRC_B5=Path('results/65AM_B9_coupled_feasibility/B9A11H5C6/B5_fresh_q01')
SRC_OLD=Path('H5C6_original_NO_export')
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C6/freshq01')
KEY=['input_q_index_0based','center_normalized_q_shift','face','output_q_index_0based']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def rms(z):
    x=np.asarray(z,float)
    return float(np.sqrt(np.mean(x*x)))

def unique_frame(f,expect,name):
    if len(f)!=expect or f[KEY].duplicated().any():
        raise RuntimeError('%s expected %d unique derivatives; got %d'%(name,expect,len(f)))
    if not np.isfinite(f.select_dtypes(include=['number']).to_numpy(dtype=float)).all():
        raise RuntimeError(name+' includes nonfinite entries')
    return f

def selftest():
    x=pd.DataFrame([dict(zip(KEY,(6,-.04,'left_inner',4)),ref=2.,one=1.,two=3.)])
    assert abs((1.-2.)/2.)==.5
    a=0.25; assert abs(1.+a*(3.-1.)-1.5)<1e-12
    assert unique_frame(x,1,'test') is not None
    print('H5C6C SELFTEST PASS')

def check_sources(root):
    planfn=root/'H5C5_plan'/'H5C5_plan.json'
    planhash=root/'H5C5_plan'/'H5C5_plan.sha256'
    wfn=root/'H5C5_plan'/'H5C5_frozen_C4_weights.csv'
    cf=root/'H5C5_source_C4'/'H5C4_component_derivatives.csv'
    c5=root/SRC_C5/'H5C5_heldout_component_derivatives.csv'
    oldf=root/SRC_OLD/'H5C6_original_NO_fresh_derivatives.csv'
    oldm=root/SRC_OLD/'H5C6_original_NO_summary.json'
    b5f=root/SRC_B5/'H5C6_trained_B5_fresh_derivatives.csv'
    b5m=root/SRC_B5/'H5C6_trained_B5_summary.json'
    for f in (planfn,planhash,wfn,cf,c5,oldf,oldm,b5f,b5m):
        if not f.is_file():raise FileNotFoundError('Required prior output not found: '+str(f))
    if sha(planfn)!=planhash.read_text().strip():raise RuntimeError('Locked C5 plan checksum wrong')
    plan=json.loads(planfn.read_text())
    if sha(wfn)!=plan['weights_csv_sha256'] or sha(cf)!=plan['source_sha256']['components_sha256']:
        raise RuntimeError('Locked C4 weights/source changed')
    om=json.loads(oldm.read_text());bm=json.loads(b5m.read_text())
    for label,meta,path in [('Old',om,oldf),('B5',bm,b5f)]:
        if meta['anchor_sha256']!=plan['anchor_sha256'] or meta['plan_sha256']!=sha(planfn):
            raise RuntimeError(label+' fresh run has a different source anchor or plan')
        if meta['csv_sha256']!=sha(path) or int(meta['derivative_rows'])!=54:
            raise RuntimeError(label+' fresh CSV checksum/shape mismatch')
    old=unique_frame(pd.read_csv(oldf),54,'fresh original NO')
    b5=unique_frame(pd.read_csv(b5f),54,'fresh trained B5')
    c4=pd.read_csv(cf)
    c5=unique_frame(pd.read_csv(c5),36,'heldout FEM C5')
    weights=pd.read_csv(wfn)
    if not len(c4)==18 or not len(weights)==4:
        raise RuntimeError('Original C4 data shape changed')
    for label,df in [('old',old),('b5',b5)]:
        if set(df.center_normalized_q_shift.round(7))!={-.04,.04,0.}:
            raise RuntimeError('Wrong '+label+' shifted centers')
    expected={(int(a),float(c),str(f),int(o)) for a,c,f,o in c5[KEY].itertuples(index=False,name=None)}
    for label,df in [('old',old),('b5',b5)]:
        chosen=df.loc[df.center_normalized_q_shift!=0]
        got={(int(a),float(c),str(f),int(o)) for a,c,f,o in chosen[KEY].itertuples(index=False,name=None)}
        if got!=expected:raise RuntimeError(label+' fresh model input q/mode layout differs from heldout FEM')
    if set(weights.face)!=set(c4.face):raise RuntimeError('Frozen alpha faces wrong')
    return c4,c5,weights,old,b5

def compare(root,check_only=False):
    c4,c5,weights,old,b5=check_sources(root)
    # Exact anchor q sensitivity reproduction: prevents wrong force model / PCA ordering.
    c4key=['input_q_index_0based','face','output_q_index_0based']
    at0=old.loc[old.center_normalized_q_shift==0].merge(
        b5.loc[b5.center_normalized_q_shift==0],on=KEY,validate='one_to_one')
    check=at0.merge(c4,on=c4key,validate='one_to_one')
    if len(check)!=18:raise RuntimeError('18 anchor entries did not join')
    check['old_C4_reproduction_scaled']=(check.fresh_old_NO_dg_dq_N_per_q-check.old_NO_dg_dq_N_per_q)/check.force_scale_N
    check['B5_C4_reproduction_scaled']=(check.fresh_trained_B5_Galerkin_dg_dq_N_per_q-check.trained_B5_Galerkin_dg_dq_N_per_q)/check.force_scale_N
    olddiff=rms(check.old_C4_reproduction_scaled); b5diff=rms(check.B5_C4_reproduction_scaled)
    print('H5C6 anchor reproduction RMS normalized: old NO %.7g | B5 %.7g'%(olddiff,b5diff))
    if check_only:return
    dest=root/OUT
    if dest.exists() and any(dest.iterdir()):raise RuntimeError('Output exists, refusing overwrite: '+str(dest))
    dest.mkdir(parents=True)
    check.to_csv(dest/'H5C6_anchor_reproduction.csv',index=False)
    # Never silently report a successful comparison when original C4 models
    # differ from the live models at the SAME saved 65V q.
    if olddiff>.005 or b5diff>.005:
        msg='C4 anchor tangent reproduction failed. Review H5C6_anchor_reproduction.csv before proceeding.'
        (dest/'H5C6_STOP.txt').write_text(msg+'\n')
        raise RuntimeError(msg+' old=%.6g B5=%.6g'%(olddiff,b5diff))
    f_old=old.loc[old.center_normalized_q_shift!=0]
    f_b5=b5.loc[b5.center_normalized_q_shift!=0]
    joined=c5.merge(f_old,on=KEY,validate='one_to_one').merge(f_b5,on=KEY,validate='one_to_one')
    joined=joined.merge(weights[['face','alpha']],on='face',validate='many_to_one',suffixes=('','_frozen'))
    if len(joined)!=36:raise RuntimeError('Wrong number of joined fresh q comparisons')
    if not np.allclose(joined['alpha'],joined['alpha_frozen'],rtol=0,atol=1e-10):
        raise RuntimeError('C5 frozen alpha disagrees with original locked C4 face weights')
    a=joined['alpha_frozen'].to_numpy(float)
    joined['fresh_blend_N_per_q']=joined.fresh_old_NO_dg_dq_N_per_q+a*(joined.fresh_trained_B5_Galerkin_dg_dq_N_per_q-joined.fresh_old_NO_dg_dq_N_per_q)
    ref=joined.Abaqus_newcenter_slope_N_per_q.to_numpy(float)
    scale=joined.force_scale_N.to_numpy(float)
    choices={'old_frozen_C4':joined.old_NO_dg_dq_N_per_q,
             'blend_frozen_C4':joined.frozen_blend_dg_dq_N_per_q,
             'old_fresh_q':joined.fresh_old_NO_dg_dq_N_per_q,
             'trained_B5_fresh_q':joined.fresh_trained_B5_Galerkin_dg_dq_N_per_q,
             'blend_fresh_q':joined.fresh_blend_N_per_q}
    totals={}
    for label,val in choices.items():
        e=(np.asarray(val,float)-ref)/scale
        joined[label+'_scaled_error']=e
        totals[label]=rms(e)
    group=[]
    for (fc,center),g in joined.groupby(['face','center_normalized_q_shift'],sort=True):
        data={'face':fc,'center_normalized_q_shift':float(center),'n_modes':len(g)}
        for label in choices:data[label+'_RMS']=rms(g[label+'_scaled_error'])
        group.append(data)
    face_df=pd.DataFrame(group)
    oldfresh=totals['old_fresh_q']; mixfresh=totals['blend_fresh_q']
    gain=100*(oldfresh-mixfresh)/max(oldfresh,1e-14)
    worsened=((face_df.blend_fresh_q_RMS-face_df.old_fresh_q_RMS)/np.maximum(face_df.old_fresh_q_RMS,1e-14)>0.01)
    pass_local=bool(gain>=5. and not worsened.any() and mixfresh<totals['old_frozen_C4'])
    result={'stage':'H5-C6-C','scope':'TRUE fresh NO re-evaluation at two shifted q centers, 2 of 26 q columns, fixed-q NO subdomains',
            'n_Abaqus_holdout_ODB':8,'n_derivative_rows':36,
            'C4_anchor_old_model_difference_RMS':olddiff,
            'C4_anchor_trained_B5_difference_RMS':b5diff,
            'RMS_scaled_derivative_errors':totals,
            'fresh_blend_gain_vs_fresh_old_pct':gain,
            'center_face_worse_by_more_than_1pct':bool(worsened.any()),
            'fresh_local_tangent_gate_pass':pass_local,
            'full_26_by_26_jacobian_verified':False,
            'seven_region_solver_approved':False,
            'Abaqus_solve_required_next':False,
            'caution':'C5 Abaqus centers were not used for alpha selection; force model and α remain frozen. This comparison is not a coupled force-balance validation.'}
    joined.to_csv(dest/'H5C6_fresh_component_comparison.csv',index=False)
    face_df.to_csv(dest/'H5C6_fresh_face_metrics.csv',index=False)
    (dest/'H5C6_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(face_df.to_string(index=False,float_format=lambda x:'%.6f'%x))
    print('\nH5C6 SUMMARY: '+json.dumps(result,indent=2))
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labs=[r.face+' '+('%+.2f'%r.center_normalized_q_shift) for r in face_df.itertuples()]
        xs=np.arange(len(labs)); width=.22
        fig,ax=plt.subplots(figsize=(13,5.5))
        for i,(lab,k) in enumerate([('Original fresh','old_fresh_q_RMS'),('B5 fresh','trained_B5_fresh_q_RMS'),('Blend fresh','blend_fresh_q_RMS')]):
            ax.bar(xs+(i-1)*width,face_df[k],width,label=lab)
        ax.set_xticks(xs);ax.set_xticklabels(labs,rotation=35,ha='right')
        ax.set_ylabel('RMS derivative error / 65V force scale, per normalized q')
        ax.set_title('H5-C6: actual fresh NO q-tangents versus Abaqus at held-out shifted q')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout()
        fig.savefig(dest/'H5C6_fresh_face_comparison.png',dpi=170);plt.close(fig)
    except ImportError:
        print('Matplotlib unavailable; CSV and JSON created successfully')
    print('H5C6 OUTPUT:',str(dest))
    if not pass_local:print('CAUTION: fresh-q tangent gate did not pass; DO NOT deploy into 7-region coupling')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','run'))
    p.add_argument('--project',default=str(MAC))
    a=p.parse_args()
    if a.stage=='selftest':return selftest()
    root=Path(a.project).expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    compare(root,a.stage=='check')
if __name__=='__main__':main()
