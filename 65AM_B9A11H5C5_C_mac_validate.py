#!/usr/bin/env python3
"""H5-C5C: read-only comparison of FROZEN C4 q slopes against NEW Abaqus q centers.

This is a holdout test of local *linearized* force response with anchor tangents,
NOT evaluation of the nonlinear neural operators at new centers. The models are
not changed and no full seven-region interface equilibrium is solved.
Place at /Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MAC_ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
DEFAULT_C4_DIR=Path('H5C5_source_C4')
DEFAULT_PLAN_DIR=Path('H5C5_plan')
DEFAULT_EXPORT_DIR=Path('H5C5_exports')
DEFAULT_RESULTS_DIR=Path('results/65AM_B9_coupled_feasibility/B9A11H5C5/holdout01')

OUTPUTS={6:{'left_inner':range(4,8),'center_left':range(8,13)},
        15:{'center_right':range(13,18),'right_inner':range(18,22)}}

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def project_path(root, value):
    """Project-root-relative by default; absolute paths are accepted."""
    p=Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (Path(root)/p).resolve()


def verify_mac_anchor(root, expected_sha):
    folder=Path(root)/'B9_coupled_anchor'
    af=folder/'B9_65V_anchor.npz'
    mf=folder/'B9_65V_anchor_manifest.json'
    if not af.is_file() or not mf.is_file():
        raise FileNotFoundError('Missing original Mac anchor '+str(folder))
    if digest(af)!=json.loads(mf.read_text()).get('anchor_sha256') or digest(af)!=expected_sha:
        raise RuntimeError('Mac original 65V anchor SHA differs from locked H5C5 plan')


def read_sources(data,plan_dir,export_dir):
    data=Path(data);plan_dir=Path(plan_dir);export_dir=Path(export_dir)
    p=plan_dir/'H5C5_plan.json';h=plan_dir/'H5C5_plan.sha256'
    w=plan_dir/'H5C5_frozen_C4_weights.csv'
    ex=export_dir/'H5C5_Abaqus_holdout_forces.csv'
    summary=export_dir/'H5C5_windows_summary.json'
    for f in (p,h,w,ex,summary,data/'H5C4_component_derivatives.csv',
              data/'H5C4_face_derivatives.csv',data/'H5C4_summary.json'):
        if not f.is_file():raise FileNotFoundError(f)
    if digest(p)!=h.read_text().strip():raise RuntimeError('Plan SHA invalid')
    man=json.loads(p.read_text());su=json.loads(summary.read_text())
    if su['stage']!='H5-C5-B-exported' or su['plan_sha256']!=digest(p) or su['anchor_sha256']!=man['anchor_sha256']:
        raise RuntimeError('Windows reference export is not from this locked plan')
    if digest(ex)!=su['Abaqus_csv_sha256'] or digest(w)!=man['weights_csv_sha256']:
        raise RuntimeError('Modified holdout export or model coefficients')
    for key,filename in [('components_sha256','H5C4_component_derivatives.csv'),
                         ('faces_sha256','H5C4_face_derivatives.csv'),
                         ('summary_sha256','H5C4_summary.json')]:
        if digest(data/filename)!=man['source_sha256'][key]:raise RuntimeError('H5C4 source changed since C5A')
    c=pd.read_csv(data/'H5C4_component_derivatives.csv')
    weights=pd.read_csv(w)
    raw=pd.read_csv(ex)
    if len(c)!=18 or len(weights)!=4 or len(raw)!=72 or int(su.get('new_odb_count'))!=8:
        raise RuntimeError('Wrong C4/holdout dimensions')
    numerical=['Abaqus_g_N','max_prescribed_U_gap_mm','center_normalized_q_shift','total_normalized_q_shift']
    if not np.isfinite(raw[numerical].to_numpy(dtype=float)).all():
        raise RuntimeError('Nonfinite new Abaqus reaction data')
    if (raw.max_prescribed_U_gap_mm<0).any():raise RuntimeError('Negative Abaqus BC gap')
    if raw[['job','face','output_q_index_0based']].duplicated().any():raise RuntimeError('Duplicated Abaqus holdout entries')
    expected_jobs={rec['job']:rec for rec in man['cases']}
    if set(raw.job)!=set(expected_jobs):raise RuntimeError('Extra/missing Abaqus jobs')
    for job,df in raw.groupby('job'):
        rec=expected_jobs[job]
        if len(df)!=9 or (df.region!=rec['region']).any() or (df.input_q_index_0based!=rec['input_q_index_0based']).any():
            raise RuntimeError('Wrong job layout '+job)
        for key in ['fd_sign','center_normalized_q_shift','total_normalized_q_shift']:
            if not np.allclose(df[key].to_numpy(float),float(rec[key]),rtol=0,atol=1e-10):
                raise RuntimeError('Plan and Abaqus case disagree: '+job+' '+key)
        allowed={(fc,k) for fc,rg in OUTPUTS[rec['input_q_index_0based']].items() for k in rg}
        if set(zip(df.face,df.output_q_index_0based))!=allowed:
            raise RuntimeError('Unexpected q output mode or interface '+job)
        if (df.max_prescribed_U_gap_mm>=1e-5).any():raise RuntimeError('Abaqus BC error '+job)
    assert not c[['input_q_index_0based','output_q_index_0based']].duplicated().any()
    if set(weights.face)!=set(c.face):raise RuntimeError('Frozen face weights not matching H5C4 source')
    if ((weights.alpha<0)|(weights.alpha>1)).any():raise RuntimeError('Invalid mixing coefficient')
    return c,weights,raw,man,su

def form_slope_table(c,weights,raw,step):
    # The centered finite difference has two Abaqus jobs at each NEW center.
    group=['input_q_index_0based','center_normalized_q_shift','face','output_q_index_0based']
    pair=raw.pivot(index=group,columns='fd_sign',values='Abaqus_g_N')
    if len(pair)!=36 or not {-1,1}.issubset(set(pair.columns)) or pair.isna().any().any():
        raise RuntimeError('Expected 36 complete +/- FEM derivative pairs')
    fd=((pair[1]-pair[-1])/(2*step)).rename('Abaqus_newcenter_slope_N_per_q').reset_index()
    old=c[['input_q_index_0based','output_q_index_0based','face',
           'Abaqus_dg_dq_N_per_q','old_NO_dg_dq_N_per_q',
           'trained_B5_Galerkin_dg_dq_N_per_q','force_scale_N']]
    x=fd.merge(old,on=['input_q_index_0based','output_q_index_0based','face'],validate='many_to_one')
    x=x.merge(weights[['face','alpha']],on='face',validate='many_to_one')
    if len(x)!=36 or x.isna().any().any():raise RuntimeError('Missing C4 prediction join')
    x['frozen_blend_dg_dq_N_per_q']=x.old_NO_dg_dq_N_per_q+x.alpha*(x.trained_B5_Galerkin_dg_dq_N_per_q-x.old_NO_dg_dq_N_per_q)
    for label,col in [('old','old_NO_dg_dq_N_per_q'),('trained','trained_B5_Galerkin_dg_dq_N_per_q'),('blend','frozen_blend_dg_dq_N_per_q')]:
        x[label+'_scaled_error_per_q']=(x[col]-x.Abaqus_newcenter_slope_N_per_q)/x.force_scale_N
    x['FEM_local_tangent_change_scaled_per_q']=(x.Abaqus_newcenter_slope_N_per_q-x.Abaqus_dg_dq_N_per_q)/x.force_scale_N
    return x

def rms(x):
    a=np.asarray(x,float)
    return float(np.sqrt(np.mean(a*a)))

def evaluate(data,plan,exp,out):
    c,w,r,man,su=read_sources(data,plan,exp)
    t=form_slope_table(c,w,r,float(man['finite_difference_normalized_q']))
    by=[]
    for (face,center),g in t.groupby(['face','center_normalized_q_shift'],sort=True):
        by.append({'face':face,'center_q_shift':center,'n_modes':len(g),
                   'old_scaled_RMS':rms(g.old_scaled_error_per_q),
                   'trained_scaled_RMS':rms(g.trained_scaled_error_per_q),
                   'blend_scaled_RMS':rms(g.blend_scaled_error_per_q),
                   'FEM_tangent_drift_scaled_RMS':rms(g.FEM_local_tangent_change_scaled_per_q),
                   'alpha_frozen_from_C4':float(g.alpha.iloc[0])})
    summary=pd.DataFrame(by)
    overall={key:rms(t[key+'_scaled_error_per_q']) for key in ('old','trained','blend')}
    face_worsen=bool(np.any(summary.blend_scaled_RMS > summary.old_scaled_RMS*(1+0.01)))
    gate=bool(overall['blend'] <=.95*overall['old'] and not face_worsen)
    result={'stage':'H5-C5-C','holdout_odb_count':8,'heldout_centers':[-.04,.04],
        'output_derivatives_compared':len(t),'source_C4_training_used_for_alpha_only':True,
        'sources_frozen':True,'comparison_scope':'FROZEN ANCHOR TANGENTS projected to shifted centers, NOT fresh NO forward evaluations',
        'overall_scaled_RMS':overall,'gain_vs_old_pct':100*(1-overall['blend']/overall['old']),
        'any_center_face_blend_worse_than_old_by_more_than_1pct':face_worsen,
        'diagnostic_local_tangent_gate_pass':gate,
        'full_26_by_26_jacobian_verified':False,'seven_region_solver_approved':False,
        'max_FEM_local_tangent_change_scaled':float(np.max(np.abs(t.FEM_local_tangent_change_scaled_per_q)))}
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise RuntimeError('Refusing to overwrite previous C5 results '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    t.to_csv(out/'H5C5_heldout_component_derivatives.csv',index=False)
    summary.to_csv(out/'H5C5_heldout_face_metrics.csv',index=False)
    (out/'H5C5_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    # Nonessential visualization: no impact on locked data or pass/fail decision.
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(11,5.5))
        labels=[f"{r.face}\nq={r.center_q_shift:+.2f}" for r in summary.itertuples()]
        xx=np.arange(len(summary));barw=.25
        ax.bar(xx-barw,summary.old_scaled_RMS,width=barw,label='Original NO (frozen C4)')
        ax.bar(xx,summary.trained_scaled_RMS,width=barw,label='B5+Galerkin (frozen C4)')
        ax.bar(xx+barw,summary.blend_scaled_RMS,width=barw,label='Guarded blend (C4 fitted)')
        ax.set_xticks(xx,labels,rotation=35,ha='right')
        ax.set_ylabel('RMS derivative error / 65V component force scale, per q')
        ax.set_title('H5-C5: shifted-center Abaqus derivatives vs frozen C4 tangents')
        ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout()
        fig.savefig(out/'H5C5_heldout_face_comparison.png',dpi=160);plt.close(fig)
    except ImportError:
        print('Matplotlib not installed: skipping optional plot.')
    print(summary.to_string(index=False,float_format=lambda f:'%.6f'%f))
    print('\nC5C local tangent overall:',overall,'| gate:',gate)
    print('Crucial limitation: frozen anchor-slope extrapolation is NOT newly evaluated nonlinear NO behavior.')
    print('No checkpoint changed and NO new seven-region coupled solve authorized.')
    return result

def selftest():
    import tempfile
    s=pd.DataFrame({'face':['test']*4,'fd_sign':[-1,1,-1,1],
                    'Abaqus_g_N':[1.,3.,4.,6.]})
    assert rms([3.,4.])==np.sqrt(12.5)
    assert ((3.-1.)/(.02))==100.
    print('C5C SELFTEST PASS')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['selftest','check','run'])
    p.add_argument('--project',default=str(MAC_ROOT),help='Mac project root')
    p.add_argument('--data-dir',default=str(DEFAULT_C4_DIR),help='Relative to project root unless absolute')
    p.add_argument('--plan-dir',default=str(DEFAULT_PLAN_DIR),help='Relative to project root unless absolute')
    p.add_argument('--exports',default=str(DEFAULT_EXPORT_DIR),help='Relative to project root unless absolute')
    p.add_argument('--out',default=str(DEFAULT_RESULTS_DIR),help='Relative to project root unless absolute')
    a=p.parse_args()
    if a.stage=='selftest':return selftest()
    root=Path(a.project).expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError('Mac project root not found: '+str(root))
    data=project_path(root,a.data_dir);plan=project_path(root,a.plan_dir)
    exports=project_path(root,a.exports);out=project_path(root,a.out)
    c0,w0,r0,man0,su0=read_sources(data,plan,exports)
    verify_mac_anchor(root,man0['anchor_sha256'])
    if a.stage=='check':
        print('C5C CHECK PASS | Mac root: '+str(root))
        print('8 Abaqus holdout ODBs; Mac anchor, C4 sources and frozen weights verified.');return
    evaluate(data,plan,exports,out)
if __name__=='__main__':main()
