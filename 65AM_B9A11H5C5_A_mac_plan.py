#!/usr/bin/env python3
"""H5-C5A: frozen calibration from H5-C4 and a new fixed-q Abaqus holdout plan.

Mac project: /Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite

Place this script at the MAC project root alongside 65AM_B9_mac_saved_state.py.
Runs locally with NumPy and pandas. Does not modify checkpoints, 65V, or Abaqus.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MAC_ROOT = Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
DEFAULT_C4_DIR = Path('H5C5_source_C4')
DEFAULT_PLAN_DIR = Path('H5C5_plan')

EXPECTED = {'left_inner':(6,4), 'center_left':(6,5),
            'center_right':(15,5), 'right_inner':(15,4)}
CENTERS = (-0.04,0.04)
H = 0.01
RIDGE = 0.20

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def project_path(root, value):
    """Resolve project-relative paths against the explicit Mac project root."""
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (Path(root)/p).resolve()


def verify_mac_anchor(root, expected_sha):
    """Protect against mixing H5-C4 results with another 65V anchor."""
    base=Path(root)/'B9_coupled_anchor'
    af=base/'B9_65V_anchor.npz'
    mf=base/'B9_65V_anchor_manifest.json'
    if not af.is_file() or not mf.is_file():
        raise FileNotFoundError('Mac original 65V anchor must be in '+str(base))
    md=json.loads(mf.read_text())
    got=digest(af)
    if got!=md.get('anchor_sha256') or got!=expected_sha:
        raise RuntimeError('STOP: Mac B9_coupled_anchor does not match H5-C4 provenance')
    with np.load(af,allow_pickle=False) as z:
        if 'q' not in z or np.asarray(z['q']).shape!=(26,):
            raise RuntimeError('Mac anchor missing correct 26-mode q')
        for key in ('force_scale','old_NO_g'):
            if key not in z or np.asarray(z[key]).shape!=(26,):
                raise RuntimeError('Mac anchor missing '+key)
    return got


def load_source(folder):
    folder=Path(folder)
    fn=folder/'H5C4_component_derivatives.csv'
    fnface=folder/'H5C4_face_derivatives.csv'
    fnsummary=folder/'H5C4_summary.json'
    for f in (fn,fnface,fnsummary):
        if not f.is_file():raise FileNotFoundError(f)
    c=pd.read_csv(fn);faces=pd.read_csv(fnface);s=json.loads(fnsummary.read_text())
    if s.get('status')!='PASS' or s.get('stage')!='H5-C4' or set(s['q_columns'])!={6,15}:
        raise RuntimeError('Not the approved C4 derivative dataset')
    if len(c)!=18 or len(faces)!=4 or int(s['matched_output_modes'])!=18:
        raise RuntimeError('Unexpected C4 dimensions')
    if not np.isclose(float(s['delta_normalized_q']),H,rtol=0,atol=1e-12):
        raise RuntimeError('Unexpected C4 finite difference step')
    keys=['input_q_index_0based','output_q_index_0based']
    if c[keys].duplicated().any():raise RuntimeError('Duplicate C4 Jacobian entry')
    required=['Abaqus_dg_dq_N_per_q','old_NO_dg_dq_N_per_q',
      'trained_B5_Galerkin_dg_dq_N_per_q','force_scale_N',
      'Abaqus_plus_N','Abaqus_minus_N','Abaqus_anchor_N']
    if not np.isfinite(c[required].to_numpy(dtype=float)).all():raise RuntimeError('Nonfinite C4 data')
    if (c['force_scale_N']<=0).any():raise RuntimeError('Non-positive force scaling')
    for face,(qi,n) in EXPECTED.items():
        t=c[c.face==face];f=faces[faces.face==face]
        if len(t)!=n or len(f)!=1 or (t.input_q_index_0based!=qi).any():
            raise RuntimeError('Unexpected C4 face/q mapping: '+face)
        approx=(t.Abaqus_plus_N-t.Abaqus_minus_N)/(2*H)
        if not np.allclose(approx,t.Abaqus_dg_dq_N_per_q,atol=1e-8,rtol=1e-6):
            raise RuntimeError('C4 source central difference inconsistent: '+face)
        for nm,col in [('old','old_NO_dg_dq_N_per_q'),('new','trained_B5_Galerkin_dg_dq_N_per_q')]:
            e=((t[col]-t.Abaqus_dg_dq_N_per_q)/t.force_scale_N).to_numpy()
            reference=float(f.iloc[0][nm+'_slope_scaled_error_rms_per_q'])
            if not np.isclose(float(np.sqrt(np.mean(e*e))),reference,atol=2e-7,rtol=2e-5):
                raise RuntimeError('C4 aggregate inconsistency on '+face+' '+nm)
    return c,faces,s,{'components_sha256':digest(fn),
                      'faces_sha256':digest(fnface),'summary_sha256':digest(fnsummary)}

def choose_alpha(df, ridge=RIDGE):
    scale=df.force_scale_N.to_numpy(dtype=float)
    ref=df.Abaqus_dg_dq_N_per_q.to_numpy(dtype=float)/scale
    old=df.old_NO_dg_dq_N_per_q.to_numpy(dtype=float)/scale
    new=df.trained_B5_Galerkin_dg_dq_N_per_q.to_numpy(dtype=float)/scale
    d=new-old
    denom=(1+ridge)*np.dot(d,d)
    alpha=float(np.clip(-np.dot(old-ref,d)/denom,0.0,1.0)) if denom>1e-24 else 0.0
    oldr=float(np.sqrt(np.mean((old-ref)**2)))
    newr=float(np.sqrt(np.mean((new-ref)**2)))
    mixr=float(np.sqrt(np.mean((old+alpha*d-ref)**2)))
    return dict(alpha=alpha,old_C4_scaled_RMS=oldr,trained_C4_scaled_RMS=newr,
                blend_C4_scaled_RMS=mixr)

def selftest():
    d=pd.DataFrame({'force_scale_N':[2.,4.,3.],
        'Abaqus_dg_dq_N_per_q':[0.,0.,0.],
        'old_NO_dg_dq_N_per_q':[1.,-2.,1.],
        'trained_B5_Galerkin_dg_dq_N_per_q':[-1.,2.,-1.]})
    a=choose_alpha(d)
    assert 0<a['alpha']<1 and a['blend_C4_scaled_RMS']<a['old_C4_scaled_RMS']
    print('C5A SELFTEST PASS')

def write_plan(data_dir,outdir):
    c,faces,s,hashes=load_source(data_dir)
    out=Path(outdir)
    if out.exists() and any(out.iterdir()):raise RuntimeError('Refusing to overwrite plan: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    weights=[]
    for face,(qi,n) in EXPECTED.items():
        r=choose_alpha(c[c.face==face]);r.update(face=face,input_q_index_0based=qi,n_modes=n)
        weights.append(r)
    pd.DataFrame(weights).to_csv(out/'H5C5_frozen_C4_weights.csv',index=False,float_format='%.15g')
    cases=[]
    for reg,qi,letter in [('inner_left',6,'L'),('inner_right',15,'R')]:
        for center in CENTERS:
            for sign in (-1,1):
                offset=round(center+sign*H,10)
                code=('N04' if center<0 else 'P04')
                case={'job':'C5_'+letter+'_'+code+'_'+('M' if sign<0 else 'P'),
                      'region':reg,'input_q_index_0based':qi,
                      'center_normalized_q_shift':center,
                      'fd_sign':sign,'total_normalized_q_shift':offset}
                cases.append(case)
    manifest={'stage':'H5-C5-A','model_selection':'H5-C4 only; weights frozen before H5-C5 holdout',
       'source_sha256':hashes,'anchor_sha256':s['provenance']['anchor_sha256'],
       'q_columns':[6,15],'finite_difference_normalized_q':H,
       'center_offsets_normalized_q':list(CENTERS),'ridge_fraction':RIDGE,
       'jobs_expected':len(cases),'cases':cases,
       'weights_csv_sha256':digest(out/'H5C5_frozen_C4_weights.csv'),
       'scope':'Prescribed-q NO subdomains only. No 7-region solve; actual NO must be re-evaluated for nonlinear tangent validation.',
       'mac_project_root':str(MAC_ROOT),
       'mac_anchor_relative_path':'B9_coupled_anchor/B9_65V_anchor.npz',
       'windows_anchor_relative_path':'B9_anchor/B9_65V_anchor.npz'}
    path=out/'H5C5_plan.json'
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'H5C5_plan.sha256').write_text(digest(path)+'\n')
    print(pd.DataFrame(weights).to_string(index=False,float_format=lambda x:'%.7f'%x))
    print('\nWROTE:',out,'\nCopy H5C5_plan.json and H5C5_plan.sha256 to Windows ODBS\\H5C5_plan')
    return manifest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','check','plan'],required=True)
    p.add_argument('--project',default=str(MAC_ROOT),help='Mac DeepONet_Composite project root')
    p.add_argument('--data-dir',default=str(DEFAULT_C4_DIR),help='Relative to --project unless absolute')
    p.add_argument('--out',default=str(DEFAULT_PLAN_DIR),help='Relative to --project unless absolute')
    args=p.parse_args()
    if args.stage=='selftest':return selftest()
    root=Path(args.project).expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError('Mac DeepONet_Composite project root not found: '+str(root))
    data=project_path(root,args.data_dir)
    out=project_path(root,args.out)
    c,face,s,h=load_source(data)
    verify_mac_anchor(root,s['provenance']['anchor_sha256'])
    if args.stage=='check':
        print('C5A CHECK PASS | Mac root: '+str(root))
        print('C4 source: '+str(data))
        print('Mac anchor B9_coupled_anchor verified; %d derivative entries across four faces.'%len(c));return
    write_plan(data,out)
if __name__=='__main__':main()
