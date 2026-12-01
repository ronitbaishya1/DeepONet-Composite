#!/usr/bin/env python3
"""H5-C9I-A: retrospective local interface gate audit (NOT seven-region coupling).

Only H_VAL calibrates the gate; H_TEST is read after policy is frozen. These
H_TEST cases have been reported previously and are not new independent evidence.
No existing data or solver is overwritten.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REL=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
INFILE='H5C9H_predictions.csv'
OUTDIR=REL/'i_adaptive_gate_audit01'
REGIONS=('inner_left','inner_right')
BASE='Frozen anchor-bias NO'
PHYS='Material-offset SPD'

def load(path):
    df=pd.read_csv(path)
    required={'region','job','phase','mode','FEM_work_Nmm','work_scale_Nmm',
              BASE,PHYS,'dm_E1','dm_E2','dm_G12','dq_a','dq_b'}
    missing=required-set(df.columns)
    if missing: raise ValueError('Missing columns: '+str(sorted(missing)))
    if df[list(required.intersection(df.columns))].isna().any().any():
        raise ValueError('Null values in source')
    if (df.work_scale_Nmm<=0).any():raise ValueError('Nonpositive force scale')
    for job,g in df.groupby('job'):
        if len(g)!=2 or g.region.nunique()!=1 or g.phase.nunique()!=1:raise ValueError('Bad two-mode job '+job)
    return df

def as_cases(df):
    out=[]
    for (region,phase,job),g in df.groupby(['region','phase','job']):
        g=g.sort_values('mode')
        feat=g[['dm_E1','dm_E2','dm_G12','dq_a','dq_b']].iloc[0].to_numpy(float)
        y=g.FEM_work_Nmm.to_numpy(float)
        scale=g.work_scale_Nmm.to_numpy(float)
        a=g[PHYS].to_numpy(float)
        b=g[BASE].to_numpy(float)
        out.append(dict(region=region,phase=phase,job=job,feat=feat,
             phys=a,base=b,y=y,scale=scale,
             diff=float(np.sqrt(np.mean(((a-b)/scale)**2))),
             ephys=float(np.sqrt(np.mean(((a-y)/scale)**2))),
             ebase=float(np.sqrt(np.mean(((b-y)/scale)**2)))))
    return out

def fit_rule(v):
    # Auditable validation-only policy: threshold on disagreement, not FEM label at test.
    # Infinity is a legitimate candidate; it corresponds to always using the SPD law.
    z=sorted(set(x['diff'] for x in v))
    thresholds=[-1.]+z+[float('inf')]
    best=None
    for t in thresholds:
        errors=[x['ephys'] if x['diff']<=t else x['ebase'] for x in v]
        val=float(np.sqrt(np.mean(np.square(errors))))
        # deterministic preference: fewer switches if validation difference is negligible
        key=(round(val,12),sum(x['diff']>t for x in v))
        if best is None or key<best[0]:best=(key,t)
    return best[1]

def evaluate(cases,t):
    rows=[]
    for x in cases:
        select_phys=x['diff']<=t
        pred=x['phys'] if select_phys else x['base']
        err=float(np.sqrt(np.mean(((pred-x['y'])/x['scale'])**2)))
        rows.append(dict(region=x['region'],phase=x['phase'],job=x['job'],
            selected=PHYS if select_phys else BASE,disagreement=x['diff'],
            baseline_error=x['ebase'],physics_error=x['ephys'],gated_error=err,
            accepted=int(select_phys)))
    return rows

def write_plots(df,out):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,reg in zip(axes,REGIONS):
        sub=df[df.region==reg]
        for ph,marker in [('H_VAL','o'),('H_TEST','s')]:
            g=sub[sub.phase==ph]
            ax.scatter(g.disagreement,g.physics_error,marker=marker,label=f'{ph} physics')
            ax.scatter(g.disagreement,g.baseline_error,marker=marker,facecolors='none',edgecolors='black',label=f'{ph} baseline')
        ax.set(xlabel='SPD vs bias-NO disagreement (scaled)',ylabel='Observed per-job force error (scaled)',title=reg)
        ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Diagnostic only: disagreement is NOT a certified error bound')
    fig.tight_layout();fig.savefig(out/'H5C9I_A_01_disagreement_vs_error.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,reg in zip(axes,REGIONS):
        g=df[(df.region==reg)&(df.phase=='H_TEST')]
        xx=np.arange(len(g))
        for j,k in enumerate(['baseline_error','physics_error','gated_error']):
            ax.bar(xx+(j-1)*.25,g[k],.25,label=k.replace('_error',''))
        ax.set_xticks(xx,g.job,rotation=45,ha='right');ax.set(ylabel='Scaled per-case RMS',title=reg)
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'H5C9I_A_02_retro_test_errors.png',dpi=170);plt.close(fig)

def selftest():
    v=[{'diff':.1,'ephys':.01,'ebase':.1}, {'diff':.5,'ephys':.3,'ebase':.1}]
    assert .1 <= fit_rule(v) < .5
    print('SELFTEST PASS: validation-only gate and deterministic tie handling')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=('selftest','check','run'));ap.add_argument('--project',default='.')
    a=ap.parse_args()
    if a.stage=='selftest':return selftest()
    root=Path(a.project).resolve();p=root/REL/'h_conditioned_interface01'/INFILE
    if not p.is_file():raise FileNotFoundError('Copy the existing H5C9H prediction file into '+str(p))
    df=load(p); cases=as_cases(df)
    rules={};rows=[]
    for reg in REGIONS:
        va=[x for x in cases if x['region']==reg and x['phase']=='H_VAL']
        te=[x for x in cases if x['region']==reg and x['phase']=='H_TEST']
        if len(va)!=3 or len(te)!=3:raise RuntimeError('Expected exactly 3 H_VAL and H_TEST jobs per region')
        rules[reg]=fit_rule(va)
        rows+=evaluate(va,rules[reg])+evaluate(te,rules[reg])
    print('CHECK PASS: H5C9H 2-mode data, 6 validation and 6 previously viewed test cases. Not full coupling.')
    if a.stage=='check':return
    out=root/OUTDIR
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected output exists: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    tab=pd.DataFrame(rows);tab.to_csv(out/'H5C9I_A_gate_predictions.csv',index=False)
    write_plots(tab,out)
    info={'stage':'H5-C9I-A','physics_model':PHYS,'fallback':BASE,
          'frozen_validation_only_gate_thresholds':{r:('Infinity' if np.isinf(t) else float(t)) for r,t in rules.items()},
          'test_exposure':'Previously examined H5C9H test; RETROSPECTIVE diagnostic only',
          'scope':'Two interface modes per region. No true seven-region residual solver.',
          'warnings':['Model disagreement is not a certified error estimate','Do not claim coupling convergence or physical failure predictions']}
    (out/'H5C9I_A_summary.json').write_text(json.dumps(info,indent=2)+'\n')
    print(tab.groupby(['region','phase'])[['baseline_error','physics_error','gated_error']].apply(lambda g:np.sqrt((g**2).mean())).round(6).to_string())
    print('Saved '+str(out))
if __name__=='__main__':main()
