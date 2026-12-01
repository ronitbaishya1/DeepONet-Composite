#!/usr/bin/env python3
"""H5-C9F: read-only baseline audit of H5-C9E using TRAIN anchor offsets only.

No FEM solves, fitting, threshold tuning, checkpoint writes or test-set selection.
Plots force errors on untouched H5-C9E test states for original NO,
anchor-offset-corrected NO, energy model, and preselected gate.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT='results/65AM_B9_coupled_feasibility/B9A11H5C9/energy_interface_fit01/H5C9E_force_predictions.csv'
REQUIRED={'region','job','split','input_dqa','input_dqb','output_q_index_0based','FEM_work_Nmm','old_work_Nmm','energy_work_Nmm','guarded_work_Nmm','work_scale_Nmm','selected_energy'}
MODELS={'Original NO':'old_work_Nmm','Anchor-bias corrected NO':'bias_corrected_old','Conservative energy':'energy_work_Nmm','Validation gate':'guarded_work_Nmm'}

def audit(data):
    missing=REQUIRED-set(data.columns)
    if missing: raise ValueError('Missing required columns: '+str(sorted(missing)))
    if data[list(REQUIRED & set(data.columns))].isna().any().any(): raise ValueError('Missing data')
    if (data.work_scale_Nmm<=0).any():raise ValueError('Invalid work scale')
    if set(data.split)!= {'TRAIN','VAL','TEST'}:raise ValueError('Invalid split coverage')
    d=data.copy()
    bias={}
    for region,r in d.groupby('region'):
        train=r[(r.split=='TRAIN') & (r.input_dqa.abs()<1e-12)& (r.input_dqb.abs()<1e-12)]
        if train.empty:raise ValueError('Missing TRAIN anchor for '+region)
        if train.output_q_index_0based.duplicated().any():raise ValueError('Duplicate TRAIN anchor output')
        for _,t in train.iterrows():bias[(region,int(t.output_q_index_0based))]=float(t.FEM_work_Nmm-t.old_work_Nmm)
    d['anchor_bias_Nmm']=[bias[(r.region,int(r.output_q_index_0based))] for r in d.itertuples()]
    d['bias_corrected_old']=d.old_work_Nmm+d.anchor_bias_Nmm
    vals=[]
    for (region,split),frame in d.groupby(['region','split']):
        for model,column in MODELS.items():
            vals.append(dict(region=region,split=split,model=model,
                scaled_RMS=float(np.sqrt(np.mean(((frame[column]-frame.FEM_work_Nmm)/frame.work_scale_Nmm)**2))),
                observations=len(frame),cases=frame.job.nunique()))
    return d,pd.DataFrame(vals)

def plot_results(metrics,d,out):
    tests=metrics[metrics.split=='TEST']
    regions=sorted(tests.region.unique()); names=list(MODELS);x=np.arange(len(regions));w=.19
    fig,ax=plt.subplots(figsize=(10,5.7))
    for i,name in enumerate(names):
        ss=tests[tests.model==name].set_index('region').loc[regions]
        ax.bar(x+(i-1.5)*w,ss.scaled_RMS,width=w,label=name)
    ax.set_xticks(x,regions);ax.set_ylabel('Normalized TEST force RMS (lower is better)')
    ax.set_title('H5-C9F | Baseline ablation on locked H5-C9E test');ax.legend(loc='upper left',fontsize=9)
    ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(out/'H5C9F_01_test_baseline_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.7))
    for i,name in enumerate(names):
        ss=tests[tests.model==name].set_index('region').loc[regions]
        ax.bar(x+(i-1.5)*w,np.maximum(ss.scaled_RMS.to_numpy(),1e-14),width=w,label=name)
    ax.set_yscale('log');ax.set_xticks(x,regions);ax.set_ylabel('Normalized TEST force RMS (log scale)')
    ax.set_title('H5-C9F | Log scale reveals affine fit vs offset correction');ax.legend(loc='upper left',fontsize=9)
    ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(out/'H5C9F_02_test_baseline_logscale.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,len(regions),figsize=(12,4.5),squeeze=False)
    for ax,region in zip(axs.ravel(),regions):
        r=d[(d.region==region)&(d.split=='TEST')]
        for job,g in r.groupby('job'):
            delta=float(np.hypot(g.input_dqa.iloc[0],g.input_dqb.iloc[0]));
            old=np.sqrt(np.mean(((g.old_work_Nmm-g.FEM_work_Nmm)/g.work_scale_Nmm)**2))
            bias=np.sqrt(np.mean(((g.bias_corrected_old-g.FEM_work_Nmm)/g.work_scale_Nmm)**2))
            guard=np.sqrt(np.mean(((g.guarded_work_Nmm-g.FEM_work_Nmm)/g.work_scale_Nmm)**2))
            ax.scatter([delta], [old],marker='o',c='tab:gray')
            ax.scatter([delta],[bias],marker='s',c='tab:blue')
            ax.scatter([delta],[guard],marker='x',c='tab:orange')
            ax.annotate('energy' if bool(g.selected_energy.iloc[0]) else 'fallback', (delta,guard), xytext=(2,5), textcoords='offset points',fontsize=7)
        ax.set_title(region);ax.set_xlabel('Distance from q anchor');ax.set_ylabel('Per-case scaled force RMS')
        ax.grid(alpha=.2)
    fig.suptitle('H5-C9F | Trust gate vs anchor-offset baseline at test points')
    fig.tight_layout();fig.savefig(out/'H5C9F_03_test_gating_and_distance.png',dpi=180);plt.close(fig)

def selftest():
    rows=[]
    for region in ['L','R']:
        for job,split,a,b in [('01','TRAIN',0,0),('02','TRAIN',.03,0),('03','VAL',0,.03),('04','TEST',.03,.03)]:
            for idx in [1,2]:
                fem=3+idx+.5*a+.1*b
                rows.append(dict(region=region,job=job+region,split=split,input_dqa=a,input_dqb=b,output_q_index_0based=idx,FEM_work_Nmm=fem,old_work_Nmm=fem+.2,energy_work_Nmm=fem+.001,guarded_work_Nmm=fem+.01,work_scale_Nmm=1.,selected_energy=True))
    d,m=audit(pd.DataFrame(rows));q=m[(m.split=='TEST')&(m.model=='Anchor-bias corrected NO')]
    assert len(q)==2 and max(q.scaled_RMS)<1e-12
    print('SELFTEST PASS: anchor-only calibration, split preservation, error computation')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['selftest','check','run'],required=True)
    ap.add_argument('--project',default='.')
    ap.add_argument('--source',default=DEFAULT)
    ap.add_argument('--out',default='results/65AM_B9_coupled_feasibility/B9A11H5C9/offset_baseline_audit01')
    a=ap.parse_args();root=Path(a.project).expanduser().resolve()
    if a.stage=='selftest':return selftest()
    source=Path(a.source);source=source if source.is_absolute() else root/source
    if not source.is_file():raise FileNotFoundError('Transfer required H5C9E predictions CSV: '+str(source))
    d,metrics=audit(pd.read_csv(source));print(metrics[metrics.split=='TEST'].to_string(index=False))
    if a.stage=='check':print('CHECK PASS, read-only audit');return
    out=Path(a.out);out=out if out.is_absolute() else root/out
    if out.exists():raise RuntimeError('Refusing to overwrite: '+str(out))
    out.mkdir(parents=True)
    metrics.to_csv(out/'H5C9F_baseline_performance.csv',index=False)
    d.to_csv(out/'H5C9F_force_points_with_anchor_bias.csv',index=False)
    summary={'stage':'H5C9F_bias_only_ablation','source':str(source),'anchor_bias_uses_train_only':True,'no_test_based_retraining':True,'test':metrics[metrics.split=='TEST'].to_dict(orient='records'),'note':'Ablation on SAME H5C9E test, not new independent validation. Does not assess full coupling or unseen materials.'}
    (out/'H5C9F_summary.json').write_text(json.dumps(summary,indent=2))
    plot_results(metrics,d,out);print('Plots and tables saved:',out)
if __name__=='__main__':main()
