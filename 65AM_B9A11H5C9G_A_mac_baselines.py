#!/usr/bin/env python3
"""H5-C9G-A: conservative vs offset & symmetric affine baseline; validation-locked gate.
READ ONLY sources. Existing H5-C9E TEST already inspected: retrospective analysis only.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
SOURCE=BASE/'energy_interface_fit01/H5C9E_force_predictions.csv'
DEST=BASE/'baseline_gate01'
PAIRS={'inner_left':[5,6], 'inner_right':[14,15]}
MODELS=['Original NO','Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy','Old radius gate','Validation selector']

def rms(a):
 a=np.asarray(a,float)
 return float(np.sqrt(np.mean(a*a)))

def anchored_rows(df,region):
 sub=df.loc[df.region==region].copy()
 if len(sub)!=24 or sub.job.nunique()!=12:raise RuntimeError('Expected 12 states, 2 modes in '+region)
 out=[]
 for job,grp in sub.groupby('job',sort=True):
  g=grp.sort_values('output_q_index_0based')
  if len(g)!=2 or g.output_q_index_0based.tolist()!=PAIRS[region] or len(set(g.split))!=1:raise RuntimeError('Mismatched mode/job '+job)
  if not np.allclose(g[['input_dqa','input_dqb']].to_numpy(),g[['input_dqa','input_dqb']].to_numpy()[0]):raise RuntimeError('Inconsistent q '+job)
  out.append(dict(job=job,region=region,split=g.split.iloc[0],dqa=float(g.input_dqa.iloc[0]),dqb=float(g.input_dqb.iloc[0]),
    fem=g.FEM_work_Nmm.to_numpy(float),old=g.old_work_Nmm.to_numpy(float), energy=g.energy_work_Nmm.to_numpy(float),
    gate=g.guarded_work_Nmm.to_numpy(float), scale=g.work_scale_Nmm.to_numpy(float)))
 x=pd.DataFrame(out)
 if set(x.split)!={'TRAIN','VAL','TEST'} or [int((x.split==p).sum()) for p in ('TRAIN','VAL','TEST')]!=[6,3,3]:raise RuntimeError('Invalid H5-C9E split')
 # Work scales must be fixed within a region to compare per-mode errors.
 if not np.allclose(np.stack(x.scale),x.scale.iloc[0][None,:],atol=0,rtol=1e-10):raise RuntimeError('Work scale changed')
 return x

def fit_symmetric_affine(states):
 tr=states[states.split=='TRAIN'].copy()
 anchor=tr[(tr.dqa.abs()<1e-12)&(tr.dqb.abs()<1e-12)]
 if len(anchor)!=1:raise RuntimeError('Exactly one training anchor required')
 f0=anchor.iloc[0].fem.copy();old0=anchor.iloc[0].old.copy();scale=anchor.iloc[0].scale.copy()
 xy=tr[['dqa','dqb']].to_numpy(float)
 Y=np.stack(tr.fem.to_numpy())-f0
 # K=[[a,b],[b,c]], energy gradient f(q)=f0+K dq. Fit in noise/force normalized units.
 A=[];b=[]
 for (x,y),dy in zip(xy,Y):
  A.extend([[x,y,0],[0,x,y]]);b.extend([dy[0]/scale[0],dy[1]/scale[1]])
  A[-2]=[v/scale[0] for v in A[-2]];A[-1]=[v/scale[1] for v in A[-1]]
 params=np.linalg.lstsq(np.asarray(A),np.asarray(b),rcond=None)[0]
 K=np.array([[params[0],params[1]],[params[1],params[2]]])
 ev,U=np.linalg.eigh(K)
 floor=max(float(np.max(abs(ev))),1e-9)*1e-8
 Kspd=U@np.diag(np.maximum(ev,floor))@U.T
 return dict(f0=f0,old0=old0,K=Kspd,K_pre_projection=K,lambda_before=ev,
    delta_anchor=f0-old0,scale=scale)

def evaluate(states,fit,selector=None):
 out=[]
 for r in states.itertuples():
  q=np.array([r.dqa,r.dqb]);linear=fit['f0']+fit['K']@q
  bias=r.old+fit['delta_anchor']
  pred={'Original NO':r.old,'Anchor-corrected NO':bias,'Symmetric affine (SPD)':linear,'H5-C9E energy':r.energy,
        'Old radius gate':r.gate}
  if selector is not None:pred['Validation selector']=pred[selector]
  out.append((r,pred))
 return out

def metric(rows,model):
 return rms(np.concatenate([(p[model]-r.fem)/r.scale for r,p in rows]))

def load(root):
 src=root/SOURCE
 if not src.is_file():raise FileNotFoundError('Missing H5-C9E predictions: '+str(src))
 df=pd.read_csv(src)
 need={'region','job','split','input_dqa','input_dqb','output_q_index_0based','FEM_work_Nmm','old_work_Nmm','energy_work_Nmm','guarded_work_Nmm','work_scale_Nmm'}
 if not need.issubset(df):raise RuntimeError('Unexpected source columns: '+str(need-set(df)))
 if not np.isfinite(df[['FEM_work_Nmm','old_work_Nmm','energy_work_Nmm','guarded_work_Nmm','work_scale_Nmm']].to_numpy()).all():raise RuntimeError('Nonfinite source')
 if (df.work_scale_Nmm<=0).any() or set(df.region)!=set(PAIRS):raise RuntimeError('Invalid scales/regions')
 return df

def compute(df):
 tab=[];detail=[];save={}
 for region in PAIRS:
  states=anchored_rows(df,region);fit=fit_symmetric_affine(states)
  valrows=evaluate(states[states.split=='VAL'],fit)
  val={m:metric(valrows,m) for m in MODELS[:5]}
  # Fully specified, frozen validation-only selection. No use of TEST labels.
  selected=min(['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy'],key=lambda k:val[k])
  allrows=evaluate(states,fit,selected)
  for part in ('TRAIN','VAL','TEST'):
   rows=[(r,p) for r,p in allrows if r.split==part]
   for model in MODELS:
    tab.append(dict(region=region,split=part,model=model,scaled_RMS=metric(rows,model),
                    states=len(rows),chosen_by_val=selected))
   for r,p in rows:
    for i,idx in enumerate(PAIRS[region]):
     rec=dict(region=region,job=r.job,split=part,dqa=r.dqa,dqb=r.dqb,mode=idx,scale_Nmm=r.scale[i],FEM_work_Nmm=r.fem[i])
     rec.update({model:p[model][i] for model in MODELS})
     detail.append(rec)
  save[region]={'selector':selected,'val_errors':val,'K_symmetric_SPD_Nmm':fit['K'].tolist(),
       'K_before_projection_Nmm':fit['K_pre_projection'].tolist(),'lambda_min_SPD_Nmm':float(np.linalg.eigvalsh(fit['K']).min()),
       'anchor_force_Nmm':fit['f0'].tolist(),'NO_anchor_bias_Nmm':fit['delta_anchor'].tolist()}
 return pd.DataFrame(tab),pd.DataFrame(detail),save

def plot(tables,points,fit,dest):
 colors=plt.rcParams['axes.prop_cycle'].by_key()['color'];regs=list(PAIRS)
 for log in (False,True):
  fig,axs=plt.subplots(1,2,figsize=(14,5),sharey=not log)
  for ax,reg in zip(axs,regs):
   a=tables[(tables.region==reg)&(tables.split=='TEST')].set_index('model').reindex(MODELS)
   vals=a.scaled_RMS.to_numpy(float)
   ax.bar(range(len(MODELS)),vals,color=colors[:len(MODELS)])
   ax.set_xticks(range(len(MODELS)),['Old NO','Bias NO','Symm SPD','Energy','Old gate','VAL select'],rotation=35,ha='right')
   if log:ax.set_yscale('log')
   ax.set_title(reg);ax.set_ylabel('TEST normalized force RMS (lower better)');ax.grid(axis='y',alpha=.18)
  fig.suptitle('H5-C9G retrospective ablation: '+('logarithmic' if log else 'linear')+' scale')
  fig.tight_layout();fig.savefig(dest/('H5C9G_0'+('2' if log else '1')+'_test_baselines.png'),dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(14,5))
 for ax,reg in zip(axs,regs):
  s=tables[(tables.region==reg)&tables.model.isin(['Original NO','Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy','Validation selector'])]
  for model in ['Original NO','Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy','Validation selector']:
   a=s[s.model==model].set_index('split');ax.plot(['TRAIN','VAL','TEST'],a.loc[['TRAIN','VAL','TEST'],'scaled_RMS'],marker='o',label=model)
  ax.set_yscale('symlog',linthresh=1e-6);ax.set_title(reg);ax.grid(alpha=.2);ax.set_ylabel('Normalized force RMS')
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(dest/'H5C9G_03_splits.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,5))
 for ax,reg in zip(axs,regs):
  K=np.array(fit[reg]['K_symmetric_SPD_Nmm']);im=ax.imshow(K,cmap='coolwarm');ax.set_title(reg+' | fitted symmetric stiffness')
  ax.set_xticks([0,1],PAIRS[reg]);ax.set_yticks([0,1],PAIRS[reg]);
  for i in range(2):
   for j in range(2):ax.text(j,i,'%0.3g'%K[i,j],ha='center',va='center',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
  fig.colorbar(im,ax=ax)
 fig.tight_layout();fig.savefig(dest/'H5C9G_04_conventional_SPD_tangents.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,reg in zip(axs,regs):
  a=points[(points.region==reg)&(points.split=='TEST')]
  for model in ['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']:
   ax.scatter(a.FEM_work_Nmm,a[model],label=model,alpha=.8)
  lim=[min(a.FEM_work_Nmm.min(),a[['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']].min().min()),max(a.FEM_work_Nmm.max(),a[['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']].max().max())]
  ax.plot(lim,lim,'--',color='black');ax.set(xlabel='FEM work force (N mm)',ylabel='Predicted work force (N mm)',title=reg)
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(dest/'H5C9G_05_test_force_scatter.png',dpi=180);plt.close(fig)

def selftest():
 x=pd.DataFrame([dict(split='TRAIN',dqa=a,dqb=b,fem=np.array([1+2*a+b,3+a+4*b]),old=np.array([1+2*a+b,3+a+4*b]),scale=np.ones(2)) for a,b in [(0,0),(.04,0),(-.04,0),(0,.04),(0,-.04),(.03,.03)]])
 fit=fit_symmetric_affine(x);assert np.allclose(fit['K'],[[2,1],[1,4]],rtol=1e-6,atol=1e-9)
 assert np.linalg.eigvalsh(fit['K']).min()>0
 print('SELFTEST PASS: work-conjugate SPD fit and anchor correction')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','run']);ap.add_argument('--project',default='.')
 a=ap.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).resolve();data=load(root);perf,pred,models=compute(data)
 print('CHECK PASS: 2 regions, 24 original FEM states, validation-selected gate')
 if a.stage=='check':return
 dest=root/DEST
 if dest.exists() and any(dest.iterdir()):raise RuntimeError('Protected output already exists: '+str(dest))
 dest.mkdir(parents=True,exist_ok=True)
 perf.to_csv(dest/'H5C9G_baseline_performance.csv',index=False)
 pred.to_csv(dest/'H5C9G_comparison_points.csv',index=False)
 (dest/'H5C9G_frozen_models.json').write_text(json.dumps({'stage':'H5C9G-A','retrospective_not_new_test':True,'models':models,'only_2_modes':True},indent=2))
 plot(perf,pred,models,dest)
 print('SAVED:',dest);print(perf[(perf.split=='TEST')].to_string(index=False))
if __name__=='__main__':main()
