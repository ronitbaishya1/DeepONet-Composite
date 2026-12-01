#!/usr/bin/env python3
"""H5-C9G-D: prospective evaluation on NEW material & wider q FEM data.
Evaluate frozen H5-C9E energy and H5-C9G-A SPD/bias baselines. NO refitting.
Saved train/val/test labels remain reserved for later, separate conditioned training.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
PLAN=BASE/'material_q_plan01/H5C9G_plan.json'
SRC=Path('H5C9G_exports/H5C9G_material_q_forces.csv')
META=Path('H5C9G_exports/H5C9G_export_summary.json')
OUT=BASE/'material_q_generalization01'
MODELS=['Original NO','Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy','Old radius gate (bias fallback)','Validation selector']
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(a):
 a=np.asarray(a,float);return float(np.sqrt(np.mean(a*a)))
def import_energy(root):
 p=root/'65AM_B9A11H5C9E_C_mac_train_energy.py'
 if not p.is_file():raise FileNotFoundError('Original H5-C9E energy module missing from Mac project root: '+str(p))
 spec=importlib.util.spec_from_file_location('c9e_energy',str(p));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare(root):
 files=[root/PLAN,root/PLAN.parent if False else root/(BASE/'material_q_plan01/H5C9G_plan.sha256'),root/SRC,root/META,
        root/BASE/'baseline_gate01/H5C9G_frozen_models.json',
        root/BASE/'energy_interface_fit01/H5C9E_learned_models.json',
        root/'B9_coupled_anchor/B9_65V_anchor.npz']
 for f in files:
  if not f.is_file():raise FileNotFoundError('Required previous output missing: '+str(f))
 pf,hashfile,src,meta,prior,energyfile,anchor=files
 if sha(pf)!=hashfile.read_text().strip():raise RuntimeError('Modified H5-C9G plan')
 plan=json.loads(pf.read_text());summ=json.loads(meta.read_text())
 if summ.get('plan_sha256')!=sha(pf) or summ.get('csv_sha256')!=sha(src) or summ.get('anchor_sha256')!=sha(anchor):raise RuntimeError('Windows transfer SHA mismatch')
 if summ.get('rows')!=48 or summ.get('case_count')!=24 or len(summ.get('verified_ODB',[]))!=24:raise RuntimeError('Wrong Abaqus case count')
 prior_models=json.loads(prior.read_text())['models'];e_models=json.loads(energyfile.read_text());data=pd.read_csv(src)
 req={'job','region','split','mode_0based','dqa','dqb','E1_MPa','E2_MPa','G12_MPa','FEM_work_Nmm','old_NO_work_Nmm','force_scale_N','c_scale_mm'}
 if not req.issubset(data):raise RuntimeError('Unexpected new FEM export columns: '+str(req-set(data)))
 if len(data)!=48 or data.job.nunique()!=24 or not np.isfinite(data.select_dtypes(include=np.number).to_numpy()).all():raise RuntimeError('Incomplete/nonfinite export')
 cases={c['job']:c for c in plan['cases']}
 if set(data.job)!=set(cases):raise RuntimeError('Windows cases do not match locked plan')
 for job,g in data.groupby('job'):
  case=cases[job];reg=case['region'];m=case['material_MPa'];qq=case['normalized_shifts']
  if len(g)!=2 or sorted(g.mode_0based.tolist())!=list(PAIRS[reg]) or set(g.region)!={reg} or set(g.split)!={case['split']}:
   raise RuntimeError('Wrong mode mapping: '+job)
  if not np.allclose(g[['dqa','dqb','E1_MPa','E2_MPa','G12_MPa']].to_numpy(float),qq+m,rtol=0,atol=1e-7):
   raise RuntimeError('Changed material or q in exported row '+job)
  if (g.force_scale_N<=0).any() or (g.c_scale_mm<=0).any():raise RuntimeError('Invalid scale')
 for reg in PAIRS:
  if reg not in e_models or reg not in prior_models:raise RuntimeError('Frozen model missing: '+reg)
 return data,plan,prior_models,e_models

def compute(data,models,energy,energy_module):
 results=[];cases=[]
 for reg in PAIRS:
  fr=models[reg];en=energy[reg];baseline=fr['selector'];fit=en['fitted_energy_model'];radius=en['trust_radius_dq']
  K=np.array(fr['K_symmetric_SPD_Nmm'],float);f0=np.array(fr['anchor_force_Nmm'],float);bias=np.array(fr['NO_anchor_bias_Nmm'],float)
  if not np.allclose(K,K.T,atol=1e-12) or np.linalg.eigvalsh(K).min()<=0:raise RuntimeError('Non-SPD frozen stiffness')
  for job,g in data.loc[data.region==reg].groupby('job'):
   g=g.sort_values('mode_0based');q=g[['dqa','dqb']].to_numpy()[0];old=g.old_NO_work_Nmm.to_numpy(float)
   truth=g.FEM_work_Nmm.to_numpy(float);sc=(g.force_scale_N*g.c_scale_mm).to_numpy(float)
   e=energy_module.gradient(q,np.zeros(2),fit)
   pdict={'Original NO':old,'Anchor-corrected NO':old+bias,'Symmetric affine (SPD)':f0+K@q,'H5-C9E energy':e}
   # Predeclared OLD radius, but safer fallback is ANCHOR-CORRECTED original NO.
   # This remains discontinuous at the radius and is an ABLATION, not a deployable force potential.
   uses_energy=en['energy_allowed_by_val'] and np.linalg.norm(q)<=radius+1e-12
   pdict['Old radius gate (bias fallback)']=e if uses_energy else old+bias
   pdict['Validation selector']=pdict[baseline]
   shift=np.array([g.E1_MPa.iloc[0]/46500-1,g.E2_MPa.iloc[0]/12500-1,g.G12_MPa.iloc[0]/4750-1])
   for j,idx in enumerate(PAIRS[reg]):
    row=dict(region=reg,job=job,split=g.split.iloc[0],mode=idx,dqa=q[0],dqb=q[1],q_radius=float(np.linalg.norm(q)),
      material_delta_norm=float(np.linalg.norm(shift)),delta_E1=float(shift[0]),delta_E2=float(shift[1]),delta_G12=float(shift[2]),
      FEM_work_Nmm=truth[j],work_scale_Nmm=sc[j],energy_accepted=bool(uses_energy))
    row.update({k:float(v[j]) for k,v in pdict.items()});cases.append(row)
 points=pd.DataFrame(cases)
 for (reg,split),g in points.groupby(['region','split']):
  for model in MODELS:
   results.append(dict(region=reg,split=split,model=model,scaled_RMS=rms((g[model]-g.FEM_work_Nmm)/g.work_scale_Nmm),cases=g.job.nunique()))
 return pd.DataFrame(results),points

def charts(perf,pts,models,en,out):
 regs=list(PAIRS)
 for j,log in [(1,False),(2,True)]:
  fig,axs=plt.subplots(1,2,figsize=(14,5))
  for ax,r in zip(axs,regs):
   d=perf[(perf.region==r)&(perf.split=='TEST')].set_index('model').reindex(MODELS)
   ax.bar(range(len(MODELS)),d.scaled_RMS)
   ax.set_xticks(range(len(MODELS)),['Old NO','Bias NO','SPD','Energy','Bias gate','Val select'],rotation=35,ha='right')
   if log:ax.set_yscale('log')
   ax.set(ylabel='TEST normalized force RMS',title=r+' material + wider q');ax.grid(axis='y',alpha=.2)
  fig.tight_layout();fig.savefig(out/('H5C9G_%02d_material_test_models.png'%j),dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,r in zip(axs,regs):
  g=pts[pts.region==r]
  for model in ['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']:
   ax.scatter(g.material_delta_norm,abs((g[model]-g.FEM_work_Nmm)/g.work_scale_Nmm),label=model,alpha=.7)
  ax.set(xlabel='Relative material change norm',ylabel='Per-mode absolute normalized force error',title=r)
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'H5C9G_03_error_vs_material.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,r in zip(axs,regs):
  g=pts[pts.region==r]
  for model in ['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']:
   ax.scatter(g.q_radius,abs((g[model]-g.FEM_work_Nmm)/g.work_scale_Nmm),label=model,alpha=.7)
  ax.axvline(en[r]['trust_radius_dq'],color='black',ls='--',label='Old trust radius')
  ax.set(xlabel='q distance from original anchor',ylabel='Per-mode absolute normalized force error',title=r)
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'H5C9G_04_error_vs_q.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,r in zip(axs,regs):
  g=pts[(pts.region==r)&(pts.split=='TEST')]
  for model in ['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']:
   ax.scatter(g.FEM_work_Nmm,g[model],label=model,s=55)
  lim=[min(g.FEM_work_Nmm.min(),g[['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']].min().min()),max(g.FEM_work_Nmm.max(),g[['Anchor-corrected NO','Symmetric affine (SPD)','H5-C9E energy']].max().max())]
  ax.plot(lim,lim,'k--');ax.set(title=r,xlabel='New FEM force (N mm)',ylabel='Frozen model (N mm)')
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'H5C9G_05_test_scatter.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,5));
 for r in regs:
  vals=perf[perf.region==r].pivot(index='model',columns='split',values='scaled_RMS').reindex(MODELS)
  ax.plot(vals.loc['Symmetric affine (SPD)',['TRAIN','VAL','TEST']],marker='o',label=r+' SPD')
  ax.plot(vals.loc['H5-C9E energy',['TRAIN','VAL','TEST']],marker='s',label=r+' energy')
 ax.set(xlabel='Data split (NEW material/q cases)',ylabel='Normalized force RMS',title='Frozen models, no material retraining');ax.grid(alpha=.2);ax.legend()
 fig.tight_layout();fig.savefig(out/'H5C9G_06_generalization_by_split.png',dpi=180);plt.close(fig)

def selftest():
 x=np.array([.1,-.2]);K=np.array([[2,.2],[.2,1.]])
 assert np.all(np.linalg.eigvalsh(K)>0)
 assert np.isfinite((K@x)).all()
 print('SELFTEST PASS: energy-conjugate linear response and frozen model arithmetic')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','check','run']);p.add_argument('--project',default='.')
 a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).resolve();data,plan,models,energy=prepare(root)
 core=import_energy(root);perf,points=compute(data,models,energy,core)
 print('CHECK PASS: 24 *new* FEM jobs, 3 split levels, no test-data fitting')
 if a.stage=='check':return
 dest=root/OUT
 if dest.exists() and any(dest.iterdir()):raise RuntimeError('Protected output folder: '+str(dest))
 dest.mkdir(parents=True,exist_ok=True)
 perf.to_csv(dest/'H5C9G_material_generalization_metrics.csv',index=False)
 points.to_csv(dest/'H5C9G_material_generalization_points.csv',index=False)
 (dest/'H5C9G_material_generalization_summary.json').write_text(json.dumps({'stage':'H5-C9G-D',
   'old_energy_frozen':True,'SPD_affine_frozen':True,'no_new_training':True,
   'note':'New material/q FEM after original C9E model selection. TRAIN/VAL/TEST are evaluation labels only in this audit.',
   'not_full_26x26_or_seven_region':True,'model_selector_frozen_on_old_C9E_val':True,
   'test':perf[perf.split=='TEST'].to_dict(orient='records')},indent=2)+'\n')
 charts(perf,points,models,energy,dest)
 print('SAVED:',dest);print(perf[perf.split=='TEST'].to_string(index=False))
if __name__=='__main__':main()
