#!/usr/bin/env python3
"""H5-C7E: nine-property nuisance + damage location/severity JOINT INVERSE PILOT.

Forward response = full-beam Abaqus HEALTHY first-order 9-property tangent
                 + pre-existing B9A11M-A damage response interpolation.
This *assumes additivity* (ignores material-by-damage interactions).
Locked virtual sensors. Healthy threshold calibrated using SIMULATED HEALTHY
noise only. Four reserved full-FEM damage cases are NEVER used to fit or tune.
This is not a full seven-region equilibrated hybrid, nor calibrated Bayesian UQ.
"""
from __future__ import annotations
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C7/fullbeam_inverse01')
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C7/joint_damage01')
HEALTHY='healthy'
HOLD=('I_DMG_X05_D03','I_DMG_X05_D04','I_DMG_X06_D03','I_DMG_X06_D04')
TRUTH={'I_DMG_X05_D03':(-6.,.20),'I_DMG_X05_D04':(-6.,.30),
       'I_DMG_X06_D03':(6.,.20),'I_DMG_X06_D04':(6.,.30)}
COMP=('LE22','LE12','U1','U2','U3')

def rms(v):return float(np.sqrt(np.mean(np.asarray(v,float)**2)))
def loadpy(path,name):
 if not path.is_file():raise FileNotFoundError('Missing original script '+str(path))
 s=importlib.util.spec_from_file_location(name,str(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def load(root,damage_tag,holdout):
 mat_path=root/BASE/'H5C7_fullbeam_linear_model.npz'
 damage_path=root/'results/65AM_B9A11M_continuous'/damage_tag/'B9A11M_training_model.npz'
 for p in (mat_path,damage_path):
  if not p.is_file():raise FileNotFoundError('Missing prerequisite model: '+str(p))
 with np.load(mat_path,allow_pickle=False) as z:a={k:np.asarray(z[k]).copy() for k in z.files}
 with np.load(damage_path,allow_pickle=False) as z:d={k:np.asarray(z[k]).copy() for k in z.files}
 if int(a['n_sensors'])!=20 or 'delta_20' not in d or d['delta_20'].shape!=(4,2,20,5):
  raise RuntimeError('Expected full beam 9-property model and 20 virtual-sensor damage model')
 if str(a['locked_sha256'])!=str(d['locked_sha256']):raise RuntimeError('Healthy and damage models use DIFFERENT sensors')
 M=loadpy(root/'65AM_B9A11M_A_continuous_forward.py','h5c7e_M')
 K=loadpy(root/'65AM_B9A11K_surface_damage_design.py','h5c7e_K')
 names=('healthy',)+HOLD if holdout else ('healthy',)
 cases=K.load_cases(root,root/'B9A11J_exports',names)
 _,groups,nodes=K.design_sites(cases['healthy'])
 ob=K.read_virtual_observables(cases,groups,nodes);ids=a['selected_site_ids'].astype(int)
 def feature(t):
  b=ob[t]
  return np.column_stack((b['strain'][ids,0],b['strain'][ids,1],b['u'][ids,0],b['u'][ids,1],b['u'][ids,2])).ravel()
 gap=rms((feature(HEALTHY)-a['base'])/a['sigma'])
 if gap>.01:raise RuntimeError('Same material healthy reference mismatch; sigma RMS %.5g'%gap)
 return a,d,M,feature,gap

def nuisance_cost(b,grid,A,prior_sd=.10,cap=.15):
 """Return cost and nuisance parameter MAP for every damage template.
 b [100], grid [n,100], A [100,9] all whitened by assumed noise.
 """
 residual=b[None,:]-grid
 inv=np.linalg.inv(A.T@A+np.eye(9)/(prior_sd**2))
 coef=(residual@A)@inv
 coef=np.clip(coef,-cap,cap)
 rr=residual-coef@A.T
 return (rr**2).sum(axis=1)+((coef/prior_sd)**2).sum(axis=1),coef

def candidates(M,pkg,sigma):
 # Only location/severity range supported by pre-existing healthy-fixed FEM damage templates
 x=np.linspace(-8,8,33);sev=np.linspace(.15,.35,9)
 items=[];v=[]
 for xi in x:
  for si in sev:
   a=M.model_predict(xi,si,pkg['anchor_x'],pkg['anchor_d'],pkg['delta_20']).reshape(-1)
   items.append((float(xi),float(si)));v.append(a/sigma)
 return np.asarray(items),np.asarray(v)

def compute(a,d,M,feature,calibration=120,seed=2026):
 A=a['J']/a['sigma'][:,None]
 grid,templates=candidates(M,d,a['sigma'])
 if templates.shape!=(297,100):raise RuntimeError('Expected fixed 297-point damage grid')
 zero=np.zeros((1,len(a['sigma'])))
 def inference(obs):
  b=(obs-a['base'])/a['sigma']
  healthy,_=nuisance_cost(b,zero,A)
  damaged,coef=nuisance_cost(b,templates,A)
  i=int(np.argmin(damaged))
  return dict(gain=float(healthy[0]-damaged[i]),x=float(grid[i,0]),severity=float(grid[i,1]),
              inferred_nuisance_max_fraction=float(np.max(abs(coef[i]))),
              healthy_penalized_cost=float(healthy[0]),damage_penalized_cost=float(damaged[i]))
 rng=np.random.default_rng(seed)
 healthy_scores=[]
 for _ in range(calibration):
  y=a['base']+rng.normal(size=len(a['base']))*a['sigma']
  healthy_scores.append(inference(y)['gain'])
 threshold=float(np.quantile(healthy_scores,.95))
 results=[]
 for name in ('healthy',)+HOLD:
  r=inference(feature(name))
  true=TRUTH.get(name,(None,None))
  r.update(case_id=name,known_x_mm=true[0],known_E2_damage_fraction=true[1],
   detected=bool(r['gain']>threshold),healthy_95pct_noise_threshold=threshold,
   reserved_for_evaluation=bool(name in HOLD),
   absolute_position_error_mm=None if true[0] is None else abs(r['x']-true[0]),
   severity_error=None if true[1] is None else abs(r['severity']-true[1]))
  results.append(r)
 return results,dict(noise_seed=seed,healthy_only_trials=calibration,healthy_threshold=threshold,
  healthy_simulated_exceedance_fraction=float(np.mean(np.asarray(healthy_scores)>threshold)),
  calibrated_with_heldouts=False)

def selftest():
 A=np.eye(9);grid=np.zeros((2,9));grid[1]=1.;b=np.ones(9)
 cost,coef=nuisance_cost(b,grid,A,prior_sd=1.)
 assert cost[1]<cost[0] and coef.shape==(2,9)
 print('H5C7E SELFTEST PASS: material-nuisance profiling')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('selftest','check','run'),required=True)
 p.add_argument('--project',default=str(ROOT));p.add_argument('--damage-tag',default='run01');a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).expanduser().resolve()
 m,d,M,feature,gap=load(root,a.damage_tag,holdout=(a.stage=='run'))
 if a.stage=='check':print('H5C7E CHECK PASS: matching healthy nine-property and fixed-template damage models, healthy gap',gap);return
 out=root/OUT
 if out.exists() and any(out.iterdir()):raise RuntimeError('Protected joint inverse output '+str(out))
 results,cal=compute(m,d,M,feature)
 out.mkdir(parents=True)
 pd.DataFrame(results).to_csv(out/'H5C7_joint_damage_heldout.csv',index=False)
 summary=dict(stage='H5-C7-E',model='ADDITIVE whole-beam FEM local material tangent + fixed-material damage interpolation',
  nine_unknown_healthy_material_parameters=True,one_unknown_damage_location_x=True,one_unknown_damage_E2_severity=True,
  nuisance_max_rel=.15,unknown_full_26d_interface_q=False,
  actual_full_seven_region_hybrid_inverse=False,
  healthy_vs_damaged_reference_matched_RMS_noise_units=gap,
  four_damage_FEM_heldouts_used_only_for_evaluation=True,**cal,
  caveats=['Linear healthy material response approximate over +-15% locally',
           'Damage/material interactions not represented or validated',
           'Assumed independent Gaussian noise; virtual strains are not physical gauges',
           'Damage grid is trained on 8 old FEM cases, not universal location/severity model',
           'Source healthy material differs from 65V middle-material case',
           'Any result on 4 reserved FEM cases is a small-sample feasibility result, not production detection'])
 (out/'H5C7_joint_inverse_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('H5C7E JOINT INVERSE PILOT',pd.DataFrame(results)[['case_id','detected','x','severity','gain']].to_string(index=False))
if __name__=='__main__':main()
