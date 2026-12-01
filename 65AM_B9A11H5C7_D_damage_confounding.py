#!/usr/bin/env python3
"""H5-C7D: Are full-beam simulated damage signatures distinguishable from
uncertain healthy orthotropic material parameters at the LOCKED sensors?

Requires prepared H5C7C 9-property Jacobian plus B9A11J healthy/damage FEM
exports. Projects synthetic healthy-to-damage response onto the healthy
material tangent span, and audits the unexplained residual. NOT localization,
not a posterior, not independently validated damage diagnostic.
"""
from __future__ import annotations
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C7/damage_confounding01')
TRAIN=('I_DMG_X01_D01','I_DMG_X01_D02','I_DMG_X02_D01','I_DMG_X02_D02',
       'I_DMG_X03_D01','I_DMG_X03_D02','I_DMG_X04_D01','I_DMG_X04_D02')
HOLD=('I_DMG_X05_D03','I_DMG_X05_D04','I_DMG_X06_D03','I_DMG_X06_D04')
COMP=('LE22','LE12','U1','U2','U3')

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,float)**2)))
def loadpy(path,name):
 if not path.is_file():raise FileNotFoundError('Missing existing project script '+str(path))
 spec=importlib.util.spec_from_file_location(name,str(path));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare(root,readhold):
 pkg=root/'results/65AM_B9_coupled_feasibility/B9A11H5C7/fullbeam_inverse01/H5C7_fullbeam_linear_model.npz'
 if not pkg.is_file():raise FileNotFoundError('First run H5C7C --stage prepare: '+str(pkg))
 with np.load(pkg,allow_pickle=False) as z:d={k:np.asarray(z[k]).copy() for k in z.files}
 if int(d['n_sensors'])!=20:raise RuntimeError('Use locked 20 sensors for this damage study')
 J=loadpy(root/'65AM_B9A11J_compare_damage.py','h5c7j_damage')
 K=loadpy(root/'65AM_B9A11K_surface_damage_design.py','h5c7k_damage')
 names=('healthy',)+TRAIN+(HOLD if readhold else ())
 cases=K.load_cases(root,root/'B9A11J_exports',names)
 sites,groups,nodes=K.design_sites(cases['healthy'])
 obs=K.read_virtual_observables(cases,groups,nodes)
 ids=d['selected_site_ids'].astype(int)
 def feature(name):
  a=obs[name]
  return np.column_stack((a['strain'][ids,0],a['strain'][ids,1],a['u'][ids,0],a['u'][ids,1],a['u'][ids,2])).ravel()
 base=feature('healthy')
 # N9 healthy and damage healthy MUST be exactly the same FEM reference
 gap=rms((base-d['base'])/d['sigma'])
 if gap>0.01:raise RuntimeError('N9 healthy and damage healthy exports differ (RMS in sigma=%.6g); do not subtract'%gap)
 return d,names,feature,gap

def residualized(B,signal,prior_sd=.10):
 # Weighted nuisance material directions; regularized projection to avoid unstable inverse
 A=np.asarray(B,float);b=np.asarray(signal,float)
 coeff=np.linalg.solve(A.T@A+np.eye(A.shape[1])/prior_sd**2,A.T@b)
 explained=A@coeff
 return coeff,b-explained,explained

def test():
 A=np.eye(3);b=np.array([1.,2.,0.]);x,rem,exp=residualized(A,b,1e5)
 assert np.max(abs(rem))<1e-9 and np.max(abs(exp-b))<1e-9
 print('H5C7D SELFTEST PASS')

def run(root,stage):
 d,names,feature,gap=prepare(root,readhold=(stage=='run'))
 A=d['J']/d['sigma'][:,None];base=d['base'];sigma=d['sigma']
 if stage=='check':print('H5C7D CHECK PASS: 9 property nuisance directions and 8 damage scenarios; no holdout opened');return
 out=root/OUT
 if out.exists() and any(out.iterdir()):raise RuntimeError('Output protected '+str(out))
 # NO calibration or threshold selection using HOLD cases. Pure descriptive metrics.
 rows=[]
 for name in names[1:]:
  y=(feature(name)-base)/sigma
  coeff,res,expl=residualized(A,y,prior_sd=.10)
  signal=rms(y);after=rms(res)
  rows.append(dict(case_id=name,group='TRAIN' if name in TRAIN else 'RESERVED_HOLDOUT',
    response_RMS_in_assumed_sigma_units=signal,
    after_material_nuisance_projection_RMS_sigma=after,
    remaining_RMS_fraction=after/max(signal,1e-12),
    locally_explained_fraction_of_squared_norm=max(0.,1.-float(np.dot(res,res)/max(np.dot(y,y),1e-20))),
    inferred_spurious_max_material_fraction=float(np.max(abs(coeff))),
    warning='Residualized healthy-material tangent is not a localization accuracy or Bayesian posterior'))
 out.mkdir(parents=True)
 pd.DataFrame(rows).to_csv(out/'H5C7_damage_vs_material_uncertainty.csv',index=False)
 summary=dict(stage='H5-C7-D',whole_beam_simulated_damage_cases=len(rows),material_nuisance_dimensions=9,
  locked_virtual_sensors=20,N9_vs_damage_healthy_RMS_noise_units=gap,
  heldout_not_used_to_select_sensors_or_nuisance_matrix=True,
  damage_heldouts_evaluated_descriptively_only=True,
  interpretation='Damage residual AFTER projecting onto 9 healthy material directions is a detectability diagnostic; no damage localization claim',
  next=['Add geometry, load and interface-q nuisance directions using true full-coupled derivatives',
        'Generate joint variation of 9 material parameters and damage x/severity/width',
        'Train/evaluate a joint healthy-vs-damage inverse with independently held-out full-beam FEM cases'])
 (out/'H5C7_damage_confounding_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('H5C7D DONE',out)
 print(pd.DataFrame(rows)[['case_id','response_RMS_in_assumed_sigma_units','after_material_nuisance_projection_RMS_sigma']].to_string(index=False))

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('selftest','check','run'),required=True);p.add_argument('--project',default=str(ROOT));a=p.parse_args()
 if a.stage=='selftest':return test()
 run(Path(a.project).expanduser().resolve(),a.stage)
if __name__=='__main__':main()
