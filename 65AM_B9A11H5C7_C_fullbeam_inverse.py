#!/usr/bin/env python3
"""H5-C7C: guarded *whole-specimen FEM* 9-property LOCAL inverse pilot.

Uses 19 matching full 3-point-bending Abaqus simulations: 1 healthy +
9 properties times +/-5%. Uses previously locked B9A11L virtual sensors,
not FEM-accurate physical strain gauges. Does not train/deploy 7-region solver.
A user-supplied observation CSV is required for real inverse mode.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C7/fullbeam_inverse01')
PARS=('E1','E2','E3','nu12','nu13','nu23','G12','G13','G23')
NOMINAL=np.array([45000.,12000.,12000.,.28,.28,.40,4500.,4500.,3500.])
COMP=('LE22','LE12','U1','U2','U3')
H=.05

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.square(np.asarray(x,float)))))
def load_py(path,name):
 if not path.is_file():raise FileNotFoundError('Missing existing project script '+str(path))
 spec=importlib.util.spec_from_file_location(name,str(path))
 obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def get_files(root,read_cases=True):
 J=load_py(root/'65AM_B9A11J_compare_damage.py','h5c7j')
 K=load_py(root/'65AM_B9A11K_surface_damage_design.py','h5c7k')
 N=load_py(root/'65AM_B9A11N_B_rank_nine_properties.py','h5c7n')
 export=root/'B9A11J_exports'
 lock=root/'results/65AM_B9A11L_balanced_design/design01/B9A11L_locked_sensor_design.csv'
 if not export.is_dir() or not lock.is_file():raise FileNotFoundError('Need B9A11J_exports/ and original B9A11L_locked_sensor_design.csv')
 if not read_cases:return J,K,N,None,None,None,None
 cases=N.gather(root,export,None,J)  # includes verified healthy and 18 N9 perturbations
 sites,groups,nodes,indices=N.get_locked_design(root,cases['healthy'],K)
 return J,K,N,cases,sites,groups,nodes

def models(root,n):
 J,K,N,cases,sites,groups,nodes=get_files(root)
 # Same locks as N sensitivity study: no fitting sensor positions on held-out observations.
 loc=pd.read_csv(root/'results/65AM_B9A11L_balanced_design/design01/B9A11L_locked_sensor_design.csv')
 rows=loc[loc.sensor_count==n].sort_values('sensor_rank')
 if len(rows)!=n or rows.site_id.duplicated().any():raise RuntimeError('Sensor selection must be unique')
 idx=rows.site_id.to_numpy(dtype=int)
 def obs(obj):
  v=N.make_virtual(obj,groups,nodes,idx)
  return np.column_stack([v[x] for x in COMP]).reshape(-1)
 base=obs(cases['healthy'])
 Jac=np.column_stack([(obs(cases['N9_'+par+'_P'])-obs(cases['N9_'+par+'_M']))/(2*H) for par in PARS])
 if base.shape!=(n*5,) or Jac.shape!=(n*5,9) or not np.isfinite(Jac).all():raise RuntimeError('Wrong fullbeam 9-parameter data')
 sigma=np.tile([25.e-6,25.e-6,.0002,.0002,.0002],n)
 return base,Jac,sigma,rows,sha(root/'results/65AM_B9A11L_balanced_design/design01/B9A11L_locked_sensor_design.csv')

def inverse_math(base,J,sigma,observed,prior_sd=.10,max_rel=.15):
 base=np.asarray(base,float);J=np.asarray(J,float);sigma=np.asarray(sigma,float);observed=np.asarray(observed,float)
 if base.shape!=sigma.shape or observed.shape!=base.shape or J.shape!=(len(base),9):raise RuntimeError('Inverse shape mismatch')
 if not np.isfinite(observed).all() or np.any(sigma<=0):raise RuntimeError('Invalid observations/assumed noise')
 A=J/sigma[:,None];b=(observed-base)/sigma
 # Gaussian prior centered at healthy; MAP bounded ±15% fractional shift.
 mat=np.vstack((A,np.eye(9)/prior_sd));target=np.r_[b,np.zeros(9)]
 x=lsq_linear(mat,target,bounds=(-max_rel,max_rel),max_iter=200,tol=1.e-11)
 if not x.success:raise RuntimeError('Material MAP optimization not converged '+str(x.message))
 p=NOMINAL*(1+x.x)
 # This is elastic small-strain SPD check (not full Abaqus material validation).
 E1,E2,E3,n12,n13,n23,G12,G13,G23=p
 S=np.array([[1/E1,-n12/E1,-n13/E1],[-n12/E1,1/E2,-n23/E2],[-n13/E1,-n23/E2,1/E3]])
 if np.linalg.eigvalsh(S).min()<=0:raise RuntimeError('Recovered orthotropic elastic compliance not positive definite')
 posterior_cov=np.linalg.pinv(A.T@A+np.eye(9)/prior_sd**2)
 sv=np.linalg.svd(A,compute_uv=False)
 return dict(relative_delta=x.x,estimated=p,residual_whitened=b-A@x.x,
    whitened_data_RMS_before=rms(b),whitened_data_RMS_after=rms(b-A@x.x),
    posterior_std_rel=np.sqrt(np.maximum(np.diag(posterior_cov),0.)),
    singular_values=sv,rank_at_1e_minus_3=int(np.sum(sv>max(sv)*1e-3)),
    condition=float(sv[0]/sv[-1]) if sv[-1]>1e-12 else None,
    bound_hits=np.flatnonzero(abs(x.x)>=max_rel-1e-5).tolist())

def selftest():
 rng=np.random.default_rng(1);J=rng.normal(size=(100,9))*.02;sig=np.ones(100)*.0002
 t=np.array([.01,-.02,.005,.01,0,0,.003,0,-.004]);base=np.zeros(100)
 d=inverse_math(base,J,sig,J@t,prior_sd=.2)
 assert np.max(abs(d['relative_delta']-t))<.0001
 print('H5C7C SELFTEST PASS: nine-property local bounded inverse')

def prep(root,n):
 base,J,sigma,rows,locksha=models(root,n)
 out=root/OUT
 if out.exists() and any(out.iterdir()):raise RuntimeError('Protected inverse preparation exists: '+str(out))
 out.mkdir(parents=True)
 np.savez_compressed(out/'H5C7_fullbeam_linear_model.npz',base=base,J=J,sigma=sigma,
  property_names=np.array(PARS),nominal=NOMINAL,components=np.array(COMP),
  selected_site_ids=rows.site_id.to_numpy(dtype=int),locked_sha256=np.array(locksha),n_sensors=np.array(n))
 rec=[]
 for r in rows.itertuples():
  idx=int(r.site_id)
  for k,comp in enumerate(COMP):
   pos=len(rec)
   rec.append(dict(site_id=idx,component=comp,reference_healthy_value=float(base[pos]),
    assumed_sigma=float(sigma[pos]),observed_value='',observation_source='',
    center_x_mm=float(r.center_x_mm),surface=str(r.surface)))
 pd.DataFrame(rec).to_csv(out/'H5C7_observations_TEMPLATE.csv',index=False)
 sv=np.linalg.svd(J/sigma[:,None],compute_uv=False)
 meta=dict(stage='H5-C7-C',model='Full specimen Abaqus one-step locally linearized material inverse (NOT 7-region hybrid)',
  healthy_material=dict(zip(PARS,NOMINAL.tolist())),n_sensors=n,n_components=len(base),
  rank_1e_minus_3=int(np.sum(sv>sv[0]*1e-3)),singular_values=sv.tolist(),
  source_lock_sha256=locksha,sensitivity_fraction=H,
  data='healthy plus 18 independently solved N9 Abaqus whole-beam perturbations',
  warning='No inverse result until independent observation CSV is supplied; limited to local ±15% and model/noise assumptions')
 (out/'H5C7_inverse_preparation.json').write_text(json.dumps(meta,indent=2)+'\n')
 print('H5C7C PREPARED',out,'singular values',sv.round(2))

def load_prepared(root):
 out=root/OUT;npz=out/'H5C7_fullbeam_linear_model.npz'
 if not npz.is_file():raise FileNotFoundError('Run --stage prepare first: '+str(npz))
 with np.load(npz,allow_pickle=False) as z:a={k:np.asarray(z[k]).copy() for k in z.files}
 lk=root/'results/65AM_B9A11L_balanced_design/design01/B9A11L_locked_sensor_design.csv'
 if sha(lk)!=str(a['locked_sha256']):raise RuntimeError('Original frozen sensors were modified')
 return a

def save_result(out,prefix,d,tag):
 values=[dict(property=name,nominal=float(n0),estimated=float(v),relative_change=float(z),
     local_gaussian_std_rel=float(sd)) for name,n0,v,z,sd in zip(PARS,NOMINAL,d['estimated'],d['relative_delta'],d['posterior_std_rel'])]
 pd.DataFrame(values).to_csv(out/(prefix+'_material_estimates.csv'),index=False)
 info={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in d.items()}
 info.update(stage='H5-C7-C',experiment=tag,local_linearized_FEM=True,seven_region_joint_inverse=False,
  uncertainty_is_prior_and_assumed_noise_based_not_calibrated=True,
  damage_could_confuse_material_inverse=True)
 (out/(prefix+'_summary.json')).write_text(json.dumps(info,indent=2)+'\n')
 print(prefix,'normalized residual before / after:',d['whitened_data_RMS_before'],d['whitened_data_RMS_after'])

def demo(root):
 a=load_prepared(root);out=root/OUT
 if (out/'H5C7_SYNTHETIC_DEMO_summary.json').exists():raise RuntimeError('Protected demo exists')
 truth=np.array([.02,-.04,.01,.01,0.,-.01,.03,0.,.005])
 noise=np.random.default_rng(23).normal(size=len(a['base']))*.35*a['sigma']
 y=a['base']+a['J']@truth+noise
 d=inverse_math(a['base'],a['J'],a['sigma'],y)
 save_result(out,'H5C7_SYNTHETIC_DEMO',d,'ONLY mathematically synthesized from same local J; NOT independent validation')
 print('Truth fractional shifts:',dict(zip(PARS,truth)))

def invert(root,obsfile):
 a=load_prepared(root);out=root/OUT
 if (out/'H5C7_OBSERVED_inverse_summary.json').exists():raise RuntimeError('Protected observed inverse output exists')
 x=pd.read_csv(obsfile)
 n=int(a['n_sensors']);want=['site_id','component','observed_value','observation_source']
 if any(k not in x for k in want) or len(x)!=n*5:raise RuntimeError('Input must be filled H5C7 observations template with exactly %d entries'%(n*5))
 if x['observed_value'].isna().any() or x['observation_source'].isna().any():raise RuntimeError('Observations are blank; do not use healthy template as new measurements')
 seq=[(int(r.site_id),str(r.component)) for r in x.itertuples()]
 expected=[(int(site),comp) for site in a['selected_site_ids'] for comp in COMP]
 if seq!=expected:raise RuntimeError('Observation rows/order do not match locked full-beam sensor plan')
 y=x['observed_value'].to_numpy(dtype=float)
 d=inverse_math(a['base'],a['J'],a['sigma'],y)
 save_result(out,'H5C7_OBSERVED_inverse',d,'Supplied observations: '+str(obsfile))

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('selftest','check','prepare','demo','invert'),required=True)
 p.add_argument('--project',default=str(ROOT));p.add_argument('--sensors',type=int,default=20,choices=(10,20));p.add_argument('--observations',default='')
 a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).resolve()
 if a.stage in ('check','prepare'):
  if a.stage=='check':models(root,a.sensors);print('H5C7C CHECK PASS: 19 same-mesh fullbeam FEM states and locked sensors');return
  return prep(root,a.sensors)
 if a.stage=='demo':return demo(root)
 if not a.observations:raise RuntimeError('Supply --observations PATH with genuine independent values in the template')
 invert(root,Path(a.observations))
if __name__=='__main__':main()
