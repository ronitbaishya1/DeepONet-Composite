#!/usr/bin/env python3
"""H5-C6E: repeat the ORIGINAL H5-A Galerkin-corrected force evaluator.

This is NOT the raw B5 + L/K projection used by H5-C6B.
It reuses the validated H5-C2 Galerkin pipeline, first checks reproduction
of H5-C2 anchor secants, then evaluates shifted-q reference centers from H5-C5.
No Abaqus jobs, no training, no full 7-region solver and no changes to baseline.

Stages: selftest, check, run
"""
from __future__ import annotations
import argparse,csv,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C6/galerkin_replay01')
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
SELECT={6:('left_inner','center_left'),15:('center_right','right_inner')}
STEP=.01
CENTERS=(-.04,.04)
KEY=['input_q_index_0based','center_normalized_q_shift','face','output_q_index_0based']

def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as p:
  for b in iter(lambda:p.read(1048576),b''):h.update(b)
 return h.hexdigest()

def get_json(p):return json.loads(Path(p).read_text())
def rms(v):
 v=np.asarray(v,float)
 if v.size==0 or not np.isfinite(v).all():raise ValueError('Empty or invalid RMS')
 return float(np.sqrt(np.mean(v*v)))

def paths(root):
 return dict(
  c2_manifest=root/'H5_C2_probes/pilot01/manifest.json',
  c2_csv=root/'results/65AM_B9A11H5C2_secants/pilot01/H5C2_component_secants.csv',
  c4=root/'H5C5_source_C4/H5C4_component_derivatives.csv',
  c5=root/'results/65AM_B9_coupled_feasibility/B9A11H5C5/holdout01/H5C5_heldout_component_derivatives.csv',
  c5plan=root/'H5C5_plan/H5C5_plan.json',
  c5plan_sha=root/'H5C5_plan/H5C5_plan.sha256',
  weights=root/'H5C5_plan/H5C5_frozen_C4_weights.csv',
  old_csv=root/'H5C6_original_NO_export/H5C6_original_NO_fresh_derivatives.csv',
  anchor=root/'B9_coupled_anchor/B9_65V_anchor.npz',
  anchor_meta=root/'B9_coupled_anchor/B9_65V_anchor_manifest.json',
  bridge=root/'65AM_B9A11H5A_mac_inner_galerkin_bridge.py')

def check(root):
 p=paths(root)
 for k,x in p.items():
  if not x.is_file():raise FileNotFoundError('H5-C6E missing '+k+': '+str(x))
 c2m=get_json(p['c2_manifest']);c5p=get_json(p['c5plan']);am=get_json(p['anchor_meta'])
 if sha(p['c5plan'])!=p['c5plan_sha'].read_text().strip():raise RuntimeError('Changed H5-C5 plan')
 if sha(p['weights'])!=c5p['weights_csv_sha256'] or sha(p['c4'])!=c5p['source_sha256']['components_sha256']:
  raise RuntimeError('C4/C5 source integrity failed')
 if sha(p['anchor'])!=c2m['anchor_sha256'] or sha(p['anchor'])!=am['anchor_sha256'] or sha(p['anchor'])!=c5p['anchor_sha256']:
  raise RuntimeError('65V saved anchor provenance mismatch')
 if c2m.get('model_variant')!='trained_B5' or c2m.get('indices_0based')!=[6,15] or abs(c2m['delta_q_normalized']-STEP)>1e-12:
  raise RuntimeError('Wrong C2 reference plan')
 frozen=c2m['frozen']
 if frozen.get('method')!='Galerkin' or frozen.get('modes')!=6 or not np.isclose(frozen.get('cap_rms_mm',0),5e-6):
  raise RuntimeError('C2 Galerkin correction settings changed')
 with np.load(p['anchor'],allow_pickle=False) as z:
  anchorq=np.asarray(z['q'],dtype=float)
 if anchorq.shape!=(26,) or not np.allclose(anchorq,c2m['q_base_normalized'],rtol=0,atol=1e-12):
  raise RuntimeError('H5-C2 q anchor differs from saved 65V')
 c2=pd.read_csv(p['c2_csv']);c4=pd.read_csv(p['c4']);c5=pd.read_csv(p['c5']);old=pd.read_csv(p['old_csv']);w=pd.read_csv(p['weights'])
 if len(c2)!=52 or len(c4)!=18 or len(c5)!=36 or len(old)!=54 or len(w)!=4:
  raise RuntimeError('Incorrect input file row counts')
 t=c4.merge(c2,left_on=['input_q_index_0based','output_q_index_0based'],right_on=['input_q_index_0based','output_index_0based'],validate='one_to_one')
 if len(t)!=18 or not np.allclose(t.new_NO_slope_N_per_q,t.trained_B5_Galerkin_dg_dq_N_per_q,rtol=0,atol=1e-12):
  raise RuntimeError('C2 model slopes not identical to original C4 model slopes')
 if old[['input_q_index_0based','center_normalized_q_shift','face','output_q_index_0based']].duplicated().any():
  raise RuntimeError('Duplicate original NO entries')
 if set(w.face)!=set(SELECT[6]+SELECT[15]):raise RuntimeError('Unexpected blend faces')
 if len(c5p.get('cases',[]))!=8:raise RuntimeError('Expected 8 heldout Abaqus cases')
 print('H5-C6E CHECK PASS: source hashes, q anchor, C2 == C4 trained tangents, H5-A bridge available')
 return p,c2m,c4,c5,old,w

def request_specs(c2m):
 q0=np.asarray(c2m['q_base_normalized'],float)
 specs=[]
 for qi in SELECT:
  for center in (0.,)+CENTERS:
   for sg in (-1,1):
    offset=center+sg*STEP
    qq=q0.copy();qq[qi]+=offset
    pid=('q%02d'%qi)+'_'+('anchor' if center==0 else ('neg04' if center<0 else 'pos04'))+'_'+('minus' if sg<0 else 'plus')
    specs.append(dict(id=pid,qi=qi,center=center,sg=sg,q=qq))
 return specs

def safe_prepare_and_call(root,c2m,spec):
 tag='H5C6E_'+spec['id']
 req=root/BASE/'requests'/(spec['id']+'.json')
 output=root/'H5_bridge'/(tag+'_trained_B5')/'H5A_inner_forces.json'
 expected={'anchor_sha256':c2m['anchor_sha256'],'probe_id':spec['id'],'q_normalized':spec['q'].tolist()}
 if req.exists():
  prev=get_json(req)
  if prev!=expected:raise RuntimeError('Existing request differs, refusing overwrite: '+str(req))
 else:
  req.parent.mkdir(parents=True,exist_ok=True)
  req.write_text(json.dumps(expected,indent=2)+'\n')
 if not output.exists():
  cmd=[sys.executable,str(root/'65AM_B9A11H5A_mac_inner_galerkin_bridge.py'),
       '--stage','export','--project',str(root),'--model','trained_B5',
       '--tag',tag,'--q-json',str(req)]
  print('H5-A GALERKIN',spec['id'],flush=True)
  subprocess.run(cmd,cwd=str(root),check=True)
 if not output.is_file():raise FileNotFoundError('H5-A Galerkin result not exported: '+str(output))
 d=get_json(output)
 if d.get('stage')!='H5-A' or d.get('model_variant')!='trained_B5' or d.get('anchor_sha256')!=c2m['anchor_sha256']:
  raise RuntimeError('Wrong H5-A bridge result: '+str(output))
 if d.get('frozen')!=c2m['frozen']:
  raise RuntimeError('H5-A Galerkin correction changed from H5-C2: '+str(output))
 if not np.allclose(d['q_normalized'],spec['q'],rtol=0,atol=1e-12):
  raise RuntimeError('H5-A evaluated wrong normalized q')
 if d.get('correction_does_not_use_FEM_truth') is not True or len(d.get('per_region_checks',[]))!=2:
  raise RuntimeError('H5-A did not provide original independent Galerkin checks')
 for item in d['per_region_checks']:
  if item.get('correction_rms_mm',1e100)>5.00001e-6 or item.get('free_node_force_after_N',1e100)>item.get('free_node_force_before_N',0)+1e-8:
   raise RuntimeError('H5-A correction safety/physics sanity failed: '+str(output))
 v={f:np.asarray(d['inner_force_N'][f],float) for fs in SELECT.values() for f in fs}
 for f,arr in v.items():
  if arr.shape!=(COUNTS[FACES.index(f)],) or not np.isfinite(arr).all():raise RuntimeError('Bad model modes '+f)
 return v

def build_derivatives(results):
 starts={};k=0
 for f,n in zip(FACES,COUNTS):starts[f]=k;k+=n
 rows=[]
 for qi,faces in SELECT.items():
  for center in (0.,)+CENTERS:
   m=results[(qi,center,-1)];p=results[(qi,center,1)]
   for f in faces:
    vals=(p[f]-m[f])/(2*STEP)
    for i,y in enumerate(vals):
     rows.append(dict(input_q_index_0based=qi,center_normalized_q_shift=center,
                      face=f,output_q_index_0based=starts[f]+i,
                      fresh_trained_B5_Galerkin_dg_dq_N_per_q=float(y)))
 df=pd.DataFrame(rows)
 if len(df)!=54 or df[KEY].duplicated().any():raise RuntimeError('Expected 54 unique derivatives')
 return df

def run(root):
 p,c2m,c4,c5,old,w=check(root)
 out=root/BASE
 target=out/'H5C6E_fresh_Galerkin_derivatives.csv'
 if target.exists():raise FileExistsError('Protected completed output: '+str(target))
 results={}
 for spec in request_specs(c2m):
  results[(spec['qi'],spec['center'],spec['sg'])]=safe_prepare_and_call(root,c2m,spec)
 deriv=build_derivatives(results)
 anchor=deriv.loc[deriv.center_normalized_q_shift==0].merge(
  c4[['input_q_index_0based','face','output_q_index_0based','trained_B5_Galerkin_dg_dq_N_per_q','force_scale_N']],
  on=['input_q_index_0based','face','output_q_index_0based'],validate='one_to_one')
 if len(anchor)!=18:raise RuntimeError('Wrong H5-C2 anchor reproduction entries')
 anchor['scaled_difference']=(anchor.fresh_trained_B5_Galerkin_dg_dq_N_per_q-anchor.trained_B5_Galerkin_dg_dq_N_per_q)/anchor.force_scale_N
 repro=rms(anchor.scaled_difference)
 anchor.to_csv(out/'H5C6E_anchor_reproduction.csv',index=False)
 print('H5-A Galerkin anchor reproduction normalized RMS = %.8g'%repro)
 if repro>0.005:
  (out/'H5C6E_STOP.txt').write_text('Current H5-A bridge cannot reproduce original C2 Galerkin derivatives. Investigate before comparison.\n')
  raise RuntimeError('H5-C2 Galerkin reproduction FAILED (RMS %.7g). Do not proceed.'%repro)
 hold=deriv.loc[deriv.center_normalized_q_shift!=0]
 oldh=old.loc[old.center_normalized_q_shift!=0]
 joined=c5[KEY+['Abaqus_newcenter_slope_N_per_q','force_scale_N']].merge(
  oldh[KEY+['fresh_old_NO_dg_dq_N_per_q']],on=KEY,validate='one_to_one').merge(
  hold,on=KEY,validate='one_to_one').merge(w[['face','alpha']],on='face',validate='many_to_one')
 if len(joined)!=36:raise RuntimeError('Wrong heldout joint sample')
 alpha=joined.alpha.to_numpy(float)
 joined['fresh_blend_N_per_q']=joined.fresh_old_NO_dg_dq_N_per_q+alpha*(joined.fresh_trained_B5_Galerkin_dg_dq_N_per_q-joined.fresh_old_NO_dg_dq_N_per_q)
 ref=joined.Abaqus_newcenter_slope_N_per_q.to_numpy(float);scale=joined.force_scale_N.to_numpy(float)
 metrics={}
 for name,values in [('old',joined.fresh_old_NO_dg_dq_N_per_q),('trained_Galerkin',joined.fresh_trained_B5_Galerkin_dg_dq_N_per_q),('frozen_C4_blend',joined.fresh_blend_N_per_q)]:
  joined[name+'_scaled_error']=(np.asarray(values,float)-ref)/scale
  metrics[name]=rms(joined[name+'_scaled_error'])
 groups=[]
 for (f,c),d in joined.groupby(['face','center_normalized_q_shift']):
  groups.append(dict(face=f,center_normalized_q_shift=float(c),old_RMS=rms(d.old_scaled_error),
   trained_Galerkin_RMS=rms(d.trained_Galerkin_scaled_error),blend_RMS=rms(d.frozen_C4_blend_scaled_error)))
 g=pd.DataFrame(groups)
 worsen=(g.blend_RMS>1.01*g.old_RMS).any()
 gain=100*(metrics['old']-metrics['frozen_C4_blend'])/metrics['old']
 summary={'stage':'H5-C6E-original-H5A-Galerkin-replay','anchor_C2_reproduction_normalized_RMS':repro,
  'heldout_Abaqus_reference_count':8,'heldout_derivative_components':36,
  'RMS_normalized':metrics,'blend_gain_vs_original_pct':gain,
  'any_face_center_worsens_over_1pct':bool(worsen),
  'guarded_local_gate_pass':bool(gain>=5 and not worsen),
  'Galerkin_replay_from_original_H5A':True,
  'frozen_blend_C4_weights_not_retuned':True,
  'full_26x26_jacobian_verified':False,'seven_region_solver_approved':False,
  'interpretation':'Same correction method as C2; candidate Galerkin force proxy is not exact Abaqus physics or converged seven-region coupling.'}
 deriv.to_csv(target,index=False)
 joined.to_csv(out/'H5C6E_heldout_fresh_comparison.csv',index=False)
 g.to_csv(out/'H5C6E_heldout_face_metrics.csv',index=False)
 (out/'H5C6E_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('H5-C6E RESULT',json.dumps(summary,indent=2));print('Files:',out)

def selftest():
 assert len(request_specs({'q_base_normalized':[0.]*26}))==12
 assert list(SELECT)==[6,15]
 sample={}
 for spec in request_specs({'q_base_normalized':[0.]*26}):
  sample[(spec['qi'],spec['center'],spec['sg'])]={f:np.arange(COUNTS[FACES.index(f)])*3.+2.*spec['q'][spec['qi']] for f in SELECT[spec['qi']]}
 d=build_derivatives(sample)
 assert len(d)==54 and np.allclose(d.fresh_trained_B5_Galerkin_dg_dq_N_per_q,2.,atol=1e-12)
 print('H5-C6E SELFTEST PASS: 12 Galerkin calls and 54 force derivatives')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',required=True,choices=('selftest','check','run'))
 p.add_argument('--project',default=str(ROOT))
 a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).expanduser().resolve()
 if not root.is_dir():raise FileNotFoundError(root)
 if a.stage=='check':check(root);return
 run(root)
if __name__=='__main__':main()
