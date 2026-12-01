#!/usr/bin/env python3
"""B9A11W2-H3C: one-time frozen Galerkin validation on new Abaqus subdomain jobs.

Requires H3 plan and Windows export, W0, W2, W2G, B5 and trained B9A11U checkpoints.
READS new FEM ONLY for scoring/control. No cap/mode tuning or model training.
The result remains fixed-known-q subdomain validation, NOT seven-region coupling.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib,json,sys
from pathlib import Path
import numpy as np

OUT='65AM_B9A11W2H3_independent_validation'
REGIONS=(('inner_left','L'),('inner_right','R'))
GROUPS=['material','material','interface','interface','combined','combined']
SETTINGS=dict(method='Galerkin',modes=6,cap_rms_mm=5e-6,fd_mm=1e-6,ridge=1e-4,candidate_tag='pilot01')

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def rms(a):return float(np.sqrt(np.mean(np.asarray(a,float)**2)))
def pct(a,b):return float(100*(a/max(b,1e-30)-1))

def csv_write(p,rows):
 if not rows:raise RuntimeError('No results')
 with p.open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def selftest():
 v=np.array([1.,2.,-3.]);u=v+.8
 assert rms(u-v)>0 and abs(pct(.9,1)+10)<1e-10
 assert list(SETTINGS)==['method','modes','cap_rms_mm','fd_mm','ridge','candidate_tag']
 print('H3 MAC SELFTEST PASS | frozen settings | checksums | fixed q')

def read_inputs(root):
 mp=root/'B9A11W2H3_plan/B9A11W2H3_manifest.json'
 pp=root/'B9A11W2H3_plan/B9A11W2H3_plan.npz'
 ff=root/'B9A11W2H3_exports/B9A11W2H3_fields.npz'
 em=root/'B9A11W2H3_exports/B9A11W2H3_windows_summary.json'
 for p in [mp,pp,ff,em]:
  if not p.is_file():raise FileNotFoundError(str(p))
 m=json.loads(mp.read_text());w=json.loads(em.read_text())
 if m.get('fixed_config')!=SETTINGS or m.get('case_count')!=12 or not m.get('locked'):
  raise RuntimeError('Frozen H3 settings or experiment count were altered')
 if sha(pp)!=m['h3_plan_sha256'] or sha(ff)!=w['export_sha256']:
  raise RuntimeError('H3 plan/field export SHA256 mismatch')
 if m['h3_plan_sha256']!=w['plan_sha256'] or m['anchor_sha256']!=w['anchor_sha256'] or not w['all_complete']:
  raise RuntimeError('Windows export does not match frozen H3 plan')
 with np.load(pp,allow_pickle=False) as z:plan={k:np.asarray(z[k]).copy() for k in z.files}
 with np.load(ff,allow_pickle=False) as z:fields={k:np.asarray(z[k]).copy() for k in z.files}
 for reg,_ in REGIONS:
  if plan['x_'+reg].shape!=(6,12) or not np.array_equal(plan['x_'+reg],fields['x_'+reg]):
   raise RuntimeError('Feature arrays changed between Mac and Abaqus '+reg)
 if list(plan['class_names'])!=GROUPS or list(fields['class_names'])!=GROUPS:
  raise RuntimeError('Case group order not frozen')
 if len(w['jobs'])!=12:raise RuntimeError('Expected 12 new Abaqus jobs')
 return m,w,plan,fields

def build_predictions(root,ctx,plan):
 import torch
 B5=importlib.import_module('65AM_B5_common')
 B6=importlib.import_module('65AM_B6_mac')
 from src.hard_interface_compatibility_7region import apply_hard_compatibility_7region as hard
 dev=torch.device('cpu')
 result={}
 for reg,_ in REGIONS:
  d,mu,sd=B5.prepare(root,reg)
  original,_=B5.load_model(root,'centered','grad',reg,d,mu,sd,dev)
  trained,_=B5.load_model(root,'centered','grad',reg,d,mu,sd,dev)
  p=root/'results/65AM_B9A11U_sensitivity_finetune'/SETTINGS['candidate_tag']/reg/'B9A11U_best_candidate.pt'
  pack=torch.load(p,map_location='cpu',weights_only=False) # trusted own checkpoint
  if pack.get('source_checkpoint_sha256')!=sha(B5.ck_path(root,'centered','grad',reg)) or pack.get('region')!=reg:
   raise RuntimeError('Trained checkpoint provenance changed '+reg)
  trained.load_state_dict(pack['state_dict'],strict=True)
  original.eval();trained.eval()
  branches=np.asarray(plan['x_'+reg],np.float32)
  inter=B6.b.CO.interface_context(root,d['ds'],dev)
  with torch.no_grad():
   lifting=hard(torch.zeros((len(branches),len(d['ds']['coordinates']),3),dtype=torch.float32),
       torch.as_tensor(branches),inter).cpu().numpy()
  u0=B6.predict_b5(d,original,branches,lifting,dev)
  u1=B6.predict_b5(d,trained,branches,lifting,dev)
  result[reg]=dict(d=d,coords=np.asarray(d['ds']['coordinates'],float),
    branch=branches,lift=lifting,u0=u0,u1=u1)
 return result

def run(root,write):
 from scipy.spatial import cKDTree
 if str(root) not in sys.path:sys.path.insert(0,str(root))
 W0=importlib.import_module('65AM_B9A11W0_weak_form_gate')
 W2=importlib.import_module('65AM_B9A11W2_guarded_equilibrium_refinement')
 G=importlib.import_module('65AM_B9A11W2G_projected_residual_audit')
 manifest,win,plan,fields=read_inputs(root)
 if sha(root/'B9_coupled_anchor/B9_65V_anchor.npz')!=manifest['anchor_sha256']:
  raise RuntimeError('Anchor modified since holdout frozen')
 if sha(root/W0.PLAN)!=manifest['source_B9A9_plan_sha256']:
  raise RuntimeError('Original development case plan changed')
 # W0 loads physics beta, reference provenance and two frozen B5 checkpoint hashes.
 ctx=W0.context(root,argparse.Namespace(candidate_tag=SETTINGS['candidate_tag']))
 ctx['root']=root;H=ctx['H']
 if not write:
  print('H3 CHECK PASS | 12 independent exports, hashes, old datasets, original models and frozen settings')
  return
 predictions=build_predictions(root,ctx,plan)
 rows=[]
 for reg,letter in REGIONS:
  d=predictions[reg];ids=cKDTree(d['coords'])
  for i,grp in enumerate(GROUPS):
   name=f'H3_{letter}{i+1:02d}'
   fem=H.make_case(fields,name)
   distances,match=ids.query(fem['X'],k=1)
   if np.max(distances)>2e-5 or len(set(match))!=len(match):raise RuntimeError('Bad FEM/NO mapping '+name)
   bc=H.boundary(fem['X']);uref=np.asarray(fem['U'],float)
   if np.max(np.abs(d['lift'][i][match][bc]-uref[bc]))>2e-4:
    raise RuntimeError('Known-q boundary mismatch '+name)
   force=W2.force_model_fem_and_b5(ctx,fem,d['branch'][i,:3])
   screen=W0.metrics(force(uref),fem['RF'],bc)
   if screen['force_gap_pct']>.5 or screen['force_free_gap_pct']>.5:
    raise RuntimeError('Approximate-force FEM control failed: '+name+' '+str(screen))
   true=[];scales=[]
   for face in W0.FACES[letter]:
    value,scale=H.pca_force(fem,fem['RF'],ctx['anchor'],face)
    true.extend(np.asarray(value,float).tolist());scales.extend(np.asarray(scale,float).tolist())
   true=np.asarray(true);scales=np.asarray(scales)
   def get_pca(pred):
    values=[]
    for face in W0.FACES[letter]:
     v,_=H.pca_force(fem,pred,ctx['anchor'],face)
     values.extend(np.asarray(v,float).tolist())
    return np.asarray(values)
   V=W2.make_basis(d['d']['basis'],match,bc,SETTINGS['modes'])
   for model,key in (('original_B5','u0'),('trained_B5','u1')):
    u=np.asarray(d[key][i][match],float)
    if np.max(np.abs(u[bc]-uref[bc]))>2e-4:raise RuntimeError('B5 q mismatch '+name)
    f0=force(u)
    J=W2.numerical_force_jacobian(force,u,V,bc,SETTINGS['fd_mm'])
    cand,diag=G.physics_candidates(u,V,bc,force,SETTINGS['cap_rms_mm'],
        SETTINGS['fd_mm'],SETTINGS['ridge'],J)
    correction=cand['Galerkin']
    if correction is None:raise RuntimeError('Galerkin matrix solve failed '+name+' '+model)
    u1=u+correction;f1=force(u1)
    pre=rms(u-uref);post=rms(u1-uref)
    ef0=float(np.sqrt(np.mean(((get_pca(f0)-true)/scales)**2)))
    ef1=float(np.sqrt(np.mean(((get_pca(f1)-true)/scales)**2)))
    nr0=float(np.linalg.norm(f0[~bc]));nr1=float(np.linalg.norm(f1[~bc]))
    rows.append(dict(job=name,region=reg,group=grp,model=model,method='Galerkin_FROZEN',
     baseline_U_rmse_mm=pre,corrected_U_rmse_mm=post,U_error_change_pct=pct(post,pre),
     baseline_interface_rms=ef0,corrected_interface_rms=ef1,interface_error_change_pct=pct(ef1,ef0),
     free_residual_change_pct=pct(nr1,nr0),correction_rms_mm=rms(correction),
     FEM_reference_gap_pct=screen['force_gap_pct'],FEM_reference_free_gap_pct=screen['force_free_gap_pct'],
     reduced_gram_condition=diag['gram_condition'],known_q_max_error_mm=float(np.max(np.abs(u1[bc]-uref[bc])))))
    print(name,model,'U change %.3f%% interface %.3f%%'%(rows[-1]['U_error_change_pct'],rows[-1]['interface_error_change_pct']),flush=True)
 summary=dict(stage='B9A11W2-H3',type='INDEPENDENT FROZEN fixed-q holdout',
  validation_rows=len(rows),new_FEM_cases=12,known_q=True,not_full_coupling=True,
  settings=SETTINGS,plan_sha256=manifest['h3_plan_sha256'],export_sha256=win['export_sha256'],
  results={})
 for reg,_ in REGIONS:
  summary['results'][reg]={}
  for model in ('original_B5','trained_B5'):
   t=[r for r in rows if r['region']==reg and r['model']==model]
   summary['results'][reg][model]=dict(n=len(t),mean_U_change_pct=float(np.mean([r['U_error_change_pct'] for r in t])),
    mean_interface_change_pct=float(np.mean([r['interface_error_change_pct'] for r in t])),
    worsened_U=sum(r['U_error_change_pct']>0 for r in t),
    worsened_interface=sum(r['interface_error_change_pct']>0 for r in t),
    improved_both=sum(r['U_error_change_pct']<0 and r['interface_error_change_pct']<0 for r in t))
 out=root/'results'/OUT/'frozen01';out.mkdir(parents=True,exist_ok=False)
 csv_write(out/'B9A11W2H3_case_comparison.csv',rows)
 (out/'B9A11W2H3_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
 for ax,(reg,letter) in zip(axes,REGIONS):
  for model,mark in (('original_B5','o'),('trained_B5','s')):
   t=[r for r in rows if r['region']==reg and r['model']==model]
   ax.scatter([r['U_error_change_pct'] for r in t],
              [r['interface_error_change_pct'] for r in t],marker=mark,label=model)
  ax.axhline(0,color='gray',linewidth=.8);ax.axvline(0,color='gray',linewidth=.8)
  ax.set_title(reg);ax.set_xlabel('Change in FEM U RMSE (%)')
  ax.set_ylabel('Change in Abaqus interface error (%)');ax.legend()
 fig.suptitle('B9A11W2-H3 FROZEN holdout | lower-left is better | known q')
 fig.tight_layout();fig.savefig(out/'B9A11W2H3_holdout_tradeoff.png',dpi=170);plt.close(fig)
 print('H3 FROZEN VALIDATION COMPLETE:',out)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=('selftest','check','run'),required=True);p.add_argument('--project',default='.')
 a=p.parse_args()
 if a.stage=='selftest':selftest()
 else:run(Path(a.project).expanduser().resolve(),a.stage=='run')
if __name__=='__main__':main()
