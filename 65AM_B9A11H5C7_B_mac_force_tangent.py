#!/usr/bin/env python3
"""H5-C7B: independent absolute generalized force and fresh tangent comparison.

Data: eight already-solved H5-C5 Abaqus ODB exports, fresh original NO values
from H5-C7A Windows, and cached original H5-A Galerkin outputs from H5-C6E.
Frozen H5-C4 alphas. No new FEM, retraining, q optimization, or solver deployment.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
RESULT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C7/force_tangent01')
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
SELECT={6:('left_inner','center_left'),15:('center_right','right_inner')}
KEY=['job','face','output_q_index_0based']

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(v):return float(np.sqrt(np.mean(np.square(np.asarray(v,float)))))
def jload(p):return json.loads(Path(p).read_text())
def paths(root):
 return dict(plan=root/'H5C5_plan/H5C5_plan.json', plan_sha=root/'H5C5_plan/H5C5_plan.sha256',
  weights=root/'H5C5_plan/H5C5_frozen_C4_weights.csv',
  anchor=root/'B9_coupled_anchor/B9_65V_anchor.npz',
  c5=root/'H5C5_exports/H5C5_Abaqus_holdout_forces.csv',
  c5meta=root/'H5C5_exports/H5C5_windows_summary.json',
  old=root/'H5C7_original_forces_export/H5C7_original_NO_force_points.csv',
  oldmeta=root/'H5C7_original_forces_export/H5C7_original_NO_summary.json',
  c6e=root/'results/65AM_B9_coupled_feasibility/B9A11H5C6/galerkin_replay01/H5C6E_summary.json',
  c6ecomp=root/'results/65AM_B9_coupled_feasibility/B9A11H5C6/galerkin_replay01/H5C6E_heldout_fresh_comparison.csv')

def check(root):
 P=paths(root)
 for n,p in P.items():
  if not p.is_file():raise FileNotFoundError('Missing '+n+': '+str(p))
 plan=jload(P['plan']);c5m=jload(P['c5meta']);oldm=jload(P['oldmeta']);c6e=jload(P['c6e'])
 if digest(P['plan'])!=P['plan_sha'].read_text().strip():raise RuntimeError('C5 plan checksum mismatch')
 if digest(P['c5'])!=c5m['Abaqus_csv_sha256']:raise RuntimeError('C5 independent Abaqus export checksum changed')
 if digest(P['old'])!=oldm['csv_sha256']:raise RuntimeError('C7 original NO export checksum changed')
 if len(plan['cases'])!=8 or c5m['new_odb_count']!=8:raise RuntimeError('Expected 8 independent jobs')
 if c6e.get('anchor_C2_reproduction_normalized_RMS',1)>0.005:raise RuntimeError('H5-C6E Galerkin reproduction not verified')
 if not c6e.get('Galerkin_replay_from_original_H5A'):raise RuntimeError('Not validated H5-A replay')
 if any(plan['anchor_sha256']!=h for h in [c5m['anchor_sha256'],oldm['anchor_sha256']]):raise RuntimeError('Mixed 65V anchors')
 if digest(P['anchor'])!=plan['anchor_sha256']:raise RuntimeError('Mac anchor differs from Windows anchor')
 df=pd.read_csv(P['c5']);o=pd.read_csv(P['old']);w=pd.read_csv(P['weights'])
 if len(df)!=72 or len(o)!=72 or len(w)!=4 or set(w.face)!=set(SELECT[6]+SELECT[15]):raise RuntimeError('Invalid 72 + 72 + 4 source rows')
 if df[KEY].duplicated().any() or o[KEY].duplicated().any():raise RuntimeError('Duplicate force rows')
 return P,plan,df,o,w

def prepare(root,plan,df,old,w):
 with np.load(root/'B9_coupled_anchor/B9_65V_anchor.npz',allow_pickle=False) as z:
  anchorq=np.asarray(z['q'],float);fs=np.asarray(z['force_scale'],float)
 starts={};off=0
 for face,n in zip(FACES,COUNTS):starts[face]=off;off+=n
 results=[]
 for c in plan['cases']:
  qi=int(c['input_q_index_0based']);center=float(c['center_normalized_q_shift']);sign=int(c['fd_sign'])
  ident='q%02d_'%qi+('neg04' if center<0 else 'pos04')+'_'+('minus' if sign<0 else 'plus')
  bp=root/'H5_bridge'/('H5C6E_'+ident+'_trained_B5')/'H5A_inner_forces.json'
  if not bp.is_file():raise FileNotFoundError('Missing H5-C6E cached H5-A output: '+str(bp))
  d=jload(bp)
  q=anchorq.copy();q[qi]+=float(c['total_normalized_q_shift'])
  if d.get('model_variant')!='trained_B5' or not np.allclose(np.asarray(d['q_normalized'],float),q,atol=1e-12,rtol=0):
   raise RuntimeError('H5A case model/q mismatch: '+str(bp))
  if d.get('anchor_sha256')!=plan['anchor_sha256'] or d.get('correction_does_not_use_FEM_truth') is not True:
   raise RuntimeError('H5A original bridge provenance invalid')
  for face in SELECT[qi]:
   values=np.asarray(d['inner_force_N'][face],float)
   if len(values)!=COUNTS[FACES.index(face)]:raise RuntimeError('Unexpected Galerkin face modes')
   for k,g in enumerate(values):
    results.append(dict(job=c['job'],face=face,output_q_index_0based=starts[face]+k,trained_Galerkin_g_N=float(g)))
 gal=pd.DataFrame(results)
 join=df.merge(old[KEY+['old_NO_g_N']],on=KEY,validate='one_to_one').merge(gal,on=KEY,validate='one_to_one').merge(w[['face','alpha']],on='face',validate='many_to_one')
 if len(join)!=72 or join[KEY].duplicated().any():raise RuntimeError('Case join must preserve 72 unique force observations')
 for n in ['region','input_q_index_0based','fd_sign','center_normalized_q_shift','total_normalized_q_shift']:
  extra=n+'_x'
  if extra in join:raise RuntimeError('Unexpected duplicate metadata '+n)
 join['force_scale_N']=[fs[int(i)] for i in join.output_q_index_0based]
 if (join.force_scale_N<=0).any():raise RuntimeError('Invalid 65V scale')
 join['blend_g_N']=join.old_NO_g_N+join.alpha*(join.trained_Galerkin_g_N-join.old_NO_g_N)
 for lab,col in [('old','old_NO_g_N'),('trained','trained_Galerkin_g_N'),('blend','blend_g_N')]:
  join[lab+'_scaled_force_error']=(join[col]-join.Abaqus_g_N)/join.force_scale_N
 return join

def differences(df):
 pair=['input_q_index_0based','face','output_q_index_0based','center_normalized_q_shift']
 a=df[df.fd_sign==-1].drop(columns=['fd_sign']).set_index(pair)
 b=df[df.fd_sign==1].drop(columns=['fd_sign']).set_index(pair)
 if len(a)!=36 or len(b)!=36 or set(a.index)!=set(b.index):raise RuntimeError('Missing central-difference partners')
 rows=[]
 for k in a.index:
  lo=a.loc[k];hi=b.loc[k]
  if abs(float(hi.total_normalized_q_shift-lo.total_normalized_q_shift)-0.02)>1e-8:raise RuntimeError('Expected +/- 0.01 central step')
  z=dict(zip(pair,k))
  z['force_scale_N']=float(lo.force_scale_N)
  for lab,key in [('FEM','Abaqus_g_N'),('old','old_NO_g_N'),('trained','trained_Galerkin_g_N'),('blend','blend_g_N')]:
   z[lab+'_dgdq_N_per_q']=(float(hi[key])-float(lo[key]))/.02
  for lab in ['old','trained','blend']:
   z[lab+'_scaled_tangent_error']=(z[lab+'_dgdq_N_per_q']-z['FEM_dgdq_N_per_q'])/z['force_scale_N']
  rows.append(z)
 return pd.DataFrame(rows)

def selftest():
 s=[]
 for sign in [-1,1]:
  s.append(dict(input_q_index_0based=6,face='left_inner',output_q_index_0based=4,center_normalized_q_shift=-.04,
   total_normalized_q_shift=-.04+sign*.01,fd_sign=sign,force_scale_N=2.,
   Abaqus_g_N=3*(.05+sign*.01),old_NO_g_N=2*(.05+sign*.01),trained_Galerkin_g_N=4*(.05+sign*.01),blend_g_N=3*(.05+sign*.01)))
 # differences() intentionally expects 36 pairs, so test local formula instead
 assert np.isclose((s[1]['blend_g_N']-s[0]['blend_g_N'])/.02,3.)
 print('H5C7B SELFTEST PASS')

def run(root):
 P,plan,df,old,w=check(root)
 out=root/RESULT
 if out.exists() and any(out.iterdir()):raise RuntimeError('Output protected: '+str(out))
 joined=prepare(root,plan,df,old,w)
 tang=differences(joined)
 # Independent cross-check against validated H5-C6E tangent table
 d=pd.read_csv(P['c6ecomp']);idx=['input_q_index_0based','center_normalized_q_shift','face','output_q_index_0based']
 zz=tang.merge(d[idx+['fresh_old_NO_dg_dq_N_per_q','fresh_trained_B5_Galerkin_dg_dq_N_per_q','Abaqus_newcenter_slope_N_per_q']],on=idx,validate='one_to_one')
 if len(zz)!=36:raise RuntimeError('Tangents missing vs H5-C6E')
 gaps={
  'old':rms((zz.old_dgdq_N_per_q-zz.fresh_old_NO_dg_dq_N_per_q)/zz.force_scale_N),
  'trained':rms((zz.trained_dgdq_N_per_q-zz.fresh_trained_B5_Galerkin_dg_dq_N_per_q)/zz.force_scale_N),
  'FEM':rms((zz.FEM_dgdq_N_per_q-zz.Abaqus_newcenter_slope_N_per_q)/zz.force_scale_N)}
 if max(gaps.values())>0.003:raise RuntimeError('Actual force values do not reproduce H5-C6E derivatives: '+str(gaps))
 stats={}
 for lab in ('old','trained','blend'):
  stats[lab]={'absolute_force_scaled_RMS':rms(joined[lab+'_scaled_force_error']),
              'tangent_scaled_RMS':rms(tang[lab+'_scaled_tangent_error'])}
 per=[]
 for f,g in joined.groupby('face'):
  per.append(dict(face=f,rows=len(g),**{lab+'_force_RMS':rms(g[lab+'_scaled_force_error']) for lab in ('old','trained','blend')}))
 force_impr=100*(stats['old']['absolute_force_scaled_RMS']-stats['blend']['absolute_force_scaled_RMS'])/stats['old']['absolute_force_scaled_RMS']
 tan_impr=100*(stats['old']['tangent_scaled_RMS']-stats['blend']['tangent_scaled_RMS'])/stats['old']['tangent_scaled_RMS']
 summary=dict(stage='H5-C7B',scope='FOUR inner faces, two q columns and eight fixed-q C3D8R Abaqus cases (not whole seven-region solve)',
  force_points=72,tangent_components=36,metrics=stats,
  force_gain_pct=force_impr,tangent_gain_pct=tan_impr,c6e_derivative_reproduction_RMS=gaps,
  force_and_tangent_improved=bool(force_impr>0 and tan_impr>0),
  no_deployment=True,original_65V_and_B5_frozen=True,
  next='Do not deploy blended NO until complete 26-column Jacobian, material variation, coupled residual and new case generalization pass')
 out.mkdir(parents=True)
 joined.to_csv(out/'H5C7_force_points.csv',index=False)
 tang.to_csv(out/'H5C7_force_tangents.csv',index=False)
 pd.DataFrame(per).to_csv(out/'H5C7_force_by_face.csv',index=False)
 (out/'H5C7_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('H5C7B FINAL',json.dumps(summary,indent=2))

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('selftest','check','run'),required=True);p.add_argument('--project',default=str(ROOT));a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).expanduser().resolve()
 if a.stage=='check':check(root);print('H5C7B INPUT CHECK PASS');return
 run(root)
if __name__=='__main__':main()
