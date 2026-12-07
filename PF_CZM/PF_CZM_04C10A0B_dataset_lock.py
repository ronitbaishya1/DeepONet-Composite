#!/usr/bin/env python3
"""Rebuild a restricted conditional dataset from verified current reference states.
No future solver state enters predictors. Commands excluded uniformly pending independent deck verification.
"""
import argparse, hashlib, json, csv, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False))
def require(ok,msg):
 if not ok:raise ValueError(msg)
def fresh(p):
 if p.exists() and any(p.iterdir()):raise RuntimeError('Protected nonempty output: '+str(p))
 p.mkdir(parents=True,exist_ok=True)
def table(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def zipreport(out,name):
 with zipfile.ZipFile(out/name,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.rglob('*')):
   if p.is_file() and p.suffix in ('.json','.csv','.png'):z.write(p,p.relative_to(out))
NAMES=['D_mean','D_max','Q_hist_max','D_mean_rate','D_max_rate','traction_33','traction_13','traction_23','separation_33','separation_13','separation_23','history_rate_valid']
GN=['time_s','commanded_U2_mm','Tn_MPa','Ts1_MPa','Ts2_MPa','GIc_N_per_mm','GIIc_N_per_mm','BK_eta','K_N_per_mm3','ramp_s']
TARGET=NAMES[:3]
CASES={'BASE','Z8','S80','S120','SLOW','PREUR','POSTUR','G75','G125'}
def settings(case):
 s={'S80':.8,'S120':1.2}.get(case,1.);g={'G75':.75,'G125':1.25}.get(case,1.);r={'PREUR':.021,'POSTUR':.039,'SLOW':.096}.get(case,.048)
 return np.array([20*s,8*s,8*s,.3*g,.8*g,1.6,162150.,r])
def close(a,b):return np.allclose(a,b,rtol=1e-7,atol=1e-10)
def build(path,case):
 with np.load(path,allow_pickle=False) as z:
  t=z['times_s'];xy=z['coords_xz_mm'];area=z['area_mm2'];edge=z['edge_index'];w=z['edge_geometric_weight'];D=z['reference_D_ip'];Q=z['reference_Q_ip'];tr=z['reference_traction_ip'];sep=z['reference_separation_ip'];old=z['input_node_features'];og=z['input_global_features'];oy=z['target_node_state'];cmd=z['known_next_commanded_U2_mm'];dt=np.diff(t);F=len(dt);N=len(xy)
  require(list(z['input_feature_names'])==NAMES and list(z['global_feature_names'])==GN and list(z['target_names'])==TARGET,'Schema changed')
  require(D.shape==Q.shape==(F+1,N,4) and tr.shape==sep.shape==(F+1,N,4,3),'Reference shape')
  require(old.shape==(F,N,12) and og.shape==(F,10) and oy.shape==(F,N,3),'Transition shape')
  require(np.all(dt>0) and close(dt,z['delta_t_s']) and close(og[:,0],t[:-1]),'Time mismatch')
  require(xy.shape==(N,2) and area.shape==(N,) and np.all(area>0) and close(area.sum(),192),'Geometry')
  require(edge.shape[0]==2 and edge.dtype.kind in 'iu' and edge.min()>=0 and edge.max()<N and w.shape==(edge.shape[1],) and np.all(w>0),'Edge schema')
  require(np.all(D>=-1e-8) and np.all(D<=1+1e-8) and np.min(np.diff(D,axis=0))>=-1e-7,'Damage bounds/history')
  for a in [t,xy,area,w,D,Q,tr,sep,old,og,oy,cmd]:require(np.isfinite(a).all(),'Nonfinite data')
  # Cumulative history computed from frames 0..n only, rather than trusting a saved derivative.
  state=np.stack([D.mean(2),D.max(2),np.maximum.accumulate(Q.max(2),axis=0)],axis=-1)
  require(close(old[:,:,:3],state[:-1]) and close(oy,state[1:]),'State/target contract mismatch')
  mech=np.concatenate([tr[:-1].mean(2),sep[:-1].mean(2)],axis=-1)
  require(close(old[:,:,5:11],mech),'Traction/separation component mismatch')
  rate=np.zeros((F,N,2));rate[1:]=np.diff(state[:-1,:,:2],axis=0)/dt[:-1,None,None]
  valid=np.ones((F,N,1));valid[0]=0
  x=np.concatenate([state[:-1],rate,mech,valid],axis=-1)
  material=settings(case);require(close(og[:,2:],np.broadcast_to(material,(F,8))),'Unexpected material or ramp settings')
  # Time, timestep, checked design constants. Deliberately exclude archived command channels.
  g=np.column_stack([t[:-1],dt,np.broadcast_to(material,(F,8))]);gn=['time_s','delta_t_s']+GN[2:]
  require(cmd.shape==(F,) and close(cmd[:-1],og[1:,1]),'Stored command shift mismatch')
  ramp=material[-1]; u=np.clip(t/ramp,0,1); smooth=-.08*u**3*(10-15*u+6*u*u)
  cmd_error=float(np.max(abs(np.r_[og[:,1],cmd[-1]]-smooth))) if case not in ('PREUR','POSTUR') else None
  # A match to a smooth ramp is not proof of deck provenance; commands are excluded across every case.
  result=dict(x=x.astype('float32'),g=g.astype('float32'),y=state[1:].astype('float32'),current=state[:-1].astype('float32'),coords=xy,area=area,edge_index=edge,edge_weight=w,times=t,node_names=np.array(NAMES),global_names=np.array(gn),target_names=np.array(TARGET))
  info=dict(case=case,frames=F+1,nodes=N,rate_mean_max_abs_difference=float(np.max(abs(rate[:,:,0]-old[:,:,3]))),rate_max_max_abs_difference=float(np.max(abs(rate[:,:,1]-old[:,:,4]))),valid_mask_mismatch=int(np.sum(valid[:,:,0]!=old[:,:,11])),command_shift_pass=True,smooth_ramp_command_max_error_mm=cmd_error,command_included=False)
  return result,info

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 s=json.loads((a.audit/'C10A0_summary.json').read_text());require(s['structural_checks_pass'],'C10A0 structural gate failed');records=json.loads((a.audit/'case_audit.json').read_text());require({r['case'] for r in records}==CASES and len(records)==9,'Expected nine audited cases');fresh(a.out);(a.out/'data').mkdir();(a.out/'plots').mkdir();rows=[];locked=[]
 for r in records:
  name=r['case'];path=a.results/r['path'];require(digest(path)==r['sha256'],'Source hash mismatch: '+str(path));group='BASE_resolution_family' if name in ('BASE','Z8') else name;require(group==r['group'],'Group mismatch')
  data,info=build(path,name);dest=a.out/'data'/f'{name}.npz';np.savez_compressed(dest,**data);rows.append(info);locked.append(dict(case=name,group=group,path=str(dest.relative_to(a.out)),sha256=digest(dest),source_sha256=r['sha256']));print(name,'PASS',flush=True)
 groups=sorted({r['group'] for r in locked});folds=[]
 for i,test in enumerate(groups):
  val=groups[(i+1)%len(groups)];folds.append(dict(test=test,validation=val,train=[g for g in groups if g not in (test,val)]))
 table(a.out/'reconstruction.csv',rows);dump(a.out/'lock.json',dict(stage='04C10A0B',conditional_training_ready=True,autonomous_training_ready=False,physical_independence_verified=False,scope='Reconstructed current-state inputs only; no archived command channels, future references, or measured global force. Preliminary grouped K11 benchmark.',cases=locked,folds=folds,source_audit_sha256=digest(a.audit/'case_audit.json'),features=NAMES,global_features=['time_s','delta_t_s']+GN[2:],targets=TARGET))
 fig,ax=plt.subplots(figsize=(9,4));x=np.arange(len(rows));ax.bar(x-.18,[r['rate_mean_max_abs_difference'] for r in rows],.36,label='Mean D rate');ax.bar(x+.18,[r['rate_max_max_abs_difference'] for r in rows],.36,label='Max D rate');ax.set_xticks(x,[r['case'] for r in rows],rotation=25);ax.set_ylabel('Maximum archived vs causal rate difference (1/s)');ax.legend();fig.tight_layout();fig.savefig(a.out/'plots'/'01_rates.png',dpi=150);plt.close(fig)
 dump(a.out/'C10A0B_summary.json',dict(cases=len(locked),groups=len(groups),conditional_training_ready=True,autonomous_training_ready=False,commands_excluded=True,case_hashes_verified=True,physical_independence_verified=False,notes=['All derivative inputs rebuilt from backward differences.','Reference arrays used only for current states and next-state labels.','Command shift and simple ramp diagnostics are not independent deck verification.','Do not use test groups for selection.']))
 zipreport(a.out,'PF_CZM_04C10A0B_results.zip');print('RESTRICTED CONDITIONAL DATASET LOCK PASS')
if __name__=='__main__':main()
