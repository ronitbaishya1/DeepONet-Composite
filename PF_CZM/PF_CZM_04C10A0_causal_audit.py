#!/usr/bin/env python3
"""Inspect real trajectory values, temporal alignment and graph geometry. No training/split approval."""
import argparse,csv,hashlib,json,re,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def csvout(p,rows):
 if rows:
  with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def inventory(p):
 if p.is_dir():return json.loads((p/'trajectory_inventory.json').read_text())
 with zipfile.ZipFile(p) as z:return json.loads(z.read('trajectory_inventory.json'))
def req(condition,msg):
 if not condition:raise ValueError(msg)
def compare(a,b):
 if a.shape!=b.shape:return None
 err=float(np.max(abs(a-b)));scale=max(float(np.max(abs(a))),float(np.max(abs(b))),1e-12)
 # Constant values cannot distinguish temporal offsets.
 return dict(max_abs=err,relative_max=err/scale,match=bool(err<=1e-11+1e-7*scale),informative=bool(np.ptp(b)>1e-11+1e-7*scale))
def names(z,k,n):
 a=z[k];req(a.shape==(n,) and a.dtype.kind in 'US','Invalid feature names '+k);v=[str(s) for s in a];req(len(set(v))==n,'Duplicate feature names '+k);return v
def audit(path,case,group):
 with np.load(path,allow_pickle=False) as z:
  t=z['times_s'];xy=z['coords_xz_mm'];N=len(xy);T=len(t);F=T-1
  x=z['input_node_features'];g=z['input_global_features'];y=z['target_node_state'];D=z['reference_D_ip'];Q=z['reference_Q_ip'];tr=z['reference_traction_ip'];sep=z['reference_separation_ip'];edge=z['edge_index'];area=z['area_mm2'];dt=z['delta_t_s'];cmd=z['known_next_commanded_U2_mm'];labels=z['node_labels']
  for key in z.files:
   v=z[key]
   if v.dtype.kind in 'fci':req(np.isfinite(v).all(),'Nonfinite '+key)
  req(t.ndim==1 and T>2 and np.all(np.diff(t)>0),'Invalid time axis');req(x.ndim==3 and x.shape[:2]==(F,N) and y.ndim==3 and y.shape[:2]==(F,N) and g.ndim==2 and g.shape[0]==F,'Invalid transition shapes')
  req(xy.shape==(N,2) and area.shape==(N,) and np.all(area>0) and labels.shape==(N,) and len(np.unique(labels))==N,'Invalid geometry')
  req(D.shape==Q.shape==(T,N,4) and tr.shape==sep.shape==(T,N,4,3),'Invalid IP reference shapes');req(np.min(D)>=-1e-8 and np.max(D)<=1+1e-8,'Damage outside bounds')
  req(dt.shape==cmd.shape==(F,) and np.allclose(dt,np.diff(t),rtol=1e-8,atol=1e-12),'Time step mismatch')
  req(edge.ndim==2 and edge.shape[0]==2 and edge.dtype.kind in 'iu' and np.min(edge)>=0 and np.max(edge)<N and np.all(edge[0]!=edge[1]),'Invalid graph index')
  E=edge.shape[1];pairs=np.sort(edge,axis=0).T;req(len(np.unique(pairs,axis=0))==E,'Duplicate undirected edges');dist=np.linalg.norm(xy[edge[1]]-xy[edge[0]],axis=1);req(np.all(dist>0) and z['edge_distance_mm'].shape==(E,) and np.allclose(dist,z['edge_distance_mm'],atol=1e-8),'Edge distance mismatch')
  disp=z['edge_displacement_mm'];delta=xy[edge[1]]-xy[edge[0]];req(disp.shape==(E,2) and (np.allclose(disp,delta,atol=1e-8) or np.allclose(disp,-delta,atol=1e-8)),'Edge displacement mismatch');req(z['edge_geometric_weight'].shape==(E,) and np.all(z['edge_geometric_weight']>0),'Invalid edge weight')
  xn=names(z,'input_feature_names',x.shape[-1]);gn=names(z,'global_feature_names',g.shape[-1]);yn=names(z,'target_names',y.shape[-1]);rows=[];matches=[]
  refs={}
  for k,v in [('D',D),('Q',Q)]:
   for method,fun in [('mean',np.mean),('max',np.max),('min',np.min)]:refs[k+'_'+method]=fun(v,axis=2)
   refs[k+'_history_max']=np.maximum.accumulate(v.max(axis=2),axis=0)
  for k,v in [('traction',tr),('separation',sep)]:
   for j in range(3):
    refs[f'{k}_{j+1}_mean']=v[...,j].mean(axis=2);refs[f'{k}_{j+1}_max']=v[...,j].max(axis=2)
   refs[k+'_norm_mean']=np.linalg.norm(v,axis=-1).mean(axis=2);refs[k+'_norm_max']=np.linalg.norm(v,axis=-1).max(axis=2)
  globalrefs={'time':t}
  for key in ['reference_hist_U2','reference_hist_RF2','reference_hist_ALLDMD']:
   h=z[key];req(h.ndim==2 and h.shape[1]==2 and np.all(np.diff(h[:,0])>0),'Invalid global history '+key)
   req(t[0]>=h[0,0]-1e-8 and t[-1]<=h[-1,0]+1e-8,'History does not cover frame times '+key)
   globalrefs[key]=np.interp(t,h[:,0],h[:,1])
  for key,v in refs.items():globalrefs[key+'_global_max']=v.max(axis=1);globalrefs[key+'_global_mean']=np.average(v,axis=1,weights=area)
  def inspect(role,nm,a,refset):
   current=[];future=[]
   for k,b in refset.items():
    for offset,bb in [('current',b[:-1]),('next',b[1:])]:
     r=compare(a,bb)
     if r and r['match']:
      matches.append(dict(case=case,role=role,feature=nm,reference=k,offset=offset,**r))
      if r['informative']:(current if offset=='current' else future).append(k)
   if role=='target':status='target_alignment_review'
   elif future and not current:status='future_match_review_or_exclude'
   elif current:status='current_reference_state_conditional_only'
   elif future:status='ambiguous_offset_review'
   else:status='unknown_provenance_review'
   if role=='global':
    c=compare(a,cmd);d=compare(a,dt)
    if c['match'] and c['informative']:status='matches_known_next_command_verify_exporter'
    elif d['match']:status='matches_time_step_verify_exporter'
   rows.append(dict(case=case,role=role,feature=nm,min=float(a.min()),max=float(a.max()),std=float(a.std()),current_matches=';'.join(current),next_matches=';'.join(future),status=status))
  for j,n in enumerate(xn):inspect('node',n,x[:,:,j],refs)
  for j,n in enumerate(gn):inspect('global',n,g[:,j],globalrefs)
  for j,n in enumerate(yn):inspect('target',n,y[:,:,j],refs)
  # Compare inputs directly with output channels, including lagged target, regardless of names.
  for i,n in enumerate(xn):
   for j,m in enumerate(yn):
    for off,aa,bb in [('same_transition',x[:,:,i],y[:,:,j]),('previous_target',x[1:,:,i],y[:-1,:,j])]:
     r=compare(aa,bb)
     if r['match']:matches.append(dict(case=case,role='node_to_target',feature=n,reference=m,offset=off,**r))
  info=dict(case=case,group=group,path=str(path),sha256=digest(path),nodes=N,frames=T,edges=E,transitions=F,area_mm2=float(area.sum()),min_D_increment=float(np.diff(D,axis=0).min()),max_D=float(D.max()),input_names=xn,global_names=gn,target_names=yn)
  return info,rows,matches,(t,D.max(axis=(1,2)))
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--preflight',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists() and any(a.out.iterdir()):raise RuntimeError('Protected nonempty output')
 inv=inventory(a.preflight);a.out.mkdir(parents=True,exist_ok=True);(a.out/'plots').mkdir();infos=[];features=[];matches=[];errors=[];curves={}
 for f in inv['files']:
  if not any(v['key']=='input_node_features' for v in f['arrays']):continue
  path=a.results/f['path'];case=f['case_hint'];group=f['group_hint']
  try:
   i,r,m,c=audit(path,case,group);i['path']=f['path'];infos.append(i);features+=r;matches+=m;curves[case]=c;print(case,'structural checks PASS',flush=True)
  except Exception as exc:errors.append(dict(path=f['path'],error=str(exc)));print('ERROR',f['path'],exc,flush=True)
 csvout(a.out/'feature_audit.csv',features);csvout(a.out/'alignment_matches.csv',matches);dump(a.out/'case_audit.json',infos)
 groups={}
 for i in infos:groups.setdefault(i['group'],[]).append(i['case'])
 known=sorted(g for g in groups if g is not None);hashgroups={}
 for i in infos:hashgroups.setdefault(i['sha256'],[]).append(i['case'])
 duplicates=[v for v in hashgroups.values() if len(v)>1]
 schemas_equal=bool(infos) and all(all(i[k]==infos[0][k] for k in ['input_names','global_names','target_names']) for i in infos)
 manifests=[]
 for rel in inv.get('manifest_paths',[]):
  path=a.results/rel
  if path.is_file():
   try:
    obj=json.loads(path.read_text());manifests.append(dict(path=rel,sha256=digest(path),top_keys=list(obj) if isinstance(obj,dict) else [],document=obj if path.stat().st_size<150000 else None))
   except Exception as exc:manifests.append(dict(path=rel,error=str(exc)))
 dump(a.out/'manifest_evidence.json',manifests)
 folds=[dict(test_group=g,test=groups[g],development_groups=[h for h in known if h!=g]) for g in known]
 dump(a.out/'provisional_folds.json',dict(groups=groups,outer_folds=folds,approved=False,notes=['BASE and Z8 grouped conservatively','Verify manifests and source export code before training','Inner validation must also be grouped; fit preprocessing on training only','Resolution transfer separate from independent test','Same information, parameter budgets, train/test groups and seeds for all models']))
 dump(a.out/'benchmark_contract.json',dict(tasks={'conditional_one_step':'Current FEM state may be given to every model; no true next-state inputs','autonomous_rollout':'Only initial state, material, geometry and known commands; predict or causally update all required state, never read later reference fields'},models=['Persistence','POD/ROM','Conventional DeepONet','Capacity-matched DeepONet','CNN-DeepONet','Graph-DeepONet','Degree-preserving shuffled-edge Graph-DeepONet','PI-DeepONet','PI-Graph-DeepONet'],metrics=['Per-trajectory area-weighted damage RMSE','Active-region and incremental error','Onset timing, damage area, IoU, gradient error','Irreversibility, energy and sensitivities when available','Runtime and parameter count'],training_ready=False))
 if curves:
  fig,ax=plt.subplots(figsize=(9,5))
  for case,(t,d) in curves.items():ax.plot(t*1000,d,label=case)
  ax.set(xlabel='Time (ms)',ylabel='Reference maximum IP damage');ax.legend(ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(a.out/'plots'/'01_reference_damage.png',dpi=160);plt.close(fig)
 if features:
  fig,ax=plt.subplots(figsize=(10,4));statuses=sorted({r['status'] for r in features});ax.bar(range(len(statuses)),[sum(r['status']==s for r in features) for s in statuses]);ax.set_xticks(range(len(statuses)),[s.replace('_','\n') for s in statuses],fontsize=8);ax.set(ylabel='Feature-case records',title='Conservative feature audit (not approval)');fig.tight_layout();fig.savefig(a.out/'plots'/'02_feature_status.png',dpi=160);plt.close(fig)
 dump(a.out/'C10A0_summary.json',dict(stage='04C10A0',cases=len(infos),groups=len(groups),errors=errors,schemas_equal=schemas_equal,duplicate_files=duplicates,feature_records=len(features),alignment_matches=len(matches),structural_checks_pass=bool(infos and not errors and schemas_equal and not duplicates),physical_independence_verified=False,causal_provenance_verified=False,training_ready=False,scope='Numerical alignment can detect matching signals, not prove causality. Inspect exporter and manifests; current FEM state is not automatically available during rollout.'))
 with zipfile.ZipFile(a.out/'PF_CZM_04C10A0_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(a.out.rglob('*')):
   if f.is_file() and f.suffix in ('.csv','.json','.png'):z.write(f,f.relative_to(a.out))
 if errors or not schemas_equal or duplicates:raise RuntimeError('Structural audit requires review; results ZIP saved')
if __name__=='__main__':main()
