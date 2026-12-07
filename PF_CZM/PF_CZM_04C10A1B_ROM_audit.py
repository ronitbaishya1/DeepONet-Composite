#!/usr/bin/env python3
"""Fold-matched OOD audit and validation-selected conditional ROM alternatives."""
import argparse,json,time,csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C10A1_baselines as B
from PF_CZM_04C10A0B_dataset_lock import digest,dump,fresh,table,zipreport,require

def split(data,f):
 return ([d for d in data if d['group'] in f['train']],[d for d in data if d['group']==f['validation']],[d for d in data if d['group']==f['test']])
def features(d,variant):
 b=d['branch'].copy(); x=d['trunk'].copy(); ramp=d['g'][:,9]; require(np.all(ramp>0),'Invalid ramp')
 if variant=='phase':
  b[:,:2]/=ramp[:,None]; x[:,:,3:5]*=ramp[:,None,None]; s=b[:,10:].reshape(len(b),96,12);s[:,:,3:5]*=ramp[:,None,None]
 return b,x

def fit_model(tr,variant,clip,alpha,seed):
 feat=[features(d,variant) for d in tr]; bm,bs=B.stats([b for b,x in feat]);tm,ts=B.stats([x for b,x in feat]);
 def norm(d):
  b,x=features(d,variant); b=(b-bm)/bs;x=(x-tm)/ts
  if clip:b=np.clip(b,-clip,clip);x=np.clip(x,-clip,clip)
  return b,x
 def factor(d):return (d['g'][:,1]/d['g'][:,9])[:,None,None] if variant=='phase' else np.ones((len(d['inc']),1,1),np.float32)
 scale=np.maximum(np.sqrt(np.mean(np.concatenate([(d['inc']/factor(d)).reshape(-1,3)**2 for d in tr]),0)),1e-6)
 def local_input(d):
  b,x=norm(d);return np.concatenate([x,np.broadcast_to(b[:,None,:10],(*x.shape[:2],10))],axis=-1)
 f=[local_input(d) for d in tr]; y=[d['inc']/factor(d)/scale for d in tr];reg=Ridge(alpha=alpha).fit(np.concatenate([v.reshape(-1,v.shape[-1]) for v in f]),np.concatenate([v.reshape(-1,3) for v in y]));
 def local(d):
  v=local_input(d);return reg.predict(v.reshape(-1,v.shape[-1])).reshape(*v.shape[:2],3)
 r=np.concatenate([B.gridmap(d['coords'],v-local(d),B.CANON).reshape(len(v),-1) for d,v in zip(tr,y)]);mu=r.mean(0);_,_,vt=randomized_svd(r-mu,n_components=min(24,len(r)-1,r.shape[1]),random_state=seed);rb=Ridge(alpha=alpha).fit(np.concatenate([norm(d)[0] for d in tr]),(r-mu)@vt.T)
 def predict(d):
  b,_=norm(d);res=(rb.predict(b)@vt+mu).reshape(len(b),len(B.CANON),3);return (local(d)+B.gridmap(B.CANON,res,d['coords']))*scale*factor(d)
 return predict,dict(bm=bm,bs=bs,tm=tm,ts=ts,scale=scale,local_coef=reg.coef_,local_intercept=reg.intercept_,pod_mean=mu,pod_basis=vt,branch_coef=rb.coef_,branch_intercept=rb.intercept_,variant=variant,clip=clip,alpha=alpha)

def audit(d,ck,fold,seed):
 b,x=B.normalize(d,ck['bm'],ck['bs'],ck['tm'],ck['ts']); names=list(d['global_names']); tn=list(d['node_names'])+['x_mm','z_mm']; rows=[]
 def record(block,name,a,coeff):
  a=np.asarray(a);rows.append(dict(fold=fold,seed=seed,case=d['case'],block=block,feature=name,max_abs_z=float(np.max(abs(a))),rms_z=float(np.sqrt(np.mean(a*a))),fraction_abs_z_gt5=float(np.mean(abs(a)>5)),coefficient_contribution_Dmax_rms=float(np.sqrt(np.mean((a*coeff)**2)))))
 for i,n in enumerate(tn):record('local',n,x[:,:,i],ck['local_coef'][1,i]*ck['scale'][1])
 for i,n in enumerate(names):record('global',n,b[:,i],ck['local_coef'][1,len(tn)+i]*ck['scale'][1])
 # Exact decomposition on canonical POD Dmax field, before resampling. Group sensor features.
 W=ck['branch_coef'].T@ck['pod_basis'][:,1::3]*ck['scale'][1]
 for i,n in enumerate(names):
  v=b[:,i,None]*W[i]; rows.append(dict(fold=fold,seed=seed,case=d['case'],block='POD_global',feature=n,max_abs_z=float(abs(b[:,i]).max()),rms_z=float(np.sqrt(np.mean(b[:,i]**2))),fraction_abs_z_gt5=float(np.mean(abs(b[:,i])>5)),coefficient_contribution_Dmax_rms=float(np.sqrt(np.mean(v*v)))))
 for i,n in enumerate(tn[:12]):
  ix=np.arange(10+i,b.shape[1],12);v=b[:,ix]@W[ix];a=b[:,ix];rows.append(dict(fold=fold,seed=seed,case=d['case'],block='POD_sensor',feature=n,max_abs_z=float(abs(a).max()),rms_z=float(np.sqrt(np.mean(a*a))),fraction_abs_z_gt5=float(np.mean(abs(a)>5)),coefficient_contribution_Dmax_rms=float(np.sqrt(np.mean(v*v)))))
 return rows

def original(d,ck):
 b,x=B.normalize(d,ck['bm'],ck['bs'],ck['tm'],ck['ts']);f=np.concatenate([x,np.broadcast_to(b[:,None,:10],(*x.shape[:2],10))],-1);local=f@ck['local_coef'].T+ck['local_intercept'];r=((b@ck['branch_coef'].T+ck['branch_intercept'])@ck['pod_basis']+ck['pod_mean']).reshape(len(b),len(B.CANON),3);return (local+B.gridmap(B.CANON,r,d['coords']))*ck['scale']

def main():
 p=argparse.ArgumentParser();p.add_argument('--lock',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['pilot','standard'],default='pilot');a=p.parse_args();j=json.loads((a.lock/'lock.json').read_text());s=json.loads((a.baseline/'C10A1_summary.json').read_text());require(j['conditional_training_ready'] and digest(a.lock/'lock.json')==s['lock_sha256'],'Lock mismatch');require(s['study']=='standard','Use standard baseline');fresh(a.out);(a.out/'plots').mkdir();data=[B.load(a.lock,r) for r in j['cases']];rows=[];aud=[];sel=[]
 prior={(r['fold'],r['case'],int(r['seed'])):r for r in csv.DictReader((a.baseline/'metrics.csv').open()) if r['model']=='IncrementalPOD_ROM'};require(all(f in j['folds'] for f in s['folds']),'Baseline fold mismatch')
 folds=[f for f in j['folds'] if f['test'] in ('SLOW','BASE_resolution_family')] if a.study=='pilot' else j['folds'];seeds=[11] if a.study=='pilot' else s['seeds'];configs=[('raw',0,10.),('raw',5,10.),('raw',5,100.),('phase',5,10.),('phase',5,100.),('phase',5,1000.)]
 for f in folds:
  tr,va,te=split(data,f);fold=f['test']
  for seed in seeds:
   path=a.baseline/'folds'/fold/f'seed{seed}'/'rom.npz';require(path.exists(),'Missing original ROM '+str(path));ck=dict(np.load(path,allow_pickle=False));
   for d in te:
    aud+=audit(d,ck,fold,seed);r,_=B.metric(d,original(d,ck),'OriginalROM_replay',fold,seed,0.);require(np.isclose(r['increment_Dmax_relative_L2'],float(prior[(fold,d['case'],seed)]['increment_Dmax_relative_L2']),rtol=2e-5,atol=2e-6),'Original ROM replay mismatch');rows.append(r)
   best=None
   for variant,clip,alpha in configs:
    fn,params=fit_model(tr,variant,clip,alpha,seed); score=float(np.mean([np.sqrt(np.sum((fn(d)[:,:,1]-d['inc'][:,:,1])**2*(d['area']/d['area'].sum()))/max(np.sum(d['inc'][:,:,1]**2*(d['area']/d['area'].sum())),1e-30)) for d in va]));sel.append(dict(fold=fold,seed=seed,variant=variant,clip=clip,alpha=alpha,validation_raw_increment_relative_L2=score));
    if best is None or score<best[0]:best=(score,fn,params)
   _,fn,params=best; folder=a.out/'folds'/fold/f'seed{seed}';folder.mkdir(parents=True);np.savez_compressed(folder/'robust_rom.npz',**params);dump(folder/'selection.json',{k:params[k] for k in ('variant','clip','alpha')})
   for d in te:
    t=time.perf_counter();r,v=B.metric(d,fn(d),'ValidationSelectedROM',fold,seed,time.perf_counter()-t);rows.append(r);np.savez_compressed(folder/(d['case']+'_prediction.npz'),prediction=v,truth=d['y'])
   table(a.out/'metrics.csv',rows);table(a.out/'feature_contributions.csv',aud);table(a.out/'validation_candidates.csv',sel);print(fold,seed,'selected',params['variant'],params['clip'],params['alpha'],flush=True)
 agg=[]
 for name in sorted({r['model'] for r in rows}):
  rr=[r for r in rows if r['model']==name];agg.append(dict(model=name,**{k:float(np.mean([np.mean([r[k] for r in rr if r['fold']==f['test'] and r[k] is not None]) for f in folds])) for k in ('Dmax_RMSE','active_Dmax_RMSE','increment_Dmax_relative_L2','Dmax_raw_RMSE')}))
 table(a.out/'aggregate.csv',agg);slow=[r for r in aud if r['case']=='SLOW'];
 if slow:
  top=sorted(slow,key=lambda r:r['coefficient_contribution_Dmax_rms'],reverse=True)[:15];fig,ax=plt.subplots(figsize=(9,6));ax.barh(range(len(top)),[r['coefficient_contribution_Dmax_rms'] for r in top]);ax.set_yticks(range(len(top)),[r['block']+' '+r['feature']+' (seed '+str(r['seed'])+')' for r in top]);ax.invert_yaxis();ax.set_xlabel('RMS contribution to raw incremental Dmax');fig.tight_layout();fig.savefig(a.out/'plots'/'02_SLOW_contributions.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(10,4));fs=[f['test'] for f in folds];xx=np.arange(len(fs));
 for i,name in enumerate(sorted({r['model'] for r in rows})):
  for a1,k in zip(ax,('Dmax_raw_RMSE','increment_Dmax_relative_L2')):a1.bar(xx+(i-.5)*.35,[np.mean([r[k] for r in rows if r['fold']==f and r['model']==name]) for f in fs],.35,label=name);a1.set_title(k);a1.set_yscale('symlog',linthresh=.01);a1.set_xticks(xx,fs,rotation=35);a1.legend(fontsize=7)
 fig.tight_layout();fig.savefig(a.out/'plots'/'01_ROM_comparison.png',dpi=160);plt.close(fig);dump(a.out/'C10A1B_summary.json',dict(study=a.study,folds=folds,seeds=seeds,lock_sha256=s['lock_sha256'],scope='Conditional ROM robustness; validation selection only; retrospective folds, original graph comparison unchanged.',aggregate=agg));zipreport(a.out,'PF_CZM_04C10A1B_results.zip')
if __name__=='__main__':main()
