#!/usr/bin/env python3
"""Grouped conditional one-step benchmark; persistence, local ridge + POD ROM, DeepONet."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sklearn.utils.extmath import randomized_svd
from sklearn.linear_model import Ridge
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PF_CZM_04C10A0B_dataset_lock import digest,dump,fresh,table,zipreport,require

# Fixed physical sensors common to all resolutions; use current fields only.
def gridmap(xy,a,query):
 xs=np.unique(xy[:,0]);zs=np.unique(xy[:,1]);idx=np.lexsort((xy[:,0],xy[:,1]));require(len(xs)*len(zs)==len(xy),'Nonrectangular grid')
 require(np.allclose(xy[idx],np.array([(x,z) for z in zs for x in xs])),'Grid ordering')
 q=query[:,::-1].copy();q[:,0]=np.clip(q[:,0],zs[0],zs[-1]);q[:,1]=np.clip(q[:,1],xs[0],xs[-1]);v=a[:,idx,:].transpose(1,0,2).reshape(len(zs),len(xs),a.shape[0],a.shape[2]);return RegularGridInterpolator((zs,xs),v)(q).transpose(1,0,2)
def grid(nx,nz):return np.array([(x,z) for z in (np.arange(nz)+.5)*8/nz for x in (np.arange(nx)+.5)*24/nx])
SENS=grid(24,4);CANON=grid(144,4)
def load(root,rec):
 p=root/rec['path'];require(digest(p)==rec['sha256'],'Dataset hash mismatch '+str(p));
 with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in z.files}
 x=d['x'];y=d['y'];cur=d['current'];require(np.allclose(x[:,:,:3],cur),'Current mismatch');require(x.shape[:2]==y.shape[:2],'Shape mismatch');d.update(case=rec['case'],group=rec['group'],inc=y-cur,branch=np.concatenate([d['g'],gridmap(d['coords'],x,SENS).reshape(len(x),-1)],axis=1).astype('float32'),trunk=np.concatenate([x,np.broadcast_to(d['coords'],(*x.shape[:2],2))],axis=-1).astype('float32'));return d

def stats(arr):
 x=np.concatenate([v.reshape(-1,v.shape[-1]) for v in arr],axis=0).astype('float64');m=x.mean(0);s=x.std(0);s=np.where(s>1e-8*np.maximum(1,abs(m)),s,np.maximum(abs(m),1.));return m.astype('float32'),s.astype('float32')
def normalize(d,bm,bs,tm,ts):return ((d['branch']-bm)/bs,(d['trunk']-tm)/ts)
class DeepONet(nn.Module):
 def __init__(self,nb,nt,width=64,p=32):
  super().__init__();self.p=p;self.branch=nn.Sequential(nn.Linear(nb,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,3*p));self.trunk=nn.Sequential(nn.Linear(nt,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,3*p));self.bias=nn.Parameter(torch.zeros(3))
 def forward(self,b,x):
  v=self.branch(b).reshape(-1,3,self.p);w=self.trunk(x).reshape(x.shape[0],x.shape[1],3,self.p);return torch.einsum('bcp,bncp->bnc',v,w)/np.sqrt(self.p)+self.bias

def clip_state(d,inc):
 raw=d['current']+inc;v=raw.copy();v[:,:,:2]=np.clip(v[:,:,:2],0,1);v[:,:,0]=np.minimum(v[:,:,0],v[:,:,1]);v[:,:,2]=np.maximum(v[:,:,2],0);return raw,v

def metric(d,pred,model,fold,seed,seconds):
 raw,v=clip_state(d,pred);y=d['y'];cur=d['current'];inc=d['inc'];w=d['area']/d['area'].sum();active=np.abs(inc[:,:,1])>1e-4;den=np.sum(active*w[None,:]);e=v-y;dr=raw-cur;pr=v-cur;edge=d['edge_index'];rows=dict(fold=fold,case=d['case'],model=model,seed=seed,inference_seconds=seconds,raw_damage_irreversible_violation_fraction=float(np.mean(dr[:,:,:2]<-1e-7)),raw_damage_bounds_violation_fraction=float(np.mean((raw[:,:,:2]<0)|(raw[:,:,:2]>1))),raw_mean_gt_max_fraction=float(np.mean(raw[:,:,0]>raw[:,:,1])),active_Dmax_RMSE=float(np.sqrt(np.sum((pr[:,:,1]-inc[:,:,1])**2*active*w[None,:])/den)) if den else None,increment_Dmax_relative_L2=float(np.sqrt(np.sum((pr[:,:,1]-inc[:,:,1])**2*w)/max(np.sum(inc[:,:,1]**2*w),1e-30))),gradient_Dmax_RMSE=float(np.sqrt(np.mean((e[:,edge[0],1]-e[:,edge[1],1])**2/np.maximum(np.linalg.norm(d['coords'][edge[0]]-d['coords'][edge[1]],axis=1),1e-12)**2))))
 for j,name in enumerate(['Dmean','Dmax','Qhist']):
  rows[name+'_RMSE']=float(np.sqrt(np.mean(np.sum(e[:,:,j]**2*w,axis=1))));rows[name+'_raw_RMSE']=float(np.sqrt(np.mean(np.sum((raw[:,:,j]-y[:,:,j])**2*w,axis=1))))
 a=v[:,:,1]>=.1;b=y[:,:,1]>=.1;union=np.sum((a|b)*w);rows['damage_IoU']=float(np.sum((a&b)*w)/union) if union else None
 return rows,v

def runfold(train,val,test,fold,seed,epochs,steps,out,width=64,p=32):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);bm,bs=stats([d['branch'] for d in train]);tm,ts=stats([d['trunk'] for d in train]);scale=np.maximum(np.sqrt(np.mean(np.concatenate([d['inc'].reshape(-1,3)**2 for d in train]),axis=0)),1e-6).astype('float32')
 def norm(d):return normalize(d,bm,bs,tm,ts)
 # Local linear increment baseline + POD model of spatial residual, fitted only on training cases.
 t0=time.perf_counter();xx=[];yy=[]
 for d in train:
  b,x=norm(d);f=np.concatenate([x,np.broadcast_to(b[:,:10,None].transpose(0,2,1),(*x.shape[:2],10))],axis=-1);xx.append(f.reshape(-1,f.shape[-1]));yy.append(d['inc'].reshape(-1,3)/scale)
 ridge=Ridge(alpha=10.).fit(np.concatenate(xx),np.concatenate(yy));del xx,yy
 def local(d):
  b,x=norm(d);f=np.concatenate([x,np.broadcast_to(b[:,None,:10],(*x.shape[:2],10))],axis=-1);return ridge.predict(f.reshape(-1,f.shape[-1])).reshape(*x.shape[:2],3)*scale
 r=np.concatenate([gridmap(d['coords'],(d['inc']-local(d))/scale,CANON).reshape(len(d['inc']),-1) for d in train]);mu=r.mean(0);_,_,vt=randomized_svd(r-mu,n_components=min(24,len(r)-1,r.shape[1]),random_state=seed);coef=(r-mu)@vt.T;rb=Ridge(alpha=10.).fit(np.concatenate([norm(d)[0] for d in train]),coef)
 def rom(d):
  b,_=norm(d);res=(rb.predict(b)@vt+mu).reshape(len(b),len(CANON),3);return local(d)+gridmap(CANON,res,d['coords'])*scale
 romfit=time.perf_counter()-t0
 model=DeepONet(len(bm),len(tm),width,p);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5);data={d['case']:(torch.from_numpy(norm(d)[0]),torch.from_numpy(norm(d)[1]),torch.from_numpy(d['inc']/scale),torch.from_numpy((d['area']/d['area'].sum()).astype('float32'))) for d in train+val+test}
 def infer(d):
  b,x,_,_=data[d['case']];model.eval()
  with torch.no_grad():return np.concatenate([model(b[i:i+8],x[i:i+8]).numpy() for i in range(0,len(b),8)])*scale
 groups=sorted({d['group'] for d in train});by={g:[d for d in train if d['group']==g] for g in groups};best=None;history=[];start=time.perf_counter()
 for epoch in range(epochs):
  model.train();losses=[]
  for _ in range(steps):
   g=groups[rng.integers(len(groups))];ds=by[g];d=ds[rng.integers(len(ds))];b,x,y,w=data[d['case']];idx=rng.integers(len(b),size=4);pred=model(b[idx],x[idx]);loss=(((pred-y[idx])**2).mean(-1)*w).sum(-1).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
  score=float(np.mean([np.mean(np.sum(((infer(d)-d['inc'])/scale)**2*(d['area']/d['area'].sum())[None,:,None],axis=1)) for d in val]));history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score))
  if best is None or score<best[0]:best=(score,{k:v.detach().clone() for k,v in model.state_dict().items()},epoch+1)
 model.load_state_dict(best[1]);fit=time.perf_counter()-start;folder=out/'folds'/fold/f'seed{seed}';folder.mkdir(parents=True);table(folder/'training.csv',history);torch.save({'model':model.state_dict(),'bm':bm,'bs':bs,'tm':tm,'ts':ts,'scale':scale,'width':width,'p':p},folder/'deeponet.pt');np.savez_compressed(folder/'rom.npz',bm=bm,bs=bs,tm=tm,ts=ts,scale=scale,local_coef=ridge.coef_,local_intercept=ridge.intercept_,pod_mean=mu,pod_basis=vt,branch_coef=rb.coef_,branch_intercept=rb.intercept_)
 rows=[]
 for d in test:
  preds={}
  for name,fn in [('Persistence',lambda d:np.zeros_like(d['inc'])),('LocalRidge',local),('IncrementalPOD_ROM',rom),('DeepONet',infer)]:
   t=time.perf_counter();pred=fn(d);r,v=metric(d,pred,name,fold,seed,time.perf_counter()-t);r.update(train_seconds=fit if name=='DeepONet' else romfit if name in ('LocalRidge','IncrementalPOD_ROM') else 0,trainable_parameters=sum(p.numel() for p in model.parameters()) if name=='DeepONet' else None,best_epoch=best[2] if name=='DeepONet' else None);rows.append(r);preds[name]=v
  np.savez_compressed(folder/(d['case']+'_predictions.npz'),times=d['times'][1:],coords=d['coords'],truth=d['y'],current=d['current'],**preds)
  fig,ax=plt.subplots(1,2,figsize=(10,4));tt=d['times'][1:]*1000;ax[0].plot(tt,d['y'][:,:,1].max(1),label='Reference',color='k');ax[1].plot(tt,np.sqrt(np.mean(d['inc'][:,:,1]**2,axis=1)),label='Reference',color='k')
  for name,v in preds.items():ax[0].plot(tt,v[:,:,1].max(1),label=name);ax[1].plot(tt,np.sqrt(np.mean((v[:,:,1]-d['current'][:,:,1])**2,axis=1)),label=name)
  for a,title in zip(ax,['Peak Dmax','RMS incremental Dmax']):a.set(xlabel='Time (ms)',title=title);a.legend(fontsize=7);a.grid(alpha=.2)
  fig.tight_layout();fig.savefig(folder/(d['case']+'_histories.png'),dpi=150);plt.close(fig)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--study',choices=['pilot','standard'],default='pilot');ap.add_argument('--epochs',type=int);ap.add_argument('--steps',type=int);ap.add_argument('--threads',type=int,default=2);a=ap.parse_args();torch.set_num_threads(a.threads);j=json.loads((a.lock/'lock.json').read_text());require(j['conditional_training_ready'] and not j['autonomous_training_ready'],'Invalid dataset gate');fresh(a.out);(a.out/'plots').mkdir();data=[load(a.lock,r) for r in j['cases']];folds=j['folds'];seeds=[11] if a.study=='pilot' else [11,23,37];folds=[f for f in folds if f['test'] in ('BASE_resolution_family','POSTUR')] if a.study=='pilot' else folds;epochs=a.epochs or (12 if a.study=='pilot' else 40);steps=a.steps or (30 if a.study=='pilot' else 50);rows=[]
 for f in folds:
  tr=[d for d in data if d['group'] in f['train']];va=[d for d in data if d['group']==f['validation']];te=[d for d in data if d['group']==f['test']];require(tr and va and te and not(set(f['train'])&{f['test'],f['validation']}) and f['test']!=f['validation'],'Invalid split')
  for seed in seeds:
   print('Fold',f['test'],'seed',seed,flush=True);rows+=runfold(tr,va,te,f['test'],seed,epochs,steps,a.out);table(a.out/'metrics.csv',rows)
 require(bool(rows),'No folds executed');models=sorted({r['model'] for r in rows});agg=[]
 for m in models:
  rr=[r for r in rows if r['model']==m];fs=sorted({r['fold'] for r in rr});v={k:float(np.mean([np.mean([r[k] for r in rr if r['fold']==f and r[k] is not None]) for f in fs if any(r['fold']==f and r[k] is not None for r in rr)])) for k in ['Dmax_RMSE','active_Dmax_RMSE','increment_Dmax_relative_L2','Dmax_raw_RMSE','Qhist_RMSE']};agg.append(dict(model=m,**v))
 table(a.out/'aggregate.csv',agg);fig,ax=plt.subplots(1,2,figsize=(10,4));
 for b,k in zip(ax,['Dmax_RMSE','active_Dmax_RMSE']):b.bar(models,[r[k] for r in agg]);b.set_title(k);b.tick_params(axis='x',rotation=30)
 fig.tight_layout();fig.savefig(a.out/'plots'/'01_baseline_comparison.png',dpi=150);plt.close(fig);dump(a.out/'C10A1_summary.json',dict(stage='04C10A1',study=a.study,folds=folds,seeds=seeds,epochs=epochs,steps=steps,metrics=agg,lock_sha256=digest(a.lock/'lock.json'),scope='Conditional one-step conventional CZM only; current FEM fields supplied. No independent randomized physical generalization, no autonomous rollout. Commands excluded. ROM is new conditional incremental POD baseline, not prior exterior interface ROM.',graph_trained=False,physical_validation=False));zipreport(a.out,'PF_CZM_04C10A1_results.zip');print('BASELINE BENCHMARK COMPLETE')
if __name__=='__main__':main()
