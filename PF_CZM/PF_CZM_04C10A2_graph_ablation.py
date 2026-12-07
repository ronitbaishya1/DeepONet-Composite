#!/usr/bin/env python3
"""Conditional graph/CNN/pointwise architecture ablation; original C10A1 folds and features."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C10A1_baselines as B
from PF_CZM_04C10A0B_dataset_lock import digest,dump,fresh,table,zipreport,require

MODES=('PointMatched','CNN_DeepONet','Graph_DeepONet','ShuffledGraph_DeepONet')
def graph_arrays(d,mode,seed):
 xy=d['coords'];n=len(xy);e=d['edge_index'].T;w=d['edge_weight'];pairs={}
 for (i,j),v in zip(e,w):
  i,j=sorted((int(i),int(j)));require(i!=j,'Self edge in source');key=(i,j)
  if key in pairs:require(np.isclose(pairs[key],v),'Asymmetric weights')
  pairs[key]=float(v)
 if mode=='CNN_DeepONet':
  # Uniform 3x3 grid stencil (including diagonals), excluding center, masked boundary.
  xs=np.unique(xy[:,0]);zs=np.unique(xy[:,1]);loc={(int(np.searchsorted(xs,x)),int(np.searchsorted(zs,z))):i for i,(x,z) in enumerate(xy)};require(len(loc)==len(xs)*len(zs),'Nonrectangular grid');pairs={}
  offsets=[(di,dj) for di in (-1,0,1) for dj in (-1,0,1) if (di,dj)!=(0,0)];idx=np.zeros((n,8),np.int64);wei=np.zeros((n,8),np.float32)
  for (i,j),a in loc.items():
   for k,(di,dj) in enumerate(offsets):
    if (i+di,j+dj) in loc:idx[a,k]=loc[i+di,j+dj];wei[a,k]=1.
  deg=wei.sum(1);require(np.all(deg>0),'Isolated grid node');return torch.from_numpy(idx),torch.from_numpy(wei),dict(edges=int(deg.sum()/2),degree_min=int(deg.min()),degree_max=int(deg.max()),original_edge_overlap=None)
 if mode=='ShuffledGraph_DeepONet':
  # Degree-preserving double-edge swaps; preserve edge-weight multiset, not geometry.
  rng=np.random.default_rng(seed);edges=list(sorted(pairs));weights=np.array([pairs[k] for k in edges]);ss=set(edges);swaps=0
  for _ in range(30*len(edges)):
   i,j=rng.integers(len(edges),size=2)
   if i==j:continue
   a,b=edges[i];c,f=edges[j]
   if rng.integers(2):c,f=f,c
   if len({a,b,c,f})<4:continue
   x=tuple(sorted((a,f)));y=tuple(sorted((c,b)))
   if x in ss or y in ss:continue
   ss.remove(edges[i]);ss.remove(edges[j]);ss.update((x,y));edges[i]=x;edges[j]=y;swaps+=1
  require(swaps>0,'No shuffle swaps');rng.shuffle(weights);new=dict(zip(edges,weights));overlap=len(set(new)&set(pairs))/len(pairs);require(overlap<.5,'Shuffle failed to change topology');pairs=new
 else:overlap=1.
 adj=[[] for _ in range(n)]
 for (i,j),v in pairs.items():adj[i].append((j,v));adj[j].append((i,v))
 require(all(adj),'Isolated node');k=max(map(len,adj));idx=np.zeros((n,k),np.int64);wei=np.zeros((n,k),np.float32)
 for i,row in enumerate(adj):
  row=sorted(row);idx[i,:len(row)]=[j for j,w in row];wei[i,:len(row)]=[w for j,w in row];wei[i]/=wei[i].sum()
 return torch.from_numpy(idx),torch.from_numpy(wei),dict(edges=len(pairs),degree_min=min(map(len,adj)),degree_max=k,original_edge_overlap=overlap)

class Block(nn.Module):
 def __init__(self,w,mode):
  super().__init__();self.transform=nn.Linear(w,w);self.mix=nn.Linear(2*w,w);self.logits=nn.Parameter(torch.zeros(8)) if mode=='CNN_DeepONet' else None
 def forward(self,h,idx,weights,point):
  v=torch.tanh(self.transform(h))
  if not point:
   if self.logits is not None:
    weights=weights*torch.softmax(self.logits,dim=0)[None,:];weights=weights/weights.sum(1,keepdim=True)
   v=(v[:,idx,:]*weights[None,:,:,None]).sum(2)
  return h+torch.tanh(self.mix(torch.cat([h,v],-1)))
class Extended(nn.Module):
 def __init__(self,nb,nt,mode,width=64,p=32):
  super().__init__();self.mode=mode;self.p=p;self.branch=nn.Sequential(nn.Linear(nb,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,3*p));self.start=nn.Sequential(nn.Linear(nt,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh());self.blocks=nn.ModuleList([Block(width,mode),Block(width,mode)]);self.end=nn.Linear(width,3*p);self.bias=nn.Parameter(torch.zeros(3))
 def forward(self,b,x,idx,weights):
  h=self.start(x)
  for block in self.blocks:h=block(h,idx,weights,self.mode=='PointMatched')
  v=self.branch(b).reshape(-1,3,self.p);w=self.end(h).reshape(x.shape[0],x.shape[1],3,self.p);return torch.einsum('bcp,bncp->bnc',v,w)/np.sqrt(self.p)+self.bias

def train_one(mode,train,val,test,seed,epochs,steps,folder,bm,bs,tm,ts,scale):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Extended(len(bm),len(tm),mode);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5);data={};top=[]
 for d in train+val+test:
  b,x=B.normalize(d,bm,bs,tm,ts);idx,w,info=graph_arrays(d,mode,seed) if mode!='PointMatched' else (None,None,dict(edges=0,degree_min=0,degree_max=0,original_edge_overlap=None));top.append(dict(case=d['case'],**info));data[d['case']]=(torch.from_numpy(b),torch.from_numpy(x),torch.from_numpy(d['inc']/scale),torch.from_numpy((d['area']/d['area'].sum()).astype('float32')),idx,w)
 def infer(d):
  b,x,_,_,idx,w=data[d['case']];model.eval()
  with torch.no_grad():return np.concatenate([model(b[i:i+8],x[i:i+8],idx,w).numpy() for i in range(0,len(b),8)])*scale
 groups=sorted({d['group'] for d in train});by={g:[d for d in train if d['group']==g] for g in groups};best=None;history=[];start=time.perf_counter()
 for epoch in range(epochs):
  model.train();losses=[]
  for _ in range(steps):
   g=groups[rng.integers(len(groups))];ds=by[g];d=ds[rng.integers(len(ds))];b,x,y,w,idx,wei=data[d['case']];ix=rng.integers(len(b),size=4);pred=model(b[ix],x[ix],idx,wei);loss=(((pred-y[ix])**2).mean(-1)*w).sum(-1).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
  score=float(np.mean([np.mean(np.sum(((infer(d)-d['inc'])/scale)**2*(d['area']/d['area'].sum())[None,:,None],axis=1)) for d in val]));require(np.isfinite(score),'Nonfinite validation score');history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score))
  if best is None or score<best[0]:best=(score,{k:v.detach().clone() for k,v in model.state_dict().items()},epoch+1)
 model.load_state_dict(best[1]);fit=time.perf_counter()-start;folder.mkdir(parents=True);table(folder/'training.csv',history);table(folder/'topology.csv',top);torch.save(dict(model=model.state_dict(),bm=bm,bs=bs,tm=tm,ts=ts,scale=scale,mode=mode,width=64,p=32,seed=seed),folder/'model.pt');return model,infer,fit,best[2]

def main():
 p=argparse.ArgumentParser();p.add_argument('--lock',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['pilot','standard'],default='pilot');p.add_argument('--threads',type=int,default=2);a=p.parse_args();torch.set_num_threads(a.threads);j=json.loads((a.lock/'lock.json').read_text());s=json.loads((a.baseline/'C10A1_summary.json').read_text());require(s['study']==a.study and s['lock_sha256']==digest(a.lock/'lock.json') and j['conditional_training_ready'],'Baseline protocol/lock mismatch');fresh(a.out);(a.out/'plots').mkdir();data=[B.load(a.lock,r) for r in j['cases']];rows=[];folds=s['folds'];seeds=s['seeds'];epochs=s['epochs'];steps=s['steps'];require(all(f in j['folds'] for f in folds),'Fold mismatch')
 import csv
 prior={(r['fold'],r['case'],int(r['seed'])):r for r in csv.DictReader((a.baseline/'metrics.csv').open()) if r['model']=='DeepONet'}
 for f in folds:
  fold=f['test'];tr=[d for d in data if d['group'] in f['train']];va=[d for d in data if d['group']==f['validation']];te=[d for d in data if d['group']==fold];require(tr and va and te,'Empty split')
  for seed in seeds:
   basepath=a.baseline/'folds'/fold/f'seed{seed}'/'deeponet.pt';ck=torch.load(basepath,map_location='cpu',weights_only=False);bm,bs,tm,ts,scale=[ck[k] for k in ('bm','bs','tm','ts','scale')];base=B.DeepONet(len(bm),len(tm),ck['width'],ck['p']);base.load_state_dict(ck['model']);base.eval()
   def original(d):
    b,x=B.normalize(d,bm,bs,tm,ts);b=torch.from_numpy(b);x=torch.from_numpy(x)
    with torch.no_grad():return np.concatenate([base(b[i:i+8],x[i:i+8]).numpy() for i in range(0,len(b),8)])*scale
   dest=a.out/'folds'/fold/f'seed{seed}';dest.mkdir(parents=True)
   for d in te:
    t=time.perf_counter();r,v=B.metric(d,original(d),'DeepONet_replay',fold,seed,time.perf_counter()-t);old=prior[(fold,d['case'],seed)];require(np.isclose(r['increment_Dmax_relative_L2'],float(old['increment_Dmax_relative_L2']),rtol=2e-5,atol=2e-6),'DeepONet replay discrepancy');r.update(train_seconds=float(old['train_seconds']),trainable_parameters=sum(p.numel() for p in base.parameters()),best_epoch=int(old['best_epoch']));rows.append(r);np.savez_compressed(dest/(d['case']+'_original.npz'),prediction=v,truth=d['y'])
   for mode in MODES:
    print(fold,seed,mode,flush=True);folder=dest/mode;model,infer,fit,best=train_one(mode,tr,va,te,seed,epochs,steps,folder,bm,bs,tm,ts,scale)
    for d in te:
     t=time.perf_counter();r,v=B.metric(d,infer(d),mode,fold,seed,time.perf_counter()-t);r.update(train_seconds=fit,trainable_parameters=sum(p.numel() for p in model.parameters()),best_epoch=best);rows.append(r);np.savez_compressed(folder/(d['case']+'_predictions.npz'),times=d['times'][1:],coords=d['coords'],prediction=v,truth=d['y'],current=d['current'])
    table(a.out/'metrics.csv',rows)
 names=['DeepONet_replay']+list(MODES);keys=['Dmax_RMSE','active_Dmax_RMSE','increment_Dmax_relative_L2','gradient_Dmax_RMSE','damage_IoU','Qhist_RMSE','Dmax_raw_RMSE','raw_damage_irreversible_violation_fraction','raw_damage_bounds_violation_fraction','raw_mean_gt_max_fraction','inference_seconds','train_seconds'];agg=[];paired=[]
 for name in names:
  rr=[r for r in rows if r['model']==name];agg.append(dict(model=name,trainable_parameters=rr[0]['trainable_parameters'],**{k:float(np.mean([np.mean([r[k] for r in rr if r['fold']==f['test'] and r[k] is not None]) for f in folds if any(r['fold']==f['test'] and r[k] is not None for r in rr)])) for k in keys}))
 for f in folds:
  for seed in seeds:
   for d in [d for d in data if d['group']==f['test']]:
    rr={r['model']:r for r in rows if r['fold']==f['test'] and r['seed']==seed and r['case']==d['case']}
    for name in MODES:
     paired.append(dict(fold=f['test'],seed=seed,case=d['case'],model=name,**{k+'_minus_original':rr[name][k]-rr['DeepONet_replay'][k] if rr[name][k] is not None and rr['DeepONet_replay'][k] is not None else None for k in keys[:7]}))
 direct=[]
 for f in folds:
  for seed in seeds:
   for d in [d for d in data if d['group']==f['test']]:
    rr={r['model']:r for r in rows if r['fold']==f['test'] and r['seed']==seed and r['case']==d['case']}
    for other in ('PointMatched','CNN_DeepONet','ShuffledGraph_DeepONet','DeepONet_replay'):
     direct.append(dict(fold=f['test'],seed=seed,case=d['case'],comparison='Graph minus '+other,**{k:rr['Graph_DeepONet'][k]-rr[other][k] if rr['Graph_DeepONet'][k] is not None and rr[other][k] is not None else None for k in keys[:7]}))
 table(a.out/'aggregate.csv',agg);table(a.out/'paired_deltas.csv',paired);table(a.out/'graph_direct_deltas.csv',direct);fig,ax=plt.subplots(1,3,figsize=(14,4));
 for aa,k in zip(ax,keys[1:4]):aa.bar(names,[r[k] for r in agg]);aa.set_title(k);aa.tick_params(axis='x',rotation=55)
 fig.tight_layout();fig.savefig(a.out/'plots'/'01_ablation.png',dpi=160);plt.close(fig);fig,ax=plt.subplots(figsize=(10,4));fs=[f['test'] for f in folds];xx=np.arange(len(fs));
 for i,name in enumerate(names):ax.bar(xx+(i-2)*.16,[np.mean([r['increment_Dmax_relative_L2'] for r in rows if r['fold']==f and r['model']==name]) for f in fs],.16,label=name)
 ax.set_xticks(xx,fs,rotation=30);ax.set_ylabel('Incremental Dmax relative L2');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(a.out/'plots'/'02_fold_increment.png',dpi=160);plt.close(fig);dump(a.out/'C10A2_summary.json',dict(study=a.study,folds=folds,seeds=seeds,epochs=epochs,steps=steps,lock_sha256=s['lock_sha256'],aggregate=agg,scope='Conditional one-step, original features and training budgets; identical parameter counts for point and graph extensions; CNN has 16 additional learned stencil logits. CNN separable masked 3x3 learned positive stencil, graph geometric edge-weighted mean; shuffled degree-preserving topology and weight permutation. No physics constraints or independent random generalization.'));zipreport(a.out,'PF_CZM_04C10A2_results.zip')
if __name__=='__main__':main()
