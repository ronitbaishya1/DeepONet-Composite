#!/usr/bin/env python3
"""C10A2B / C10A3 / C10A4A conditional benchmark. No future FEM inputs.
A4A is a small causal fixed-lag history screen, not autonomous rollout or temporal invariance proof.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C10A1_baselines as B
import PF_CZM_04C10A2_graph_ablation as G
from PF_CZM_04C10A0B_dataset_lock import digest,dump,fresh,table,zipreport,require

KEYS=['Dmax_RMSE','active_Dmax_RMSE','increment_Dmax_relative_L2','gradient_Dmax_RMSE','damage_IoU','Qhist_RMSE','Dmax_raw_RMSE','raw_damage_irreversible_violation_fraction','raw_damage_bounds_violation_fraction','raw_mean_gt_max_fraction','raw_Q_decrease_fraction','inactive_increment_RMSE','inference_seconds','train_seconds']

def neighbors(d,mode,seed):
 if mode=='PointMatched':return None,None
 idx,w,_=G.graph_arrays(d,'Graph_DeepONet',seed)
 if mode=='Uniform':w=(w>0).float();w=w/w.sum(1,keepdim=True)
 if mode=='PermutedWeights':
  # Permute undirected raw weights before row normalization; exact adjacency retained.
  pairs={tuple(sorted(map(int,e))):float(v) for e,v in zip(d['edge_index'].T,d['edge_weight'])};edges=sorted(pairs);vals=np.array([pairs[e] for e in edges]);rng=np.random.default_rng(seed);rng.shuffle(vals);new=dict(zip(edges,vals));q=dict(d);q['edge_weight']=np.array([new[tuple(sorted(map(int,e)))] for e in d['edge_index'].T]);idx,w,_=G.graph_arrays(q,'Graph_DeepONet',seed)
 return idx,w

def hard(raw,cur):
 # Projection of increments, in physical units. Current states are admissible by dataset lock.
 mx=torch.minimum(torch.relu(raw[...,1]),torch.clamp(1-cur[...,1],min=0))
 mn=torch.minimum(torch.relu(raw[...,0]),torch.clamp(cur[...,1]+mx-cur[...,0],min=0))
 return torch.stack([mn,mx,torch.relu(raw[...,2])],-1)

def soft(raw,cur,scale):
 p=cur+raw
 return ((torch.relu(-raw)/scale)**2).mean(-1)+((torch.relu(p[...,:2]-1)/scale[:2])**2).mean(-1)+(torch.relu(p[...,0]-p[...,1])/scale[0])**2

def history_indices(t,ramp,slots=8):
 # Physical prefix only, lags in ramp-normalized time. Fixed lag grid, previous-sample hold.
 # No interpolation from later samples, no normalization by final observed trajectory length.
 t=np.asarray(t);query=t[:,None]-ramp*np.linspace(.5,0,slots)[None,:];valid=query>=t[0]-1e-12
 ix=np.searchsorted(t,query+1e-12,side='right')-1;ix=np.maximum(ix,0);ix=np.minimum(ix,np.arange(len(t))[:,None]);valid[:,-1]=True
 lag=(t[:,None]-t[ix])/ramp
 return ix.astype('int64'),valid,lag.astype('float32')

class MemoryNet(nn.Module):
 def __init__(self,nb,nt,mode,kind):
  super().__init__();self.core=G.Extended(nb,nt,mode);self.kind=kind;self.enc=nn.Linear(nt+1,64);self.query=nn.Linear(64,64);self.key=nn.Linear(64,64);self.value=nn.Linear(64,64);self.merge=nn.Linear(128,64)
 def forward(self,b,x,idx,w,hist,lag,mask):
  h=self.core.start(x);z=torch.tanh(self.enc(torch.cat([hist,lag[:,None,:,None].expand(*hist.shape[:-1],1)],-1)));q=self.query(h);k=self.key(z);v=self.value(z)
  logits=(q[:,:,None,:]*k).sum(-1)/8
  if self.kind=='Mean':logits=logits*0
  if self.kind=='CurrentOnly':
   # Same learned layers, all history replaced by current token, zero lag, only final token valid.
   mask=torch.zeros_like(mask);mask[:,-1]=True
  weights=torch.softmax(logits.masked_fill(~mask[:,None,:],-torch.inf),-1);mem=(weights[...,None]*v).sum(-2);h=h+torch.tanh(self.merge(torch.cat([h,mem],-1)))
  for block in self.core.blocks:h=block(h,idx,w,self.core.mode=='PointMatched')
  v=self.core.branch(b).reshape(-1,3,self.core.p);z=self.core.end(h).reshape(x.shape[0],x.shape[1],3,self.core.p);return torch.einsum('bcp,bncp->bnc',v,z)/np.sqrt(self.core.p)+self.core.bias

def tensors(d,ck,mode,seed):
 b,x=B.normalize(d,*[ck[k] for k in ('bm','bs','tm','ts')]);idx,w=neighbors(d,mode,seed);ix,valid,lag=history_indices(d['times'][:-1],float(d['g'][0,-1]));require(np.all(ix<=np.arange(len(ix))[:,None]),'Future index')
 return tuple(map(torch.from_numpy,(b,x,d['current'],d['inc'],(d['area']/d['area'].sum()).astype('float32'))))+(idx,w,torch.from_numpy(ix),torch.from_numpy(valid),torch.from_numpy(lag))

def forward(model,pack,ids,scale,constraint,memory=False):
 b,x,cur,y,area,idx,w,hi,hm,hl=pack
 if memory:
  # Frames indexed from the causal history. Shape batch x nodes x slots x features.
  hist=x[hi[ids]].transpose(1,2);pred=model(b[ids],x[ids],idx,w,hist,hl[ids],hm[ids])*scale
 else:pred=model(b[ids],x[ids],idx,w)*scale
 return hard(pred,cur[ids]) if constraint=='Hard' else pred

def infer(model,pack,scale,constraint,memory=False):
 model.eval()
 with torch.no_grad():return torch.cat([forward(model,pack,torch.arange(i,min(i+4,len(pack[0]))),scale,constraint,memory) for i in range(0,len(pack[0]),4)]).numpy()

def train(train,val,test,ck,mode,seed,epochs,steps,constraint,kind,folder):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);memory=kind is not None;coremode='PointMatched' if mode=='PointMatched' else 'Graph_DeepONet';model=MemoryNet(len(ck['bm']),len(ck['tm']),coremode,kind) if memory else G.Extended(len(ck['bm']),len(ck['tm']),coremode);scale=torch.as_tensor(ck['scale']);packs={d['case']:tensors(d,ck,mode,seed) for d in train+val+test};opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5);groups=sorted({d['group'] for d in train});by={g:[d for d in train if d['group']==g] for g in groups};best=None;hist=[];start=time.perf_counter()
 for epoch in range(epochs):
  model.train();losses=[]
  for _ in range(steps):
   g=groups[rng.integers(len(groups))];d=by[g][rng.integers(len(by[g]))];p=packs[d['case']];ids=torch.from_numpy(rng.integers(len(p[0]),size=4));pred=forward(model,p,ids,scale,constraint,memory);loss=((pred-p[3][ids])/scale).square().mean(-1)
   if constraint=='Soft':loss=loss+.1*soft(pred,p[2][ids],scale)
   loss=(loss*p[4]).sum(-1).mean();require(torch.isfinite(loss).item(),'Nonfinite loss');opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
  score=float(np.mean([np.mean(np.sum(((infer(model,packs[d['case']],scale,constraint,memory)-d['inc'])/ck['scale'])**2*(d['area']/d['area'].sum())[None,:,None],axis=1)) for d in val]));require(np.isfinite(score),'Nonfinite validation');hist.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_loss=score))
  if best is None or score<best[0]:best=(score,{k:v.detach().clone() for k,v in model.state_dict().items()},epoch+1)
 model.load_state_dict(best[1]);elapsed=time.perf_counter()-start;folder.mkdir(parents=True);table(folder/'training.csv',hist);torch.save(dict(model=model.state_dict(),mode=mode,constraint=constraint,memory_kind=kind,**{k:ck[k] for k in ('bm','bs','tm','ts','scale')}),folder/'model.pt')
 prefix_error=0.
 if memory:
  # Perturb future feature rows while retaining the current query and its entire prefix.
  model.eval()
  for d in test:
   p=packs[d['case']];i=len(p[0])//2;ids=torch.tensor([i]);pp=list(p);pp[0]=p[0].clone();pp[1]=p[1].clone();pp[0][i+1:]+=10;pp[1][i+1:]-=10
   with torch.no_grad():err=float((forward(model,p,ids,scale,constraint,True)-forward(model,tuple(pp),ids,scale,constraint,True)).abs().max());prefix_error=max(prefix_error,err)
   # Also truncate the full input to the same prefix. All time-indexed tensors sliced.
   trunc=tuple(v[:i+1] if k in (0,1,2,3,7,8,9) else v for k,v in enumerate(p))
   with torch.no_grad():err=float((forward(model,p,ids,scale,constraint,True)-forward(model,trunc,ids,scale,constraint,True)).abs().max());prefix_error=max(prefix_error,err)
  require(prefix_error<1e-7,'Prefix-consistency failed')
 return model,packs,elapsed,best[2],prefix_error

def measure(d,pred,name,fold,seed,seconds,fit,nparam,epoch,prefix):
 r,v=B.metric(d,pred,name,fold,seed,seconds);inactive=abs(d['inc'][...,1])<=1e-4;w=d['area']/d['area'].sum();den=np.sum(inactive*w);r.update(raw_Q_decrease_fraction=float(np.mean(pred[...,2]<-1e-7)),inactive_increment_RMSE=float(np.sqrt(np.sum((v[...,1]-d['current'][...,1]-d['inc'][...,1])**2*inactive*w)/den)) if den else None,train_seconds=fit,trainable_parameters=nparam,best_epoch=epoch,prefix_max_abs_error=prefix);return r,v

def phase_rows(d,v,name,fold,seed):
 # Retrospective proxy from separation norm changes, NOT verified actuator command or fracture phase labels.
 sep=np.sqrt(np.sum(d['x'][...,8:11]**2,axis=-1));w=d['area']/d['area'].sum();s=sep@w;ds=np.r_[0,np.diff(s)];tol=max(np.max(abs(ds))*1e-3,1e-12);pastmax=np.maximum.accumulate(s);lab=np.where(ds<-tol,'separation_decreasing',np.where(ds>tol,np.where(s<pastmax-tol,'increasing_below_past_peak','increasing_at_peak'),'near_stationary'));rows=[]
 for l in sorted(set(lab)):
  m=lab==l;inc=d['inc'][m,:,1];err=v[m,:,1]-d['current'][m,:,1]-inc;den=float(np.sum(inc**2*w));rows.append(dict(fold=fold,case=d['case'],seed=seed,model=name,phase_proxy=l,frames=int(m.sum()),increment_RMSE=float(np.sqrt(np.mean(np.sum(err**2*w,axis=1)))),increment_relative_L2=float(np.sqrt(np.sum(err**2*w)/den)) if den>1e-20 else None,reference_increment_norm=float(np.sqrt(den))))
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--lock',type=Path,required=True);p.add_argument('--graph',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['A2B','A3','A4A'],required=True);p.add_argument('--study',choices=['pilot','standard'],default='pilot');p.add_argument('--threads',type=int,default=2);p.add_argument('--epochs',type=int);p.add_argument('--steps',type=int);a=p.parse_args();torch.set_num_threads(a.threads);j=json.loads((a.lock/'lock.json').read_text());s=json.loads((a.graph/'C10A2_summary.json').read_text());require(j['conditional_training_ready'] and s['lock_sha256']==digest(a.lock/'lock.json'),'Lock mismatch');require(s['study']=='standard','Use original standard C10A2 checkpoints');fresh(a.out);(a.out/'plots').mkdir();data=[B.load(a.lock,r) for r in j['cases']];folds=s['folds'] if a.study=='standard' else [f for f in s['folds'] if f['test'] in ('POSTUR','SLOW')];seeds=s['seeds'] if a.study=='standard' else s['seeds'][:1];epochs=a.epochs or s['epochs'];steps=a.steps or s['steps'];rows=[];phases=[];prior={(r['fold'],r['case'],int(r['seed']),r['model']):r for r in csv.DictReader((a.graph/'metrics.csv').open())};require(folds and seeds,'No folds')
 for f in folds:
  fold=f['test'];tr=[d for d in data if d['group'] in f['train']];va=[d for d in data if d['group']==f['validation']];te=[d for d in data if d['group']==fold];require(tr and va and te and not set(f['train'])&{fold,f['validation']},'Split')
  for seed in seeds:
   dest=a.out/'folds'/fold/f'seed{seed}';dest.mkdir(parents=True);cks={}
   def record(d,pred,name,seconds,fit,np_,epoch,prefix=None):
    r,v=measure(d,pred,name,fold,seed,seconds,fit,np_,epoch,prefix);rows.append(r);phases.extend(phase_rows(d,v,name,fold,seed));np.savez_compressed(dest/(name+'_'+d['case']+'.npz'),times=d['times'][1:],prediction=v,raw_increment=pred,truth=d['y'],current=d['current']);return r,v
   for mode in ('PointMatched','Graph_DeepONet'):
    ck=torch.load(a.graph/'folds'/fold/f'seed{seed}'/mode/'model.pt',map_location='cpu',weights_only=False);cks[mode]=ck;model=G.Extended(len(ck['bm']),len(ck['tm']),mode);model.load_state_dict(ck['model']);scale=torch.as_tensor(ck['scale']);nparam=sum(p.numel() for p in model.parameters())
    for d in te:
     pack=tensors(d,ck,mode,seed);t=time.perf_counter();raw=infer(model,pack,scale,'None');old=prior[fold,d['case'],seed,mode];r,_=record(d,raw,mode+'_replay',time.perf_counter()-t,float(old['train_seconds']),nparam,int(old['best_epoch']));require(np.isclose(r['increment_Dmax_relative_L2'],float(old['increment_Dmax_relative_L2']),rtol=2e-5,atol=2e-6),'Checkpoint replay mismatch')
     if a.stage!='A2B':record(d,hard(torch.from_numpy(raw),pack[2]).numpy(),mode+'_Projected',0.,0.,nparam,int(old['best_epoch']))
   if a.stage=='A2B':spec=[('Uniform','None',None),('PermutedWeights','None',None)]
   elif a.stage=='A3':spec=[(m,c,None) for m in ('PointMatched','Graph_DeepONet') for c in ('Soft','Hard')]
   else:spec=[(m,'Hard',k) for m in ('PointMatched','Graph_DeepONet') for k in ('CurrentOnly','Mean','Attention')]
   for mode,c,kind in spec:
    name=mode+'_'+(kind or c);print(fold,seed,name,flush=True);ck=cks['PointMatched' if mode=='PointMatched' else 'Graph_DeepONet'];model,packs,fit,epoch,prefix=train(tr,va,te,ck,mode,seed,epochs,steps,c,kind,dest/name);scale=torch.as_tensor(ck['scale'])
    for d in te:
     t=time.perf_counter();pred=infer(model,packs[d['case']],scale,c,kind is not None);record(d,pred,name,time.perf_counter()-t,fit,sum(p.numel() for p in model.parameters()),epoch,prefix if kind else None)
   table(a.out/'metrics.csv',rows);table(a.out/'phase_diagnostics.csv',phases)
 names=sorted({r['model'] for r in rows});agg=[]
 for name in names:
  rr=[r for r in rows if r['model']==name];ag=dict(model=name,trainable_parameters=rr[0]['trainable_parameters'])
  for k in KEYS:
   vals=[[r[k] for r in rr if r['fold']==f['test'] and r[k] is not None] for f in folds];ag[k]=float(np.mean([np.mean(v) for v in vals if v])) if any(vals) else None
  agg.append(ag)
 table(a.out/'aggregate.csv',agg)
 paired=[]
 for r in rows:
  if r['model'].endswith('_replay'):continue
  ref='PointMatched_replay' if r['model'].startswith('PointMatched') else 'Graph_DeepONet_replay'
  old=next(q for q in rows if all(q[k]==r[k] for k in ('fold','case','seed')) and q['model']==ref)
  paired.append(dict(fold=r['fold'],case=r['case'],seed=r['seed'],model=r['model'],reference=ref,**{k+'_delta':r[k]-old[k] if r[k] is not None and old[k] is not None else None for k in KEYS[:12]}))
 table(a.out/'paired_deltas.csv',paired)
 fig,ax=plt.subplots(1,3,figsize=(14,5))
 for z,k in zip(ax,['increment_Dmax_relative_L2','active_Dmax_RMSE','inactive_increment_RMSE']):z.bar(names,[r[k] or 0 for r in agg]);z.set_title(k);z.tick_params(axis='x',rotation=75)
 fig.tight_layout();fig.savefig(a.out/'plots'/'01_comparison.png',dpi=160);plt.close(fig)
 for case in ('POSTUR','SLOW'):
  rr=[r for r in phases if r['case']==case];
  if not rr:continue
  labels=sorted({r['phase_proxy'] for r in rr});fig,ax=plt.subplots(figsize=(12,5));xx=np.arange(len(labels));width=.8/len(names)
  for i,name in enumerate(names):ax.bar(xx+(i-(len(names)-1)/2)*width,[np.mean([r['increment_RMSE'] for r in rr if r['model']==name and r['phase_proxy']==l]) for l in labels],width,label=name)
  ax.set_xticks(xx,labels,rotation=20);ax.set_ylabel('Increment RMSE');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(a.out/'plots'/f'02_{case}_phases.png',dpi=160);plt.close(fig)
 dump(a.out/f'C10{a.stage}_summary.json',dict(stage=a.stage,study=a.study,folds=folds,seeds=seeds,epochs=epochs,steps=steps,original_budget_match=epochs==s['epochs'] and steps==s['steps'],lock_sha256=s['lock_sha256'],graph_summary_sha256=digest(a.graph/'C10A2_summary.json'),aggregate=agg,scope='Conditional current FEM inputs. A2B fixed adjacency weight ablation; A3 soft penalties and hard projection with training; A4A fixed ramp-scaled causal past samples versus current-only same-size control; prefix test not resolution-invariance proof. Retrospective separation-change proxies, not actuator labels. No energy or autonomous validation.'))
 zipreport(a.out,f'PF_CZM_04C10{a.stage}_results.zip');print('COMPLETE',a.stage)
if __name__=='__main__':main()
