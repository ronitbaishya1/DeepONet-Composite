#!/usr/bin/env python3
"""Controlled resolution/architecture ablation, validation only."""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from EC04A2B3B2B import decode,metrics,require,write

class Model(nn.Module):
    def __init__(self,d,kind,width=128,p=64):
        super().__init__(); self.kind=kind; self.n=int(round(((d-1)/6)**.5))
        if kind=='MLP':
            self.branch=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,153)); return
        n=self.n; w=32
        t=torch.linspace(0,1,n); xx,zz=torch.meshgrid(t,t,indexing='ij'); self.register_buffer('coords',torch.stack([xx,zz],0)[None])
        if kind=='CNN':
            self.encoder=nn.Sequential(nn.Conv2d(9,w,3,padding=1),nn.ReLU(),nn.Conv2d(w,w,3,padding=1),nn.ReLU(),nn.Conv2d(w,w,3,padding=1),nn.ReLU())
        else:
            self.lift=nn.Linear(9,w); self.messages=nn.ModuleList([nn.Sequential(nn.Linear(2*w+2,w),nn.ReLU(),nn.Linear(w,w)) for _ in range(3)]); self.updates=nn.ModuleList([nn.Sequential(nn.Linear(2*w,w),nn.ReLU(),nn.Linear(w,w)) for _ in range(3)])
            src=[];dst=[];edge=[]
            for i in range(n):
                for j in range(n):
                    for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
                        if 0<=i+di<n and 0<=j+dj<n:
                            dst.append(i*n+j);src.append((i+di)*n+j+dj);edge.append([di/(n-1),dj/(n-1)])
            self.register_buffer('src',torch.tensor(src));self.register_buffer('dst',torch.tensor(dst));self.register_buffer('edge',torch.tensor(edge,dtype=torch.float32));self.register_buffer('degree',torch.bincount(self.dst,minlength=n*n).float()[None,:,None])
        self.pool=nn.AdaptiveAvgPool2d((4,4));self.head=nn.Sequential(nn.Linear(w*16+1,128),nn.ReLU(),nn.Linear(128,153))
    def forward(self,x):
        if self.kind=='MLP':return self.branch(x)
        b=len(x);n=self.n;side=x[:,-1:];v=x[:,:-1].reshape(b,n,n,6).permute(0,3,1,2);v=torch.cat([v,self.coords.expand(b,-1,-1,-1),side[:,:,None,None].expand(-1,-1,n,n)],1)
        if self.kind=='CNN':h=self.encoder(v)
        else:
            h=self.lift(v.permute(0,2,3,1).reshape(b,n*n,9)).relu()
            for msg,upd in zip(self.messages,self.updates):
                m=msg(torch.cat([h[:,self.dst],h[:,self.src],self.edge[None].expand(b,-1,-1)],-1));a=torch.zeros_like(h).index_add(1,self.dst,m)/self.degree;h=h+upd(torch.cat([h,a],-1))
            h=h.reshape(b,n,n,-1).permute(0,3,1,2)
        return self.head(torch.cat([self.pool(h).flatten(1),side],1))

def main(a):
    torch.set_num_threads(a.threads)
    s=json.loads((a.dataset/'summary.json').read_text());require(s['numerical_pass'],'parent failed')
    if a.study=='standard':require(s['training_dataset_ready'],'expanded required')
    with np.load(a.dataset/'learning_targets.npz',allow_pickle=False) as d:
        mask=np.isin(d['split'],['train','validation']);split=d['split'][mask];ids=d['realization'][mask];side=d['side'][mask];X=d['features'][mask];Y=d['log_targets'][mask];bases=np.stack([d['basis0'],d['basis1']])
    tr=split=='train';va=split=='validation';require(tr.any() and va.any() and not set(ids[tr])&set(ids[va]),'split invalid')
    require(X.shape[1:]==(33,33,6),'unexpected features'); truth=decode(Y[va],'log');ym=Y[tr].mean(0);ys=Y[tr].std(0);ys=np.where(ys>1e-10,ys,1);Z=torch.tensor((Y[tr]-ym)/ys,dtype=torch.float32)
    out=a.out;require(not out.exists() or not any(out.iterdir()),'protected nonempty output');(out/'models').mkdir(parents=True);(out/'plots').mkdir();rows=[];agg=[];hist=[]
    for stride in [4,1]:
        x=X[:,::stride,::stride,:];mu=x[tr].mean((0,1,2));sd=x[tr].std((0,1,2));sd=np.where(sd>1e-12,sd,1);x=np.column_stack((((x-mu)/sd).reshape(len(x),-1),2*side-1));xt=torch.tensor(x[tr],dtype=torch.float32);xv=torch.tensor(x[va],dtype=torch.float32)
        for kind in (['MLP','CNN','GNN'] if stride==4 else ['CNN','GNN']):
            name=f'{kind}-{33 if stride==1 else 9}'
            for seed in ([42] if a.study=='check' else [42,43,44]):
                torch.manual_seed(seed);model=Model(x.shape[1],kind);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);rng=torch.Generator().manual_seed(seed);best=None;start=time.perf_counter();epochs=5 if a.study=='check' else a.epochs
                for ep in range(1,epochs+1):
                    model.train();losses=[]
                    for idx in torch.randperm(len(xt),generator=rng).split(16 if kind=='GNN' and stride==1 else 64):
                        opt.zero_grad();loss=(model(xt[idx])-Z[idx]).square().mean();loss.backward();opt.step();losses.append((float(loss.detach()),len(idx)))
                    if ep==1 or ep%5==0 or ep==epochs:
                        model.eval()
                        with torch.no_grad():p=decode(torch.cat([model(v) for v in xv.split(16)]).numpy()*ys+ym,'log')
                        rr=[dict(realization=str(r),side=int(si),family=str(r).rsplit('_',1)[0],**metrics(pp,tt,bases[si])) for r,si,pp,tt in zip(ids[va],side[va],p,truth)]
                        score=float(np.mean([r['worst_energy'] for r in rr]));hist.append(dict(model=name,seed=seed,epoch=ep,train_loss=sum(v*n for v,n in losses)/len(xt),validation_score=score))
                        if best is None or score<best[0]:best=(score,ep,{k:v.detach().clone() for k,v in model.state_dict().items()},rr)
                fit=time.perf_counter()-start;score,ep,state,rr=best;model.load_state_dict(state);model.eval()
                with torch.no_grad():
                    model(xv[:16]);start=time.perf_counter()
                    for _ in range(10):decode(torch.cat([model(v) for v in xv.split(16)]).numpy()*ys+ym,'log')
                    infer=(time.perf_counter()-start)/(10*len(xv))
                torch.save(dict(state=state,kind=kind,input_dim=x.shape[1],stride=stride,feature_mean=mu,feature_std=sd,target_mean=ym,target_std=ys,bases=bases),out/'models'/f'{name}_{seed}.pt')
                rows.extend(dict(model=name,seed=seed,**r) for r in rr);agg.append(dict(model=name,seed=seed,best_epoch=ep,parameters=sum(p.numel() for p in model.parameters()),fit_seconds=fit,inference_seconds_per_operator=infer,**{k:float(np.mean([r[k] for r in rr])) for k in ['stiffness','reaction','displacement','energy','worst_energy']},max_worst_energy=max(r['worst_energy'] for r in rr),max_symmetry=max(r['symmetry'] for r in rr),max_rigid=max(r['rigid'] for r in rr),min_eigenvalue=min(r['min_eigenvalue'] for r in rr)));print(name,seed,score,flush=True)
    write(out/'validation.csv',rows);write(out/'runs.csv',agg);write(out/'history.csv',hist)
    keys=['stiffness','reaction','displacement','energy','worst_energy','inference_seconds_per_operator'];summaryrows=[];family=[]
    for name in sorted(set(r['model'] for r in agg)):
        q=[r for r in agg if r['model']==name];summaryrows.append(dict(model=name,seeds=len(q),parameters=q[0]['parameters'],**{k:float(np.mean([r[k] for r in q])) for k in keys},worst_energy_seed_std=float(np.std([r['worst_energy'] for r in q])),max_worst_energy=max(r['max_worst_energy'] for r in q)))
        for f in sorted(set(r['family'] for r in rows)):
            q=[r for r in rows if r['model']==name and r['family']==f];family.append(dict(model=name,family=f,count=len(q),**{k:float(np.mean([r[k] for r in q])) for k in keys[:5]}))
    write(out/'aggregate.csv',summaryrows);write(out/'family.csv',family)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for k in keys:
        fig,ax=plt.subplots(figsize=(8,4));ax.bar([r['model'] for r in summaryrows],[r[k]*(1000 if k==keys[-1] else 100) for r in summaryrows]);ax.set_ylabel(k+(' (ms)' if k==keys[-1] else ' (%)'));fig.tight_layout();fig.savefig(out/'plots'/f'{k}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for name in sorted(set(r['model'] for r in hist)):
        q=[r for r in hist if r['model']==name and r['seed']==42];ax.plot([r['epoch'] for r in q],[100*r['validation_score'] for r in q],label=name)
    ax.set(xlabel='Epoch',ylabel='Mean worst energy error (%)');ax.legend();fig.tight_layout();fig.savefig(out/'plots'/'convergence.png',dpi=150);plt.close(fig)
    passed=all(all(np.isfinite(r[k]) for k in ['stiffness','reaction','displacement','energy','worst_energy','min_eigenvalue']) and r['min_eigenvalue']>0 and r['max_symmetry']<1e-8 and r['max_rigid']<1e-8 for r in agg);summary=dict(stage='EC04A2B3B2C2',study=a.study,models=5,runs=len(agg),training_operators=int(tr.sum()),validation_operators=int(va.sum()),best_model=min(summaryrows,key=lambda r:r['worst_energy'])['model'],numerical_pass=passed,test_evaluated=False,calibration_evaluated=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));
    with zipfile.ZipFile(out/'EC04A2B3B2C2_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ['.csv','.json','.png']:z.write(p,p.relative_to(out))
    print(json.dumps(summary,indent=2));require(passed,'mechanical audit failed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','standard'],required=True);p.add_argument('--epochs',type=int,default=200);p.add_argument('--threads',type=int,default=4);main(p.parse_args())
