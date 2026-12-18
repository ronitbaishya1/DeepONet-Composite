import argparse, pathlib, zipfile, io, json, hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--out',required=True);p.add_argument('--study',choices=['check','standard'],default='standard');args=p.parse_args()
path=pathlib.Path(args.previous);path=path/'EC04A2B3A1A_results.zip' if path.is_dir() else path
out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):raise RuntimeError('Output not empty')
torch.set_num_threads(1)
with zipfile.ZipFile(path) as z:
 summary=json.loads(z.read('EC04A2B3A1A_summary.json')); assert summary['randomized_fidelity_gate'] and summary['numerical_pass']
 manifest={m['realization']:m['split'] for m in json.loads(z.read('manifest.json'))}; rows=[]
 for name in sorted(z.namelist()):
  if not name.endswith('.npz'):continue
  rid,side,n,_,_=pathlib.Path(name).stem.rsplit('_',4);a=dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False)); rows.append((rid,int(side),int(n),manifest[rid],a))
assert len(rows)==240 and len(manifest)==100
# Use fixed basis per side, never sample-dependent coordinate choices.
Q=np.stack([next(r[4]['Q'] for r in rows if r[1]==s) for s in [0,1]])
for rid,s,n,split,a in rows:
 assert np.linalg.norm(Q[s].T@a['rigid'])/np.linalg.norm(a['rigid'])<1e-10
 assert np.isfinite(a['K_c']).all()
X=np.stack([np.r_[a['C_over_ref'][::4,::4][:,:,[0,0,0,1,1,2],[0,1,2,1,2,2]].ravel(),s] for _,s,_,_,a in rows]); K=np.stack([r[4]['K_c'] for r in rows]); qs=Q[[r[1] for r in rows]]
train=np.array([i for i,r in enumerate(rows) if r[2]==256 and r[3]=='train']); val=np.array([i for i,r in enumerate(rows) if r[2]==256 and r[3]=='validation']); assert len(train)==140 and len(val)==30
mu=X[train].mean(0);sd=X[train].std(0);sd[sd<1e-8]=1;scale=np.linalg.norm(K[train],axis=(1,2)).mean();x=torch.tensor((X-mu)/sd,dtype=torch.float32);k=torch.tensor(K/scale,dtype=torch.float32);q=torch.tensor(qs,dtype=torch.float32)
tri=np.tril_indices(17); diag=np.where(tri[0]==tri[1])[0]; results=[]; curves=[]; preds={}; epochs=3 if args.study=='check' else 400
for seed in ([11] if args.study=='check' else [11,23,37]):
 for mode in ['mean','direct','projected','cholesky']:
  torch.manual_seed(seed)
  if mode=='mean':
   pred=np.stack([K[train[[rows[i][1]==r[1] for i in train]]].mean(0) for r in rows])
  else:
   model=nn.Sequential(nn.Linear(x.shape[1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,400 if mode=='direct' else 153));opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
   def forward(ids):
    y=model(x[ids]);
    if mode=='direct':return y.reshape(-1,20,20)
    l=torch.zeros((len(ids),17,17),dtype=y.dtype); l[:,tri[0],tri[1]]=y
    if mode=='cholesky':
     ii=torch.arange(17); l[:,ii,ii]=torch.nn.functional.softplus(y[:,diag])+1e-5; a=l@l.transpose(1,2)
    else:a=l+l.transpose(1,2)-torch.diag_embed(l.diagonal(dim1=1,dim2=2))
    return q[ids]@a@q[ids].transpose(1,2)
   def loss(ids):return ((forward(ids)-k[ids]).square().sum((1,2))/k[ids].square().sum((1,2))).mean()
   best=float('inf');state=None
   for ep in range(epochs):
    model.train(); order=train[torch.randperm(len(train)).numpy()]
    for ids in np.array_split(order,5):opt.zero_grad();v=loss(ids);v.backward();opt.step()
    model.eval()
    with torch.no_grad():v=float(loss(val));t=float(loss(train))
    curves.append(dict(seed=seed,model=mode,epoch=ep,train=t,validation=v))
    if v<best:best=v;state={key:value.detach().clone() for key,value in model.state_dict().items()}
   model.load_state_dict(state);torch.save({'state':state,'mu':mu,'sd':sd,'scale':scale,'Q':Q},out/f'{mode}_{seed}.pt')
   with torch.no_grad():pred=forward(np.arange(len(rows))).numpy().astype(float)*scale
  preds[f'{mode}_{seed}']=pred
  for i,(rid,s,n,split,a) in enumerate(rows):
   b=pred[i]; ref=K[i]; u=a['probes']; f=ref@u; e=np.sum(u*f,axis=0); aa=qs[i].T@ref@qs[i]; diff=qs[i].T@(b-ref)@qs[i]; l=np.linalg.cholesky(aa); w=np.linalg.solve(l,diff);w=np.linalg.solve(l,w.T).T
   results.append(dict(seed=seed,model=mode,realization=rid,side=s,n=n,split=split,matrix=np.linalg.norm(b-ref)/np.linalg.norm(ref),reaction=np.max(np.linalg.norm((b-ref)@u,axis=0)/np.maximum(np.linalg.norm(f,axis=0),1e-12)),energy=np.max(abs(np.sum(u*((b-ref)@u),axis=0))/np.maximum(abs(e),1e-12)),worst_energy=np.linalg.norm((w+w.T)/2,2),symmetry=np.linalg.norm(b-b.T)/np.linalg.norm(b),rigid=np.linalg.norm(b@a['rigid'])/(np.linalg.norm(b)*np.linalg.norm(a['rigid'])),min_deform=np.linalg.eigvalsh(qs[i].T@((b+b.T)/2)@qs[i]).min()))
df=pd.DataFrame(results);assert np.isfinite(df.select_dtypes('number')).all().all();df.to_csv(out/'metrics.csv',index=False);pd.DataFrame(curves).to_csv(out/'learning_curves.csv',index=False);np.savez_compressed(out/'predictions.npz',**preds,reference=K,ids=np.array([f'{r[0]}_{r[1]}_{r[2]}' for r in rows]));g=df[(df.split=='test')&(df.n==512)].groupby('model')[['matrix','reaction','energy','worst_energy']].mean()*100;g.to_csv(out/'test512_mean_percent.csv');g.plot.bar();plt.ylabel('Mean error (%)');plt.tight_layout();plt.savefig(out/'test512.png');plt.close();print(g)
fig,ax=plt.subplots();
for (m,s),d in pd.DataFrame(curves).groupby(['model','seed']):ax.plot(d.epoch,d.validation,label=f'{m}-{s}')
ax.set_yscale('log');ax.legend(fontsize=7);fig.savefig(out/'validation.png');plt.close(fig)
(out/'summary.json').write_text(json.dumps(dict(study=args.study,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),epochs=epochs,train=len(train),validation=len(val),rows=len(rows),input='9x9 subsample of six tensor components plus side',test_used_for_selection=False),indent=2))
with zipfile.ZipFile(out/'EC04A2B3B1A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in out.iterdir():
  if f.suffix!='.zip':z.write(f,f.name)
