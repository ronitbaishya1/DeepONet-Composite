import argparse, pathlib, zipfile, io, json, copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--sensitivity',required=True);p.add_argument('--out',required=True);p.add_argument('--study',choices=['check','standard'],required=True);a=p.parse_args()
o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=True)
if any(o.iterdir()):raise RuntimeError('Protected nonempty output')
torch.set_num_threads(1)
d=pathlib.Path(a.dataset);d=d/'EC04A2B3A1A_results.zip' if d.is_dir() else d
with zipfile.ZipFile(d) as z:
 manifest={m['realization']:m['split'] for m in json.loads(z.read('manifest.json'))};rows=[]
 for name in sorted(z.namelist()):
  if name.endswith('.npz'):
   rid,s,n,_,_=pathlib.Path(name).stem.rsplit('_',4);rows.append((rid,int(s),int(n),manifest[rid],dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False))))
ids=np.array([f'{r[0]}_{r[1]}_{r[2]}' for r in rows]);side=np.array([r[1] for r in rows]);Q=np.stack([next(r[4]['Q'] for r in rows if r[1]==s) for s in [0,1]])[side];K=np.stack([r[4]['K_c'] for r in rows]);A=Q.transpose(0,2,1)@K@Q
cache=np.load(pathlib.Path(a.sensitivity)/'sensitivity_cache.npz',allow_pickle=False);assert np.array_equal(ids,cache['ids']);ref=cache['ref'][side];delta=cache['delta'];tri=np.tril_indices(17)
def spec(M,f):
 v,U=np.linalg.eigh((M+M.swapaxes(-1,-2))/2);return (U*f(v)[...,None,:])@U.swapaxes(-1,-2)
root=spec(ref,np.sqrt);inv=spec(ref,lambda v:1/np.sqrt(v));hp=inv@delta@inv;Y=(spec(inv@A@inv,np.log)-hp)[:,tri[0],tri[1]]
C=np.stack([r[4]['C_over_ref'][:,:,[0,0,0,1,1,2],[0,1,2,1,2,2]] for r in rows]);g=np.linspace(0,1,33);x,y=np.meshgrid(g,g,indexing='ij');mom=np.concatenate([(C*w[None,:,:,None]).mean((1,2)) for w in [np.ones_like(x),x-.5,y-.5,(x-.5)**2,(y-.5)**2,(x-.5)*(y-.5)]]+[C.std((1,2))],axis=1);aux=np.c_[mom,hp[:,tri[0],tri[1]],side];grid=C[:,::4,::4];coords=np.stack(np.meshgrid(np.linspace(0,1,9),np.linspace(0,1,9),indexing='ij'),-1).reshape(81,2)
# Fixed Cartesian graph, P1 lumped nodal mass and edge conductance.
B=[]
for i in range(9):
 for j in range(9):
  for k,l in [(i+1,j),(i,j+1)]:
   if k<9 and l<9:
    b=np.zeros(81);b[i*9+j]=-1;b[k*9+l]=1;B.append(b)
B=np.array(B);adj=np.abs(B).T@np.abs(B);np.fill_diagonal(adj,0);P=adj/adj.sum(1,keepdims=True);w=np.ones(9);w[[0,-1]]=.5;mass=np.outer(w,w).ravel()/64;L=(B.T@B)/mass[:,None];L=L/np.linalg.norm(L,2);perm=np.random.default_rng(19).permutation(81)
class Model(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.aux=nn.Sequential(nn.Linear(aux.shape[1],64),nn.GELU());self.register_buffer('coords',torch.tensor(coords,dtype=torch.float32));self.register_buffer('op',torch.tensor(L if mode=='ec_gnn' else P[np.ix_(perm,perm)] if mode=='shuffled_gnn' else P,dtype=torch.float32));self.node=nn.Linear(8,32);self.layers=nn.ModuleList([nn.Linear(64,32) for _ in range(3)]);self.cnn=nn.Sequential(nn.Conv2d(6,32,3,padding=1),nn.GELU(),nn.Conv2d(32,32,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(128,64));self.flat=nn.Sequential(nn.Linear(486,64),nn.GELU());self.graph=nn.Linear(64,64);self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,153))
 def forward(self,c,a):
  h=self.aux(a)
  if self.mode=='mlp':v=self.flat(c.flatten(1))
  elif self.mode=='cnn':v=self.cnn(c.permute(0,3,1,2))
  else:
   t=self.node(torch.cat([c.reshape(-1,81,6),self.coords.expand(len(c),-1,-1)],-1))
   for layer in self.layers:t=t+torch.nn.functional.gelu(layer(torch.cat([t,self.op@t],-1)))
   v=self.graph(torch.cat([t.mean(1),t.amax(1)],-1))
  return self.head(torch.cat([h,v],-1))
def reconstruct(y):
 H=np.zeros_like(hp);H[:,tri[0],tri[1]]=y;H=H+H.transpose(0,2,1)-np.eye(17)*H.diagonal(axis1=1,axis2=2)[:,None,:];return Q@root@spec(hp+H,lambda v:np.exp(np.clip(v,-10,10)))@root@Q.transpose(0,2,1)
train=np.array([i for i,r in enumerate(rows) if r[2]==256 and r[3]=='train']);val=np.array([i for i,r in enumerate(rows) if r[2]==256 and r[3]=='validation']);rng=np.random.default_rng(11);groups=[rng.permutation(sorted({rows[i][0] for i in train if rows[i][0].startswith(f+'_')})) for f in ['uniform','correlated','independent','localized','remote']];metrics=[];preds={};selection=[]
def score(P):return np.mean(np.linalg.norm(P[val]-K[val],axis=(1,2))/np.linalg.norm(K[val],axis=(1,2)))
def record(P,mode,count,seed):
 preds[f'{count}_{mode}_{seed}']=P
 for i,r in enumerate(rows):
  if r[3]=='train':continue
  D=P[i]-K[i];u=r[4]['probes'];f=K[i]@u;W=spec(A[i],lambda v:1/np.sqrt(v));metrics.append(dict(count=count,model=mode,seed=seed,realization=r[0],side=r[1],n=r[2],split=r[3],matrix=np.linalg.norm(D)/np.linalg.norm(K[i]),reaction=np.max(np.linalg.norm(D@u,axis=0)/np.maximum(np.linalg.norm(f,axis=0),1e-12)),energy=np.max(abs(np.sum(u*(D@u),axis=0))/np.maximum(abs(np.sum(u*f,axis=0)),1e-12)),worst_energy=np.linalg.norm(W@Q[i].T@D@Q[i]@W,2),min_deform=np.linalg.eigvalsh(Q[i].T@P[i]@Q[i]).min(),rigid=np.linalg.norm(P[i]@r[4]['rigid'])/(np.linalg.norm(P[i])*np.linalg.norm(r[4]['rigid']))))
for count in ([10] if a.study=='check' else [10,20,40,70]):
 chosen=set(np.concatenate([g[:count//5] for g in groups]));tr=np.array([i for i in train if rows[i][0] in chosen]);sc=StandardScaler().fit(aux[tr]);X=sc.transform(aux);best=min([(score(reconstruct(m.predict(X))),alpha,m) for alpha in [.1,1,10,100,300,1000,3000] for m in [Ridge(alpha=alpha).fit(X[tr],Y[tr])]],key=lambda t:t[0]);record(reconstruct(best[2].predict(X)),'ridge',count,0)
 cm=grid[tr].mean((0,1,2));cs=grid[tr].std((0,1,2)).clip(1e-6);ym=Y[tr].mean(0);ys=Y[tr].std(0).clip(1e-5);c=torch.tensor((grid-cm)/cs,dtype=torch.float32);x=torch.tensor(X,dtype=torch.float32);y=torch.tensor((Y-ym)/ys,dtype=torch.float32)
 for mode in ['mlp','cnn','gnn','ec_gnn','shuffled_gnn']:
  for seed in ([11] if a.study=='check' else [11,23,37]):
   torch.manual_seed(seed);m=Model(mode);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);bestscore=float('inf');state=None
   for epoch in range(5 if a.study=='check' else 200):
    m.train();opt.zero_grad();loss=(m(c[tr],x[tr])-y[tr]).square().mean();loss.backward();opt.step()
    if epoch%5==0 or epoch==4:
     m.eval()
     with torch.no_grad():Pmat=reconstruct(m(c,x).numpy()*ys+ym)
     v=score(Pmat)
     if v<bestscore:bestscore=v;state=copy.deepcopy(m.state_dict());bestepoch=epoch
   m.load_state_dict(state);m.eval()
   with torch.no_grad():Pmat=reconstruct(m(c,x).numpy()*ys+ym)
   record(Pmat,mode,count,seed);selection.append(dict(count=count,model=mode,seed=seed,epoch=bestepoch,validation=bestscore,parameters=sum(p.numel() for p in m.parameters())));torch.save(dict(state=state,aux_mean=sc.mean_,aux_scale=sc.scale_,cm=cm,cs=cs,ym=ym,ys=ys),o/f'{count}_{mode}_{seed}.pt');print(count,mode,seed,bestscore,flush=True)
df=pd.DataFrame(metrics);df.to_csv(o/'metrics.csv',index=False);pd.DataFrame(selection).to_csv(o/'selection.csv',index=False);np.savez_compressed(o/'predictions.npz',**preds,reference=K,ids=ids);g=df[(df.split=='validation')&(df.n==256)].groupby(['count','model']).matrix.mean().unstack()*100;g.to_csv(o/'validation_curve.csv');g.plot(marker='o');plt.ylabel('Validation matrix error (%)');plt.tight_layout();plt.savefig(o/'validation_curve.png');plt.close();(o/'summary.json').write_text(json.dumps(dict(study=a.study,models=list(df.model.unique()),numerical_pass=bool((df.min_deform>0).all() and (df.rigid<1e-10).all()),test_status='development only',graph_scope='fixed 9x9 grid; EC-inspired scalar mass-weighted incidence Laplacian; not elasticity complex or resolution generalization'),indent=2))
with zipfile.ZipFile(o/'EC04A2B3B1AR3B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in o.iterdir():
  if f.suffix!='.zip':z.write(f,f.name)
