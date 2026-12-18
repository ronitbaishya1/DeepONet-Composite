import argparse, pathlib, zipfile, io, json, hashlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from EC04A2B3B1AR2_physics import sensitivity
p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--out',required=True);p.add_argument('--study',choices=['check','standard'],required=True);p.add_argument("--mesh",type=int,required=True);a=p.parse_args()
path=pathlib.Path(a.previous);path=path/'EC04A2B3A1A_results.zip' if path.is_dir() else path
out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):raise RuntimeError('Output not empty')
with zipfile.ZipFile(path) as z:
 assert z.testzip() is None
 summary=json.loads(z.read('EC04A2B3A1A_summary.json'));assert summary['randomized_fidelity_gate'] and summary['numerical_pass']
 manifest={m['realization']:m['split'] for m in json.loads(z.read('manifest.json'))}; rows=[]
 for name in sorted(z.namelist()):
  if name.endswith('.npz'):
   rid,s,n,_,_=pathlib.Path(name).stem.rsplit('_',4);rows.append((rid,int(s),int(n),manifest[rid],dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False))))
assert len(rows)==240 and len(manifest)==100
side=np.array([r[1] for r in rows]);Q=np.stack([next(r[4]['Q'] for r in rows if r[1]==s) for s in [0,1]])[side];K=np.stack([r[4]['K_c'] for r in rows]); A=Q.transpose(0,2,1)@K@Q;A=(A+A.transpose(0,2,1))/2
for i,r in enumerate(rows):assert np.linalg.norm(Q[i].T@r[4]['rigid'])/np.linalg.norm(r[4]['rigid'])<1e-10
assert np.linalg.eigvalsh(A).min()>0
C=np.stack([r[4]['C_over_ref'][:,:,[0,0,0,1,1,2],[0,1,2,1,2,2]] for r in rows]);flat=C[:,::4,::4].reshape(len(rows),-1);grid=np.linspace(0,1,33);x,y=np.meshgrid(grid,grid,indexing='ij');weights=[np.ones_like(x),x-.5,y-.5,(x-.5)**2,(y-.5)**2,(x-.5)*(y-.5)];mom=np.concatenate([(C*w[None,:,:,None]).mean((1,2)) for w in weights]+[C.std((1,2))],axis=1)
train=np.array([i for i,r in enumerate(rows) if r[2]==256 and r[3]=='train']);val=np.array([i for i,r in enumerate(rows) if r[2]==256 and r[3]=='validation']);assert len(train)==140 and len(val)==30
tri=np.tril_indices(17)
def spectral(M,fn):
 v,U=np.linalg.eigh((M+M.swapaxes(-1,-2))/2);return (U*fn(v)[...,None,:])@U.swapaxes(-1,-2)
def unpack(y):
 H=np.zeros((len(y),17,17));H[:,tri[0],tri[1]]=y;return H+H.transpose(0,2,1)-np.eye(17)*H.diagonal(axis1=1,axis2=2)[:,None,:]
def metric(P,ids):return np.mean(np.linalg.norm(P[ids]-K[ids],axis=(1,2))/np.linalg.norm(K[ids],axis=(1,2)))
delta,ref=sensitivity(rows,Q,a.mesh)
np.savez_compressed(out/"sensitivity_cache.npz",delta=delta,ref=ref,ids=np.array([f"{r[0]}_{r[1]}_{r[2]}" for r in rows]));metrics=[];selection=[];preds={}; rng=np.random.default_rng(11); groups={f:rng.permutation(sorted({rows[i][0] for i in train if rows[i][0].startswith(f+'_')})) for f in ['uniform','correlated','independent','localized','remote']}
for count in ([10] if a.study=='check' else [10,20,40,70]):
 ids=set(np.concatenate([g[:count//5] for g in groups.values()]));tr=np.array([i for i in train if rows[i][0] in ids]);base=np.stack([A[tr[side[tr]==s]].mean(0) for s in [0,1]])[side];root=spectral(base,np.sqrt);inv=spectral(base,lambda v:1/np.sqrt(v));H=spectral(inv@A@inv,np.log);Y=H[:,tri[0],tri[1]]
 def record(mode,P):
  assert np.isfinite(P).all();preds[f'{count}_{mode}']=P
  for i,(rid,s,n,split,d) in enumerate(rows):
   if split=='train' and i not in tr:continue
   D=P[i]-K[i];u=d['probes'];f=K[i]@u;E=np.sum(u*f,axis=0);W=spectral(A[i],lambda v:1/np.sqrt(v));err=W@Q[i].T@D@Q[i]@W
   metrics.append(dict(count=count,model=mode,realization=rid,side=s,n=n,split=split,matrix=np.linalg.norm(D)/np.linalg.norm(K[i]),reaction=np.max(np.linalg.norm(D@u,axis=0)/np.maximum(np.linalg.norm(f,axis=0),1e-12)),energy=np.max(abs(np.sum(u*(D@u),axis=0))/np.maximum(abs(E),1e-12)),worst_energy=np.linalg.norm(err,2),min_deform=np.linalg.eigvalsh(Q[i].T@P[i]@Q[i]).min(),rigid=np.linalg.norm(P[i]@d['rigid'])/(np.linalg.norm(P[i])*np.linalg.norm(d['rigid']))))
 record('mean',Q@base@Q.transpose(0,2,1))
 # Linearization about uniform FE reference, mapped into its own log coordinates.
 rroot=spectral(ref[side],np.sqrt); rinv=spectral(ref[side],lambda v:1/np.sqrt(v))
 hp=rinv@delta@rinv
 phys=Q@rroot@spectral(hp,lambda v:np.exp(np.clip(v,-10,10)))@rroot@Q.transpose(0,2,1)
 record('physics_only',phys)
 # Fit correction in uniform-reference log space; no test labels used in fitting.
 Yphys=(spectral(rinv@A@rinv,np.log)-hp)[:,tri[0],tri[1]]

 for mode,raw in [('moments_ridge',mom),('physics_moments',mom),('physics_sensitivity',np.c_[mom,hp[:,tri[0],tri[1]]])]:
  sc=StandardScaler().fit(raw[tr]);X=sc.transform(raw);pc=None;op=None
  if mode=='pca_ridge':pc=PCA(n_components=min(12,len(tr)-1),svd_solver='full').fit(X[tr]);X=pc.transform(X)
  X=np.c_[X,side];T=Yphys if mode.startswith('physics_') else Y
  if mode=='pca_pod_ridge':op=PCA(n_components=min(8,len(tr)-1),svd_solver='full').fit(Y[tr]);T=op.transform(Y)
  best=None
  for alpha in [.1,1.,10.,100.,300.,1000.,3000.]:
   model=Ridge(alpha=alpha).fit(X[tr],T[tr]);h=model.predict(X);h=op.inverse_transform(h) if op else h;P=Q@rroot@spectral(hp+unpack(h),lambda v:np.exp(np.clip(v,-10,10)))@rroot@Q.transpose(0,2,1) if mode.startswith('physics_') else Q@root@spectral(unpack(h),lambda v:np.exp(np.clip(v,-10,10)))@root@Q.transpose(0,2,1);score=metric(P,val)
   selection.append(dict(count=count,model=mode,alpha=alpha,validation=score))
   if best is None or score<best[0]:best=(score,alpha,P,model)
  record(mode,best[2]); import pickle
  with open(out/f'{count}_{mode}.pkl','wb') as f:pickle.dump(dict(scaler=sc,input_pca=pc,output_pca=op,model=best[3],reference=ref if mode.startswith('physics_') else np.stack([base[side==s][0] for s in [0,1]]),Q=np.stack([Q[side==s][0] for s in [0,1]]),alpha=best[1]),f)
 print('completed',count,flush=True)
df=pd.DataFrame(metrics);df.to_csv(out/'metrics.csv',index=False);pd.DataFrame(selection).to_csv(out/'validation_selection.csv',index=False);np.savez_compressed(out/'predictions.npz',**preds,reference=K,ids=np.array([f'{r[0]}_{r[1]}_{r[2]}' for r in rows]));g=df[(df.split=='validation')&(df.n==256)].groupby(['count','model']).matrix.mean().unstack()*100;g.plot(marker='o');plt.ylabel('Validation matrix error (%)');plt.tight_layout();plt.savefig(out/'learning_curve.png');plt.close();g.to_csv(out/'validation_curve.csv');g=df[(df.split=='test')&(df.n==512)].groupby(['count','model'])[['matrix','reaction','energy','worst_energy']].mean()*100;g.to_csv(out/'development_test512.csv');g.loc[g.index.get_level_values(0).max()].plot.bar();plt.ylabel('Development test error (%)');plt.tight_layout();plt.savefig(out/'development_test.png');plt.close();(out/'summary.json').write_text(json.dumps(dict(study=a.study,mesh=a.mesh,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),test_status='previously inspected; development only',selection='256 validation only',models=list(df.model.unique())),indent=2));
with zipfile.ZipFile(out/'EC04A2B3B1AR3A_R2_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in out.iterdir():
  if f.suffix!='.zip':z.write(f,f.name)
print(g)
