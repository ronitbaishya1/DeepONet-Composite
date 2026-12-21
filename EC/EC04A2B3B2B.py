#!/usr/bin/env python3
"""Validation-only mechanical baselines using B2A aligned targets."""
import argparse,json,csv,time,zipfile,warnings
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import joblib

def require(x,msg):
    if not x: raise ValueError(msg)
def decode(y,rep):
    n=17; t=np.tril_indices(n); a=np.zeros((len(y),n,n)); a[:,t[0],t[1]]=y
    if rep=='chol':
        i=np.arange(n); a[:,i,i]=np.exp(a[:,i,i]); return a@a.transpose(0,2,1)
    a=a+a.transpose(0,2,1)-a*np.eye(n); w,v=np.linalg.eigh(a); return (v*np.exp(w)[:,None,:])@v.transpose(0,2,1)
def metrics(p,t,B):
    require(np.isfinite(p).all(),'nonfinite prediction')
    w=np.linalg.eigvalsh(p); require(w.min()>0,'nonpositive prediction')
    # fixed reduced displacement and force probes: coordinate directions + seeded random directions
    rng=np.random.default_rng(818); U=np.column_stack((np.eye(17),rng.normal(size=(17,16)))); U/=np.linalg.norm(U,axis=0)
    f=t@U; fp=p@U; up=np.linalg.solve(p,f)
    def rel(a,b): return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)
    e=np.sum(U*f,axis=0); ep=np.sum(U*fp,axis=0)
    K=B@p@B.T; P=np.eye(len(B))-B@B.T
    return dict(stiffness=rel(p,t),reaction=float(np.mean(np.linalg.norm(fp-f,axis=0)/np.linalg.norm(f,axis=0))),displacement=float(np.mean(np.linalg.norm(up-U,axis=0))),energy=float(np.mean(abs(ep-e)/e)),worst_energy=float(max(abs(eigh(p-t,t,eigvals_only=True)))),symmetry=rel(K,K.T),rigid= float(np.linalg.norm(K@P)/np.linalg.norm(K)),min_eigenvalue=float(w.min()))
def write(path,rows):
    with path.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def main(a):
    s=json.loads((a.dataset/'summary.json').read_text()); require(s['numerical_pass'],'parent audit failed')
    if a.study=='standard': require(s['training_dataset_ready'],'expanded dataset required')
    with np.load(a.dataset/'learning_targets.npz',allow_pickle=False) as d:
        split=d['split']; mask=np.isin(split,['train','validation']); ids=d['realization'][mask]; side=d['side'][mask]; split=split[mask]; X=d['features'][mask]; bases=np.stack([d['basis0'],d['basis1']]); Y={k:d[k+'_targets'][mask] for k in ['log','chol']}
    tr=split=='train'; va=split=='validation'; require(tr.any() and va.any(),'missing training or validation'); require(not set(ids[tr])&set(ids[va]),'split leakage')
    # Common fixed 9x9 sampling, includes endpoints; channel normalization fit on training only.
    X=X[:,::4,::4,:]; mu=X[tr].mean(axis=(0,1,2)); sd=X[tr].std(axis=(0,1,2)); sd=np.where(sd>1e-12,sd,1); X=np.column_stack((((X-mu)/sd).reshape(len(X),-1),2*side-1))
    truth=decode(Y['log'][va],'log'); require(np.allclose(truth,decode(Y['chol'][va],'chol'),rtol=1e-8,atol=1e-10),'target mismatch')
    out=a.out; require(not out.exists() or not any(out.iterdir()),'protected nonempty output'); out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(); (out/'plots').mkdir()
    rows=[]; candidates=[]; aggregate=[]
    for rep,y in Y.items():
        ym=y[tr].mean(0); ys=y[tr].std(0); ys=np.where(ys>1e-10,ys,1); z=(y-ym)/ys
        for kind in ['mean','ridge','mlp']:
            configs=[0] if kind=='mean' else ([.1,1,10,100] if a.study=='standard' else [1]) if kind=='ridge' else ([ (128,64),(256,128)] if a.study=='standard' else [(32,)])
            best=None
            for cfg in configs:
                start=time.perf_counter(); model=None
                if kind=='ridge': model=Ridge(alpha=cfg,solver='svd').fit(X[tr],z[tr])
                if kind=='mlp':
                    model=MLPRegressor(hidden_layer_sizes=cfg,activation='relu',alpha=.001,learning_rate_init=.001,max_iter=400 if a.study=='standard' else 5,random_state=42,early_stopping=False,batch_size=min(64,int(tr.sum())),tol=1e-6,n_iter_no_change=30)
                    with warnings.catch_warnings(): warnings.simplefilter('ignore',ConvergenceWarning); model.fit(X[tr],z[tr])
                fit=time.perf_counter()-start; start=time.perf_counter(); pred=np.broadcast_to(ym,(va.sum(),len(ym))) if model is None else model.predict(X[va])*ys+ym; p=decode(pred,rep); infer=(time.perf_counter()-start)/va.sum()
                rr=[dict(realization=str(r),side=int(si),family=str(r).rsplit('_',1)[0],**metrics(pp,tt,bases[si])) for r,si,pp,tt in zip(ids[va],side[va],p,truth)]
                score=float(np.mean([r['worst_energy'] for r in rr])); candidates.append(dict(model=kind,representation=rep,config=str(cfg),validation_score=score,fit_seconds=fit,inference_seconds_per_operator=infer,iterations=int(getattr(model,'n_iter_',0) or 0)))
                if best is None or score<best[0]: best=(score,model,cfg,rr,fit,infer)
            score,model,cfg,rr,fit,infer=best; name=kind+'_'+rep
            joblib.dump(dict(model=model,feature_mean=mu,feature_std=sd,target_mean=ym,target_std=ys,representation=rep,bases=bases,grid_stride=4),out/'models'/f'{name}.joblib')
            rows.extend(dict(model=name,**r) for r in rr)
            aggregate.append(dict(model=name,config=str(cfg),fit_seconds=fit,inference_seconds_per_operator=infer,**{k:float(np.mean([r[k] for r in rr])) for k in ['stiffness','reaction','displacement','energy','worst_energy']},max_worst_energy=max(r['worst_energy'] for r in rr),max_symmetry=max(r['symmetry'] for r in rr),max_rigid=max(r['rigid'] for r in rr),min_eigenvalue=min(r['min_eigenvalue'] for r in rr)))
            print(name,'validation worst energy mean',score,flush=True)
    write(out/'validation.csv',rows);write(out/'aggregate.csv',aggregate);write(out/'candidates.csv',candidates)
    family=[]
    for name in sorted({r['model'] for r in rows}):
        for f in sorted({r['family'] for r in rows}):
            rr=[r for r in rows if r['model']==name and r['family']==f];family.append(dict(model=name,family=f,count=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ['stiffness','reaction','displacement','energy','worst_energy']}))
    write(out/'family.csv',family)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for k in ['stiffness','reaction','displacement','energy','worst_energy','inference_seconds_per_operator']:
        fig,ax=plt.subplots(figsize=(8,4)); ax.bar([r['model'] for r in aggregate],[r[k]*(1000 if k.startswith('inference') else 100) for r in aggregate]);ax.set_ylabel(k+(' (ms)' if k.startswith('inference') else ' (%)'));ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(out/'plots'/f'{k}.png',dpi=150);plt.close(fig)
    passed=all(r['min_eigenvalue']>0 and r['max_symmetry']<1e-8 and r['max_rigid']<1e-8 for r in aggregate)
    summary=dict(stage='EC04A2B3B2B',study=a.study,training_operators=int(tr.sum()),validation_operators=int(va.sum()),training_realizations=len(set(ids[tr])),validation_realizations=len(set(ids[va])),models=6,selection_metric='mean worst generalized energy error',best_model=min(aggregate,key=lambda r:r['worst_energy'])['model'],numerical_pass=passed,test_evaluated=False,calibration_evaluated=False,input_dimension=X.shape[1])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(out/'EC04A2B3B2B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ['.csv','.json','.png']:z.write(p,p.relative_to(out))
    print(json.dumps(summary,indent=2));require(passed,'mechanical audit failed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','standard'],required=True);main(p.parse_args())
