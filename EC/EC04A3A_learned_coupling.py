import argparse, csv, io, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS=['mean','moments_ridge','physics_only','physics_moments','physics_sensitivity']
def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def archive(path,name):
    return zipfile.ZipFile(path/name if path.is_dir() else path)
def solve_pair(L,R,l,r):
    S=L[:10,:10]+R[:10,:10]
    g=L[:10,10:]@l+R[:10,10:]@r
    u=np.linalg.solve(S,-g)
    return u,S,g
def response(L,R,u,l,r):
    x=np.r_[u,l]; y=np.r_[u,r]
    f=L@x; h=R@y
    return np.r_[f[10:],h[10:]],np.r_[f[:10],h[:10]],float((x@f+y@h)/2)
def loads():
    s=np.linspace(0,1,5)
    return {
      'affine':(np.c_[.001*s,.0005*s].ravel(),np.c_[.001+.0002*s,-.0003*s].ravel()),
      'smooth':(np.c_[.001*np.sin(np.pi*s),.0005*np.cos(np.pi*s)].ravel(),np.c_[.0007*np.cos(np.pi*s),.0004*np.sin(np.pi*s)].ravel()),
      'localized':(np.c_[.001*np.exp(-((s-.3)/.18)**2),.0004*s].ravel(),np.c_[.0007*np.exp(-((s-.7)/.2)**2),-.0004*s].ravel()),
      'bending':(np.c_[.001*(s-.5),.0005*s**2].ravel(),np.c_[-.001*(s-.5),.0008*s**2].ravel())}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--study',choices=['check','standard'],required=True)
    ap.add_argument('--previous',type=Path,required=True)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise ValueError('Output directory is not empty')
    with archive(a.previous,'EC04A2B3B1AR2_results.zip') as z:
        assert z.testzip() is None
        assert json.loads(z.read('summary.json'))['study']=='standard'
        with np.load(io.BytesIO(z.read('predictions.npz')),allow_pickle=False) as f: p=dict(f)
    ids={str(k):i for i,k in enumerate(p['ids'])}
    assert len(ids)==len(p['ids'])
    rows=[]; arrays={}
    with archive(a.dataset,'EC04A2B3A1A_results.zip') as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('manifest.json'))
        groups=[g for g in manifest if g['split'] in ('validation','test')]
        if a.study=='check': groups=[next(g for g in groups if g['split']=='test' and g['paired'])]
        for g in groups:
            name=g['realization']
            for n in ([256,512] if g['paired'] else [256]):
                ref=[]; ix=[]
                for side in (0,1):
                    key=f'{name}_{side}_{n}'
                    with np.load(io.BytesIO(z.read(f'operators/{key}_5_q3.npz')),allow_pickle=False) as f:
                        K=f['K_c']; assert np.allclose(f['trace'],np.linspace(0,1,5))
                    i=ids[key]; assert rel(p['reference'][i],K)<1e-12
                    ref.append(K); ix.append(i)
                L,R=ref
                for load,(l,r) in loads().items():
                    u,S,b=solve_pair(L,R,l,r)
                    f,t,E=response(L,R,u,l,r)
                    for model in ['exact']+MODELS:
                        for side in (0,1) if model!='exact' else (-1,):
                            mats=ref.copy()
                            if side>=0: mats[side]=p['70_'+model][ix[side]]
                            A,B=mats
                            assert np.isfinite(A).all() and np.isfinite(B).all()
                            v,Sh,bh=solve_pair(A,B,l,r)
                            fh,th,Eh=response(A,B,v,l,r)
                            fp,tp,Ep=response(L,R,v,l,r)
                            denom=max(np.linalg.norm(b),1e-30)
                            row=dict(realization=name,family=g['parameters']['family'],split=g['split'],n=n,load=load,model=model,learned_side=side,
                                trace_error=rel(v,u),exterior_reaction_error=rel(fh,f),interface_reaction_error=rel(th,t),
                                energy_error=abs(Eh-E)/max(abs(E),1e-30),
                                physical_energy_error=abs(Ep-E)/max(abs(E),1e-30),
                                physical_exterior_reaction_error=rel(fp,f),
                                learned_balance=float(np.linalg.norm(Sh@v+bh)/max(np.linalg.norm(bh),1e-30)),
                                physical_balance=float(np.linalg.norm(S@v+b)/denom),
                                min_coupled_eigenvalue=float(np.linalg.eigvalsh(Sh).min()))
                            rows.append(row)
                            arrays[f'{name}_{n}_{load}_{model}_{side}']=np.stack([u,v])
    assert rows
    a.out.mkdir(parents=True,exist_ok=True)
    def write(name,rr):
        with (a.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    write('comparison.csv',rows)
    keys=['trace_error','exterior_reaction_error','interface_reaction_error','energy_error','physical_balance','learned_balance']
    agg=[]
    for split in ('validation','test'):
        for n in (256,512):
            for model in ['exact']+MODELS:
                rr=[r for r in rows if r['split']==split and r['n']==n and r['model']==model]
                if rr: agg.append(dict(split=split,n=n,model=model,count=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in keys}))
    write('aggregate.csv',agg)
    for k in keys:
        rr=[r for r in agg if r['split']=='test' and r['n']==512]
        if rr:
            plt.figure(figsize=(9,4));plt.bar([r['model'] for r in rr],[100*r[k] for r in rr]);plt.xticks(rotation=25,ha='right');plt.ylabel(k+' (%)');plt.tight_layout();plt.savefig(a.out/(k+'.png'));plt.close()
    np.savez_compressed(a.out/'trace_predictions.npz',**arrays)
    summary=dict(study=a.study,cases=len(rows),groups=len(groups),numerical_pass=all(r['learned_balance']<1e-8 and r['min_coupled_eigenvalue']>0 for r in rows),scope='cached AR2 predictions; matching five-node traces; full interface solve; no new FE assembly or model inference; development only')
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(a.out/'EC04A3A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.is_file() and f.suffix!='.zip': z.write(f,f.name)
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
