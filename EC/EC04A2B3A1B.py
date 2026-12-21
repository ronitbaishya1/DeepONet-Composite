#!/usr/bin/env python3
"""Independent expansion using the A1A material generator and A0 solver."""
import argparse, json, time, zipfile, hashlib, shutil
from pathlib import Path
import numpy as np
from scipy.linalg import null_space, eigvalsh
import EC04A2B3A1A_randomized_dataset as old
base=old.base

def parameters(family,i):
    p=old.parameters(family,10000+i)
    r=np.random.default_rng(np.random.SeedSequence([20261218,old.FAMILIES.index(family),i]))
    p.update(scale=r.uniform(.7,1.4,3).tolist(),nu=float(r.uniform(.22,.34)),theta=float(r.uniform(-30,30)),amp=r.uniform(.08,.45,3).tolist(),turn=float(r.uniform(10,50)),center=r.uniform(.15,.85,2).tolist(),width=r.uniform(.10,.35,2).tolist())
    return p

def main(a):
    parent=old.prior(a.previous); o=a.out
    if o.exists() and any(o.iterdir()): raise RuntimeError('Output not empty; choose a new directory')
    (o/'operators').mkdir(parents=True); (o/'plots').mkdir()
    count={'check':1,'benchmark':5,'expanded':100}[a.study]
    mesh,hi=(8,16) if a.study=='check' else (256,512)
    manifest=[]; rows=[]; pairs=[]; timings=[]; sampling=[]
    for family in old.FAMILIES:
        perm=np.random.default_rng(81900+old.FAMILIES.index(family)).permutation(100)
        split={int(i):('train' if j<60 else 'validation' if j<75 else 'calibration' if j<85 else 'test') for j,i in enumerate(perm)}
        indices=list(range(100)) if count==100 else list(map(int,perm[[0,60,75,85,86][:count]]))
        paired=set(map(int,perm[[60,61,75,76,85,86]]))
        for i in indices:
            t=time.perf_counter(); p=parameters(family,i); rid=f'{family}_{10000+i:05d}'
            pair=a.study=='check' or (a.study=='benchmark' and i==int(perm[85])) or (a.study=='expanded' and i in paired)
            manifest.append(dict(realization=rid,split=split[i],parameters=p,paired=pair))
            for side in (0,1):
                c=np.linspace(0,1,33); X,Z=np.meshgrid(c+side,c,indexing='ij'); P,C=old.fields(X,Z,p)
                fine=np.linspace(0,1,129); xx,zz=np.meshgrid(fine+side,fine,indexing='ij'); _,truth=old.fields(xx,zz,p)
                pred=old.RegularGridInterpolator((c+side,c),C)(np.stack([xx,zz],axis=-1))
                mineig=float(np.min(np.linalg.eigvalsh(truth))); base.require(mineig>0,'non-SPD sampled material')
                sampling.append(dict(realization=rid,side=side,min_eigenvalue=mineig,relative_tensor_error=base.rel(pred,truth)))
                results={}
                for n in ([mesh,hi] if pair else [mesh]):
                    base.material=lambda x,z,key:old.fields(x,z,p)[1]
                    result=base.run_one(rid,side,n,[5],o,rows,[],order=3)[5]
                    path=o/'operators'/f'{rid}_{side}_{n}_5_q3.npz'
                    with np.load(path) as d: data={k:d[k] for k in d.files}
                    Q=null_space(data['rigid'].T); A=Q.T@data['K_c']@Q; A=(A+A.T)/2; L=np.linalg.cholesky(A)
                    err=base.rel(Q@L@L.T@Q.T,data['K_c']); base.require(err<1e-10 and rows[-1]['numerical_pass'],'operator audit failed')
                    rows[-1].update(split=split[i],factor_reconstruction=err)
                    theta=np.deg2rad(P[...,4]); features=np.concatenate([P[...,:4],np.cos(2*theta)[...,None],np.sin(2*theta)[...,None]],axis=-1)
                    np.savez_compressed(path,**data,Q=Q,A=A,L=L,L_packed=L[np.tril_indices(L.shape[0])],material_parameters=P,features=features,C_over_ref=C/base.REF,reference_modulus=base.REF,x=X,z=Z)
                    results[n]=(result,Q)
                if pair:
                    (D,f,e),Q=results[hi]; (B,g,h),_=results[mesh]
                    dk=base.rel(B,D); dr=max(base.rel(g[:,j],f[:,j]) for j in range(8)); de=float(max(abs(h-e)/np.maximum(abs(e),1e-30))); worst=float(max(abs(eigvalsh(Q.T@(B-D)@Q,Q.T@D@Q))))
                    pairs.append(dict(realization=rid,side=side,split=split[i],matrix_error=dk,reaction_error=dr,energy_error=de,worst_energy_error=worst,pass_=bool(dk<=.02 and dr<=.01 and de<=.01 and worst<=.01)))
            timings.append(dict(realization=rid,paired=pair,seconds=time.perf_counter()-t))
            print(rid,'complete',timings[-1]['seconds'],flush=True)
            (o/'manifest.json').write_text(json.dumps(manifest,indent=2))
            for name,data in [('operator_audit',rows),('paired_fidelity',pairs),('material_sampling',sampling),('timings',timings)]:
                if data: base.csvout(o/(name+'.csv'),data)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for key in ['matrix_error','reaction_error','energy_error','worst_energy_error']:
        fig,ax=plt.subplots();ax.bar(range(len(pairs)),[100*r[key] for r in pairs]);ax.axhline(2 if key=='matrix_error' else 1,ls='--');ax.set(xlabel='Paired subdomain',ylabel=key+' (%)');fig.tight_layout();fig.savefig(o/'plots'/f'{key}.png');plt.close(fig)
    fig,ax=plt.subplots();ax.bar(range(len(timings)),[r['seconds'] for r in timings]);ax.set(xlabel='Realization',ylabel='Seconds');fig.tight_layout();fig.savefig(o/'plots'/'timings.png');plt.close(fig)
    fig,ax=plt.subplots();ax.bar(range(len(sampling)),[100*r['relative_tensor_error'] for r in sampling]);ax.set(xlabel='Subdomain',ylabel='Sampling error (%)');fig.tight_layout();fig.savefig(o/'plots'/'material_sampling.png');plt.close(fig)
    sizes=sum(f.stat().st_size for f in (o/'operators').glob('*.npz'))
    summary=dict(stage='EC04A2B3A1B',study=a.study,realizations=len(manifest),operators=len(rows),mesh=mesh,reference_mesh=hi,paired_subdomains=len(pairs),paired_passes=sum(r['pass_'] for r in pairs),numerical_pass=all(r['numerical_pass'] for r in rows),fidelity_gate=a.study!='check' and bool(pairs) and all(r['pass_'] for r in pairs),training_dataset_ready=False,operator_bytes=sizes,elapsed_seconds=sum(r['seconds'] for r in timings),parent_sha256=parent,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),splits={s:sum(r['split']==s for r in manifest) for s in ['train','validation','calibration','test']})
    (o/'summary.json').write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(o/'EC04A2B3A1B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f.suffix in ('.csv','.json','.png'):z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','benchmark','expanded'],required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
