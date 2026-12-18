#!/usr/bin/env python3
"""Randomized elastic dataset pilot; uses the verified A0 Q4 solver."""
import argparse, json, hashlib, zipfile, time
from pathlib import Path
import numpy as np
from scipy.linalg import null_space, eigvalsh
from scipy.interpolate import RegularGridInterpolator
import EC04A2B3A0_operator_convergence as base

FAMILIES=['uniform','correlated','independent','localized','remote']
def parameters(family, index):
    r=np.random.default_rng(np.random.SeedSequence([20261217,FAMILIES.index(family),index]))
    return dict(family=family,index=index,scale=r.uniform(.8,1.2,3).tolist(),
                nu=float(r.uniform(.25,.34)),theta=float(r.uniform(-15,15)),
                amp=r.uniform(.12,.35,3).tolist(),turn=float(r.uniform(15,40)),
                phase=r.uniform(0,2*np.pi,4).tolist(),center=r.uniform(.25,.75,2).tolist(),
                width=r.uniform(.16,.30,2).tolist())

def fields(x,z,p):
    x,z=np.broadcast_arrays(x,z); f=p['family']; a=np.asarray(p['amp']); ph=p['phase']
    w=np.sin(2*np.pi*z+ph[0])*np.cos(np.pi*(x-1)+ph[1])
    v=np.cos(2*np.pi*z+ph[2])*np.sin(np.pi*(x-1)+ph[3])
    if f=='uniform': w=v=np.zeros_like(x)
    elif f=='correlated': v=w
    elif f=='localized':
        w=-np.exp(-((x-1-p['center'][0]+.5)/p['width'][0])**2-((z-p['center'][1])/p['width'][1])**2);v=-w
    elif f=='remote':
        q=np.sin(np.pi*(x-1)/2)**2;w=w*q;v=v*q
    e1,e3,g=[b*s*(1+a[j]*w) for j,(b,s) in enumerate(zip([base.E1,base.E3,base.G13],p['scale']))]
    if f=='independent': g=base.G13*p['scale'][2]*(1+a[2]*v)
    nu=np.full_like(x,p['nu']);theta=p['theta']+p['turn']*v
    den=1-nu**2*e3/e1
    base.require(np.all(den>0) and np.all(g>0),'invalid constitutive field')
    C=np.zeros(x.shape+(3,3));C[...,0,0]=e1/den;C[...,1,1]=e3/den
    C[...,0,1]=C[...,1,0]=nu*e3/den;C[...,2,2]=g
    C=base.rotate(C,theta)
    return np.stack([e1,e3,g,nu,theta],axis=-1),C

def prior(path):
    if path.is_dir(): path=path/'EC04A2B3A0R_results.zip'
    with zipfile.ZipFile(path) as z:
        base.require(z.testzip() is None,'corrupt prior')
        s=json.loads(z.read('EC04A2B3A0R_summary.json'))
    base.require(s['stage']=='EC04A2B3A0R' and s['study']=='refine' and s['numerical_pass'] and s['two_successive_gates']['5'],'five-node refinement prerequisite failed')
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(a):
    parent=prior(a.previous);o=a.out
    base.require(not o.exists() or not any(o.iterdir()),'protected nonempty output')
    (o/'operators').mkdir(parents=True);(o/'plots').mkdir()
    rows=[];pairs=[];sampling=[];manifest=[]
    n,hi=(8,16) if a.study=='check' else (256,512)
    count=1 if a.study=='check' else 20
    base.material=lambda x,z,p: fields(x,z,p)[1]
    for family in FAMILIES:
        perm=np.random.default_rng(9100+FAMILIES.index(family)).permutation(20)
        split={int(i):('train' if j<14 else 'validation' if j<17 else 'test') for j,i in enumerate(perm)}
        paired=set(map(int,perm[[14,15,17,18]]))
        for idx in range(count):
            p=parameters(family,idx);rid=f'{family}_{idx:03d}'
            manifest.append(dict(realization=rid,split=split[idx],parameters=p,paired=a.study=='check' or idx in paired))
            for side in (0,1):
                c=np.linspace(0,1,33);X,Z=np.meshgrid(c+side,c,indexing='ij');P,C=fields(X,Z,p)
                fine=np.linspace(0,1,129);xx,zz=np.meshgrid(fine+side,fine,indexing='ij');_,truth=fields(xx,zz,p)
                pred=RegularGridInterpolator((c+side,c),C)(np.stack([xx,zz],axis=-1))
                sampling.append(dict(realization=rid,side=side,relative_tensor_error=base.rel(pred,truth),max_point_relative=float(np.max(np.linalg.norm(pred-truth,axis=(-2,-1))/np.linalg.norm(truth,axis=(-2,-1))))))
                results={}
                for mesh in ([n,hi] if manifest[-1]['paired'] else [n]):
                    # Existing solver uses field in output filenames, so pass a stable string key.
                    base.material=lambda x,z,key: fields(x,z,p)[1]
                    key=rid
                    result=base.run_one(key,side,mesh,[5],o,rows,[],order=3)[5]
                    path=o/'operators'/f'{key}_{side}_{mesh}_5_q3.npz'
                    with np.load(path) as d: data={k:d[k] for k in d.files}
                    Q=null_space(data['rigid'].T);A=Q.T@data['K_c']@Q;A=(A+A.T)/2;L=np.linalg.cholesky(A)
                    reconstruction=base.rel(Q@L@L.T@Q.T,data['K_c'])
                    base.require(reconstruction<1e-10 and rows[-1]['numerical_pass'],'operator audit failed')
                    rows[-1].update(split=split[idx],factor_reconstruction=reconstruction)
                    theta=np.deg2rad(P[...,4]);features=np.concatenate([P[...,:4],np.cos(2*theta)[...,None],np.sin(2*theta)[...,None]],axis=-1)
                    np.savez_compressed(path,**data,Q=Q,A=A,L=L,L_packed=L[np.tril_indices(17)],material_parameters=P,features=features,C_over_ref=C/base.REF,reference_modulus=base.REF,x=X,z=Z)
                    results[mesh]=(result,Q)
                if hi in results:
                    (D,f,e),Q=results[hi];(B,g,h),_=results[n]
                    dk=base.rel(B,D);dr=max(base.rel(g[:,j],f[:,j]) for j in range(8));de=float(max(abs(h-e)/np.maximum(abs(e),1e-30)))
                    worst=float(max(abs(eigvalsh(Q.T@(B-D)@Q,Q.T@D@Q))))
                    pairs.append(dict(realization=rid,side=side,split=split[idx],matrix_error=dk,reaction_error=dr,energy_error=de,worst_energy_error=worst,pass_=bool(dk<=.02 and dr<=.01 and de<=.01 and worst<=.01)))
            print(rid,'complete',flush=True)
    for name,data in [('operator_audit',rows),('paired_fidelity',pairs),('material_sampling',sampling)]:base.csvout(o/(name+'.csv'),data)
    (o/'manifest.json').write_text(json.dumps(manifest,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for key in ['matrix_error','reaction_error','energy_error','worst_energy_error']:
        fig,ax=plt.subplots(figsize=(9,4));ax.bar(range(len(pairs)),[100*r[key] for r in pairs]);ax.axhline(2 if key=='matrix_error' else 1,ls='--');ax.set(xlabel='Paired subdomain index',ylabel=key+' (%)');fig.tight_layout();fig.savefig(o/'plots'/f'{key}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots();ax.bar(range(len(sampling)),[100*r['relative_tensor_error'] for r in sampling]);ax.set(xlabel='Subdomain index',ylabel='Material tensor reconstruction (%)');fig.tight_layout();fig.savefig(o/'plots'/'material_sampling.png',dpi=150);plt.close(fig)
    summary=dict(stage='EC04A2B3A1A',study=a.study,realizations=len(manifest),operators=len(rows),paired_subdomains=len(pairs),paired_passes=sum(r['pass_'] for r in pairs),numerical_pass=all(r['numerical_pass'] for r in rows),randomized_fidelity_gate=a.study=='pilot' and all(r['pass_'] for r in pairs),training_dataset_ready=False,parent_sha256=parent,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),solver_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),mesh=n,reference_mesh=hi)
    (o/'EC04A2B3A1A_summary.json').write_text(json.dumps(summary,indent=2))
    archive=o/'EC04A2B3A1A_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f!=archive:z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','pilot'],required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
