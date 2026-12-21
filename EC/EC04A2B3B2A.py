#!/usr/bin/env python3
"""Read-only audit of A1B operators; export aligned primary learning targets."""
import argparse,csv,json,hashlib,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.linalg import eigh

def require(ok,msg):
    if not ok: raise ValueError(msg)
def rel(a,b): return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def canonical(R):
    # Project coordinate axes and orthogonalize deterministically.
    U=np.linalg.qr(R)[0]; P=np.eye(len(R))-U@U.T; cols=[]
    for v in P.T:
        v=v.copy()
        for q in cols: v-=q*(q@v)
        if np.linalg.norm(v)>1e-9: cols.append(v/np.linalg.norm(v))
    return np.column_stack(cols)
def main(a):
    src=a.dataset; out=a.out
    s=json.loads((src/'summary.json').read_text()); m=json.loads((src/'manifest.json').read_text())
    require(s['stage']=='EC04A2B3A1B' and s['numerical_pass'],'invalid parent')
    require(len(m)==s['realizations']==len({g['realization'] for g in m}),'manifest count or duplicate')
    require(len({json.dumps(g['parameters'],sort_keys=True) for g in m})==len(m),'duplicate parameters')
    expected={f"{g['realization']}_{side}_{n}_5_q3.npz" for g in m for side in (0,1) for n in ([s['mesh'],s['reference_mesh']] if g['paired'] else [s['mesh']])}
    require(expected=={p.name for p in (src/'operators').glob('*.npz')} and len(expected)==s['operators'],'missing or extra operators')
    splits=Counter(g['split'] for g in m); require(dict(splits)==s['splits'] or all(splits[k]==v for k,v in s['splits'].items()),'split mismatch')
    if s['study']=='expanded':
        require(splits==Counter(train=300,validation=75,calibration=50,test=75) and s['fidelity_gate'],'expanded gate failed')
    require(not out.exists() or not any(out.iterdir()),'output not empty'); out.mkdir(parents=True,exist_ok=True)
    bases={}; rows=[]; X=[]; Y=[]; Z=[]; ids=[]; sides=[]; groups=[]; hashes=set()
    # Choose basis using training primary operators only.
    for side in (0,1):
        g=next(g for g in m if g['split']=='train'); p=src/'operators'/f"{g['realization']}_{side}_{s['mesh']}_5_q3.npz"
        with np.load(p,allow_pickle=False) as d: bases[side]=canonical(d['rigid'])
    for g in m:
        for side in (0,1):
            B=bases[side]
            for n in ([s['mesh'],s['reference_mesh']] if g['paired'] else [s['mesh']]):
                p=src/'operators'/f"{g['realization']}_{side}_{n}_5_q3.npz"
                h=hashlib.sha256(p.read_bytes()).hexdigest(); require(h not in hashes,'duplicate file '+str(p)); hashes.add(h)
                with np.load(p,allow_pickle=False) as d:
                    K,R,Q,A,L,F,C=[d[k] for k in ('K_c','rigid','Q','A','L','features','C_over_ref')]; ref=float(d['reference_modulus'])
                require(all(np.isfinite(v).all() for v in (K,R,Q,A,L,F,C)) and np.isfinite(ref) and ref>0,'nonfinite '+str(p))
                require(F.shape==(33,33,6) and C.shape==(33,33,3,3),'field shape '+str(p))
                require(np.linalg.matrix_rank(R)==3 and B.shape==Q.shape and B.shape[1]==len(K)-3,'basis shape')
                T=B.T@K@B/ref; T=(T+T.T)/2; w,V=eigh(T); require(w.min()>0,'non SPD '+str(p))
                H=(V*np.log(w))@V.T; E=(V*np.exp(np.log(w)))@V.T
                Lc=np.linalg.cholesky(T); packed=Lc[np.tril_indices(len(T))].copy(); diag=np.cumsum(np.arange(1,len(T)+1))-1; packed[diag]=np.log(packed[diag])
                Lr=np.zeros_like(Lc); Lr[np.tril_indices(len(T))]=packed; Lr[np.diag_indices(len(T))]=np.exp(packed[diag])
                r=dict(realization=g['realization'],split=g['split'],side=side,mesh=n,symmetry=rel(K,K.T),rigid=float(np.linalg.norm(K@R)/max(np.linalg.norm(K)*np.linalg.norm(R),1e-30)),basis_projector=rel(B@B.T,Q@Q.T),saved_factor=rel(Q@L@L.T@Q.T,K),saved_reduced=rel(A,Q.T@K@Q),aligned=rel(ref*B@T@B.T,K),log_reconstruction=rel(ref*B@E@B.T,K),chol_reconstruction=rel(ref*B@Lr@Lr.T@B.T,K),condition=float(w.max()/w.min()),min_eigenvalue=float(w.min()),material_min=float(np.linalg.eigvalsh(C).min()))
                r['pass']=all(r[k]<1e-8 for k in ('symmetry','rigid','basis_projector','saved_factor','saved_reduced','aligned','log_reconstruction','chol_reconstruction')) and r['material_min']>0
                rows.append(r)
                if n==s['mesh']:
                    X.append(F); Y.append(H[np.tril_indices(len(T))]); Z.append(packed); ids.append(g['realization']); sides.append(side); groups.append(g['split'])
    with (out/'audit.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader();wr.writerows(rows)
    X,Y,Z=np.array(X),np.array(Y),np.array(Z); train=np.array(groups)=='train'; require(train.any(),'no train')
    norm={}
    for name,v,axes in [('features',X,(0,1,2)),('log',Y,0),('chol',Z,0)]:
        mean=v[train].mean(axis=axes); std=v[train].std(axis=axes); norm[name+'_mean']=mean; norm[name+'_std']=np.where(std>1e-12,std,1.)
    passed=all(r['pass'] for r in rows)
    if passed: np.savez_compressed(out/'learning_targets.npz',features=X,log_targets=Y,chol_targets=Z,realization=np.array(ids),side=np.array(sides),split=np.array(groups),basis0=bases[0],basis1=bases[1],**norm)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for key in ('condition','basis_projector','log_reconstruction','chol_reconstruction'):
        fig,ax=plt.subplots(); ax.hist(np.log10(np.maximum([r[key] for r in rows if r['split']=='train'],1e-18)),bins=25); ax.set(xlabel='log10 '+key,ylabel='Training operators');fig.tight_layout();fig.savefig(out/(key+'.png'));plt.close(fig)
    summary=dict(stage='EC04A2B3B2A',study=s['study'],operators=len(rows),primary_targets=len(X),splits=dict(splits),target_dimension=Y.shape[1],numerical_pass=passed,training_dataset_ready=passed and s['study']=='expanded' and s['fidelity_gate'],failed=sum(not r['pass'] for r in rows),train_max={k:max(r[k] for r in rows if r['split']=='train') for k in ('condition','basis_projector','log_reconstruction','chol_reconstruction')})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(out/'EC04A2B3B2A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ('.csv','.json','.png'):z.write(p,p.name)
    print(json.dumps(summary,indent=2)); require(passed,'operator audit failed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
