"""Held-out structure-preserving coarse operator correction; reuse EC Q4 solver."""
import argparse,json,csv,zipfile,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sym(a): return (a+a.T)/2

def spectral(a,fn):
    w,v=eigh(sym(a)); return sym((v*fn(w))@v.T)

def root(a):
    if eigh(a,eigvals_only=True)[0]<=0: raise ValueError('Nonpositive reduced operator')
    return spectral(a,np.sqrt)

def rel(a,b): return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))

def fit(x,y,lam):
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-12]=1
    z=(x-mu)/sd; ym=y.mean(0)
    w=np.linalg.solve(z@z.T+lam*np.eye(len(z)),y-ym)
    return lambda t: ((t-mu)/sd)@z.T@w+ym

def write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    from EC04A3C_R1 import archive,read,basis,transfer,loads
    import EC04A2B3A0_operator_convergence as fe
    from EC04A2B3A1A_randomized_dataset import fields
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','standard'],required=True)
    for k in ['dataset','coupling','ar3c','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();o=a.out
    if o.exists() and any(o.iterdir()):raise ValueError('Protected nonempty output')
    (o/'operators').mkdir(parents=True,exist_ok=True);(o/'plots').mkdir()
    aud=[]; data=[]; rows=[]; op=[]; tuning=[]; tri=np.triu_indices(17)
    with archive(a.dataset,'EC04A2B3A1A_results.zip') as zd, archive(a.coupling,'EC04A3C_results.zip') as zf, archive(a.ar3c,'EC04A2B3B1AR3C_results.zip') as zp:
        groups=json.loads(zd.read('manifest.json')); pred=read(zp,'predictions.npz'); ix={str(v):i for i,v in enumerate(pred['ids'])}
        if a.study=='check':
            groups=[g for g in groups if g['parameters']['family']=='uniform'];groups=[g for g in groups if g['split']=='train'][:3]+[g for g in groups if g['split']=='validation'][:2]+[g for g in groups if g['split']=='test' and g['paired']][:1]
        for g in groups:
            rid=g['realization']; par=g['parameters'];
            for side in (0,1):
                key=f'{rid}_{side}_256'; ref=read(zd,f'operators/{key}_5_q3.npz'); Q=ref['Q']; N=ref['K_c']; R=ref['rigid']; B={}; times={}
                old=fe.material
                try:
                    fe.material=lambda x,y,k:fields(x,y,par)[1]
                    for n in (8,16,32):
                        t=time.perf_counter();B[n]=fe.run_one(rid,side,n,[5],o,aud,[],order=3)[5][0];times[n]=time.perf_counter()-t
                        if not aud[-1]['numerical_pass']:raise ValueError('FE audit failed')
                finally:fe.material=old
                # Q is geometric only; check that its null space is correct.
                if rel(Q.T@Q,np.eye(17))>1e-10 or np.linalg.norm(Q.T@R)>1e-9:raise ValueError('Invalid geometric basis')
                data.append(dict(rid=rid,side=side,split=g['split'],paired=g['paired'],family=par['family'],Q=Q,N=N,R=R,B=B,times=times,key=key))
            print('assembled',rid,flush=True)
        # Learn in a common global coordinate representation to avoid arbitrary Q basis signs.
        def features(d,n):
            B=d['B'][n]; scale=np.linalg.norm(B); return np.r_[B[np.triu_indices(20)]/scale,np.log(scale),d['side']]
        def target(d,n):
            Q=d['Q']; A=sym(Q.T@d['B'][n]@Q); H=root(A); J=np.linalg.inv(H); T=spectral(J@(Q.T@d['N']@Q)@J,np.log); return (Q@T@Q.T)[np.triu_indices(20)]
        def corrected(d,n,predict):
            Q=d['Q']; A=sym(Q.T@d['B'][n]@Q); H=root(A); v=predict(features(d,n)); T=np.zeros((20,20)); ij=np.triu_indices(20);T[ij]=v;T=T+T.T-np.diag(T.diagonal()); E=spectral(Q.T@T@Q,lambda w:np.exp(np.clip(w,-2,2)));return sym(Q@H@E@H@Q.T)
        def extrap(d,n):
            Q=d['Q']; A=sym(Q.T@d['B'][n]@Q); H=root(A); J=np.linalg.inv(H); C=sym(Q.T@d['B'][2*n]@Q); T=spectral(J@C@J,np.log);return sym(Q@H@spectral(T,lambda w:np.exp(np.clip(4*w/3,-2,2)))@H@Q.T)
        train=[d for d in data if d['split']=='train']; val=[d for d in data if d['split']=='validation']; test=[d for d in data if d['split']=='test' and d['paired']]
        if not train or not val or not test:raise ValueError('Missing split')
        assert not ({d['rid'] for d in train}&{d['rid'] for d in test})
        for n in (8,16,32):
            x=np.array([features(d,n) for d in train]);y=np.array([target(d,n) for d in train]); candidates=[]
            for lam in (.01,.1,1.,10.,100.):
                f=fit(x,y,lam); score=float(np.mean([rel(corrected(d,n,f),d['N']) for d in val])); candidates.append((score,lam));tuning.append(dict(mesh=n,lambda_=lam,validation_error=score))
            score,lam=min(candidates); f=fit(x,y,lam)
            for d in test:
                N=d['N']; Q=d['Q']; R=d['R']; side=d['side'];rid=d['rid'];j=ix[d['key']]
                if rel(pred['reference'][j],N)>1e-12:raise ValueError('Reference mismatch')
                methods={'coarse':d['B'][n],'corrected':corrected(d,n,f),'coarse32':d['B'][32],'mgnn':pred['70_multiscale_gnn_11'][j]}
                if n<32:methods['extrapolation']=extrap(d,n)
                for name,A in methods.items():
                    eig=float(eigh(sym(Q.T@A@Q),eigvals_only=True)[0]); rigid=float(np.linalg.norm(A@R)/max(np.linalg.norm(A)*np.linalg.norm(R),1e-30)); symmetry=rel(A,A.T)
                    op.append(dict(realization=rid,family=d['family'],side=side,mesh=n,method=name,operator_error=rel(A,N),rigid_error=rigid,symmetry=symmetry,min_reduced_eigenvalue=eig,numerical_pass=bool(eig>0 and rigid<1e-9 and symmetry<1e-9),coarse_build_s=d['times'][n]))
                    for m in (5,9,17):
                        F=read(zf,f'operators/{rid}_{1-side}_256_{m}_q3.npz')['K_c'];s=np.linspace(0,1,m);t=np.linspace(0,1,5);V=np.kron(transfer(s,t),np.eye(2))
                        for load,bc in loads().items():
                            bf=np.kron(basis(s,t),np.eye(2))@bc[1-side];bn=bc[side]
                            def system(C):return F[:2*m,:2*m]+V.T@C[:10,:10]@V,F[:2*m,2*m:]@bf+V.T@C[:10,10:]@bn
                            def response(C,u):
                                x=np.r_[u,bf];y=np.r_[V@u,bn];f0=F@x;f1=C@y;return np.r_[f0[2*m:],f1[10:]],.5*(x@f0+y@f1)
                            K,g=system(N);u0=np.linalg.solve(K,-g);f0,e0=response(N,u0);H,q=system(A);u=np.linalg.solve(H,-q);ff,ee=response(A,u)
                            rows.append(dict(realization=rid,family=d['family'],side=side,mesh=n,method=name,trace_nodes=m,load=load,trace_error=rel(u,u0),physical_balance=float(np.linalg.norm(K@u+g)/max(np.linalg.norm(g),1e-30)),reaction_error=rel(ff,f0),energy_error=float(abs(ee-e0)/max(abs(e0),1e-30))))
    write(o/'comparison.csv',rows);write(o/'operator_fidelity.csv',op);write(o/'validation.csv',tuning);write(o/'operator_audit.csv',aud)
    agg=[]; metrics=['trace_error','physical_balance','reaction_error','energy_error']; buckets=defaultdict(list)
    for r in rows:buckets[r['mesh'],r['method']].append(r)
    for (n,name),rr in sorted(buckets.items()):agg.append(dict(mesh=n,method=name,count=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in metrics},**{'worst_'+k:max(r[k] for r in rr) for k in metrics}))
    write(o/'aggregate.csv',agg)
    for k in metrics:
        fig,ax=plt.subplots(figsize=(7,4))
        for name in sorted({r['method'] for r in agg}):
            rr=[r for r in agg if r['method']==name];ax.plot([r['mesh'] for r in rr],[100*r[k] for r in rr],'-o',label=name)
        ax.set(xlabel='Coarse mesh elements per axis',ylabel=k+' (%)',xticks=[8,16,32]);ax.legend();fig.tight_layout();fig.savefig(o/'plots'/f'{k}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for name in sorted({r['method'] for r in op}):
        ns=sorted({r['mesh'] for r in op if r['method']==name});ax.plot(ns,[100*np.mean([r['operator_error'] for r in op if r['method']==name and r['mesh']==n]) for n in ns],'-o',label=name)
    ax.set(xlabel='Mesh',ylabel='Operator error (%)');ax.legend();fig.tight_layout();fig.savefig(o/'plots/operator_error.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,2));ax.axis('off'); labels=['Coarse Q4 operator','Rigid-mode reduction','Learn log correction','SPD reconstruction','Hybrid solve']
    for i,label in enumerate(labels):
        ax.text(.1+.2*i,.5,label,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round',fc='white')); 
        if i<4:ax.annotate('',xy=(.24+.2*i,.5),xytext=(.17+.2*i,.5),arrowprops=dict(arrowstyle='->'))
    fig.tight_layout();fig.savefig(o/'plots/method_diagram.png',dpi=150);plt.close(fig)
    summary=dict(stage='EC04A3D2B',study=a.study,train_groups=sorted({d['rid'] for d in train}),validation_groups=sorted({d['rid'] for d in val}),test_groups=sorted({d['rid'] for d in test}),records=len(rows),numerical_pass=all(r['numerical_pass'] for r in op) and all(np.isfinite(r[k]) for r in rows for k in metrics),aggregate=agg)
    (o/'summary.json').write_text(json.dumps(summary,indent=2));
    with zipfile.ZipFile(o/'EC04A3D2B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in list(o.glob('*.csv'))+list(o.glob('*.json'))+list((o/'plots').glob('*.png')):z.write(path,path.relative_to(o))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
