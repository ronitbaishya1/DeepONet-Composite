import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
import EC04A2B3A0_operator_convergence as fe
from EC04A2B3A1A_randomized_dataset import fields
from EC04A2B3A1P3_coupling import incidence,mass,transfer,enrich
from EC04A3A_learned_coupling import archive,loads,MODELS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(z,key):
    with np.load(io.BytesIO(z.read(key)),allow_pickle=False) as d:return dict(d)
def main():
    ap=argparse.ArgumentParser()
    for k in ['previous','dataset','out']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--study',choices=['check','standard'],required=True);a=ap.parse_args()
    o=a.out;fe.require(not o.exists() or not any(o.iterdir()),'protected output')
    (o/'operators').mkdir(parents=True);rows=[];aud=[]
    with archive(a.previous,'EC04A2B3B1AR3B_results.zip') as z:
        fe.require(json.loads(z.read('summary.json'))['study']=='standard','AR2 standard required')
        p=read(z,'predictions.npz')
    ix={str(k):i for i,k in enumerate(p['ids'])}
    models=['70_ridge_0']+[f'70_{m}_{s}' for m in ['cnn','gnn','ec_gnn','shuffled_gnn','mlp'] for s in [11,23,37]]
    if a.study=='check':models=models[:1]+[f'70_{m}_11' for m in ['cnn','gnn','ec_gnn','shuffled_gnn','mlp']]
    with archive(a.dataset,'EC04A2B3A1A_results.zip') as z:
        groups=[g for g in json.loads(z.read('manifest.json')) if g['split']=='test' and g['paired']]
        if a.study=='check':groups=groups[:1]
        for g in groups:
            rid=g['realization']; n=256
            exact=[read(z,f'operators/{rid}_{side}_{n}_5_q3.npz')['K_c'] for side in (0,1)]
            for side in (0,1):
                j=ix[f'{rid}_{side}_{n}'];fe.require(fe.rel(p['reference'][j],exact[side])<1e-12,'prediction mismatch')
                fs=1-side
                original=fe.material
                try:
                    fe.material=lambda x,y,key:fields(x,y,g['parameters'])[1]
                    # Same volume mesh as cached operators; all traces regenerated in one factorization.
                    fine=fe.run_one(rid,fs,n,[5,9,17],o,aud,[])
                finally:fe.material=original
                fe.require(fe.rel(fine[5][0],exact[fs])<1e-10,'regenerated operator mismatch')
                for m in (5,9,17):
                    F=fine[m][0];N=exact[side];s=np.linspace(0,1,m);t=np.linspace(0,1,5)
                    P=transfer(s,t);V=np.kron(P,np.eye(2));D=incidence(s);Dt=incidence(t)
                    commute=np.linalg.norm(Dt@P-Dt@P@np.linalg.pinv(D)@D)
                    M=np.kron(mass(s),np.eye(2));G=M+.08**2*np.kron(D.T@np.diag(1/np.diff(s))@D,np.eye(2))
                    for load,bc in loads().items():
                        # Preserve the original five-node piecewise linear exterior BC.
                        bf=fe.projection(s,t)@bc[fs];bn=bc[side]
                        def system(A):
                            return F[:2*m,:2*m]+V.T@A[:10,:10]@V,F[:2*m,2*m:]@bf+V.T@A[:10,10:]@bn
                        K,g0=system(N);u0=np.linalg.solve(K,-g0)
                        def response(A,u):
                            x=np.r_[u,bf];y=np.r_[V@u,bn];f=F@x;h=A@y
                            return np.r_[f[2*m:],h[10:]],.5*(x@f+y@h),f[:2*m],h[:10]
                        f0,e0,_,_=response(N,u0)
                        for model in ['exact']+models:
                            A=N if model=='exact' else p[model][j]
                            H,h=system(A);full=np.linalg.solve(H,-h)
                            for rank in [2*m]:
                                if rank>2*m:continue
                                if rank==2*m:u=full;Z=np.eye(2*m)
                                else:u,Z=enrich(H,h,M,G,s,rank)
                                f,e,ff,fn=response(A,u)
                                work=abs((V@u)@fn-u@(V.T@fn))/max(np.linalg.norm(V@u)*np.linalg.norm(fn),1e-30)
                                rows.append(dict(realization=rid,learned_side=side,trace_nodes=m,load=load,model=model,rank=rank,
                                    trace_error=fe.rel(u,u0),exterior_reaction_error=fe.rel(f,f0),energy_error=abs(e-e0)/max(abs(e0),1e-30),
                                    enrichment_error=fe.rel(u,full),physical_balance=np.linalg.norm(K@u+g0)/max(np.linalg.norm(g0),1e-30),
                                    physical_balance_absolute=np.linalg.norm(K@u+g0),projected_balance=np.linalg.norm(Z.T@(H@u+h))/max(np.linalg.norm(Z.T@h),1e-30),
                                    commuting=commute,work=work,min_eigenvalue=np.linalg.eigvalsh(H)[0]))
            print(rid,'complete',flush=True)
    fe.csvout(o/'comparison.csv',rows);fe.csvout(o/'operator_audit.csv',aud)
    for key in ['trace_error','exterior_reaction_error','physical_balance','enrichment_error']:
        for model in ['exact']+models:
            plt.plot([5,9,17],[100*np.mean([r[key] for r in rows if r['model']==model and r['trace_nodes']==m and r['rank']==2*m]) for m in [5,9,17]],'-o',label=model)
        plt.xlabel('FE trace nodes');plt.ylabel(key+' (%)');plt.legend(fontsize=5,ncol=2);plt.tight_layout();plt.savefig(o/(key+'.png'));plt.close()
    summary=dict(study=a.study,cases=len(rows),groups=len(groups),numerical_pass=all(r['projected_balance']<1e-8 and r['commuting']<1e-10 and r['work']<1e-10 and r['min_eigenvalue']>0 for r in rows) and all(r['numerical_pass'] for r in aud),scope='256 mesh, cached learned five-node operators, matched nonmatching FE control; no fine matching reference')
    (o/'summary.json').write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(o/'EC04A3C_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in o.rglob('*'):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(summary)
if __name__=='__main__':main()
