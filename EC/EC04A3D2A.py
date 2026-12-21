"""Coarse learned-side FE residual study, reusing audited EC solvers."""
import argparse, csv, io, json, time, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from EC04A3C_R1 import archive, read, rel, basis, transfer, loads, write, require
import EC04A2B3A0_operator_convergence as fe
from EC04A2B3A1A_randomized_dataset import fields


def solve_path(H,q,C,c,M,steps=5):
    """No reference arguments: correction and line search use C,c only."""
    u=np.linalg.solve(H,-q); out=[(u.copy(),0.)]
    for _ in range(steps):
        r=C@u+c; d=-np.linalg.solve(M,r); den=float(d@C@d)
        alpha=float(-r@d/den) if den>1e-28 else 0.
        u=u+alpha*d; out.append((u.copy(),alpha))
    return out


def main():
    p=argparse.ArgumentParser()
    for k in ['ar3b','ar3c','coupling','dataset','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--study',choices=['check','standard'],required=True)
    a=p.parse_args(); o=a.out
    require(not o.exists() or not any(o.iterdir()),'Protected output directory')
    (o/'operators').mkdir(parents=True,exist_ok=True); (o/'plots').mkdir()
    rows=[]; aud=[]; fidelity=[]; levels=[8,16,32]
    with archive(a.ar3b,'EC04A2B3B1AR3B_results.zip') as zb, archive(a.ar3c,'EC04A2B3B1AR3C_results.zip') as zc, archive(a.coupling,'EC04A3C_results.zip') as zf, archive(a.dataset,'EC04A2B3A1A_results.zip') as zd:
        for z in (zb,zc,zf):
            s=json.loads(z.read('summary.json')); require(s['study']=='standard' and s['numerical_pass'],'Invalid source')
        b,c=[read(z,'predictions.npz') for z in (zb,zc)]; ix=[{str(v):i for i,v in enumerate(d['ids'])} for d in (b,c)]
        audits={(r['field'],int(r['side']),int(r['trace_nodes'])):r for r in csv.DictReader(io.StringIO(zf.read('operator_audit.csv').decode()))}
        groups=[g for g in json.loads(zd.read('manifest.json')) if g['split']=='test' and g['paired']]; require(len(groups)==10,'Expected ten groups')
        if a.study=='check':groups=groups[:1]
        models=[('ridge',0,b,ix[0])]+[(m,s,c,ix[1]) for m in ('multiscale_gnn','ec_multiscale_gnn') for s in ([11] if a.study=='check' else [11,23,37])]
        for group in groups:
            rid=group['realization']; family=group['parameters']['family']
            for side in (0,1):
                fs=1-side; key=f'{rid}_{side}_256'; N=read(zd,f'operators/{key}_5_q3.npz')['K_c']; coarse={}
                original=fe.material
                try:
                    fe.material=lambda x,y,key:fields(x,y,group['parameters'])[1]
                    for n in levels:
                        t0=time.perf_counter(); C=fe.run_one(rid,side,n,[5],o,aud,[],order=3)[5][0]; elapsed=time.perf_counter()-t0
                        require(aud[-1]['numerical_pass'],'Coarse FE audit failed'); coarse[n]=C
                        fidelity.append(dict(realization=rid,family=family,side=side,mesh=n,operator_error=rel(C,N),coarse_build_s=elapsed))
                finally:fe.material=original
                for m in (5,9,17):
                    require(audits[rid,fs,m]['numerical_pass']=='True','FE audit failed'); F=read(zf,f'operators/{rid}_{fs}_256_{m}_q3.npz')['K_c']
                    s=np.linspace(0,1,m); t=np.linspace(0,1,5); V=np.kron(transfer(s,t),np.eye(2)); D=np.diff(np.eye(m),axis=0); h=1/(m-1); mass=np.full(m,h); mass[[0,-1]]*=.5; G=np.kron(np.diag(mass)+.08**2/h*D.T@D,np.eye(2))
                    for load,bc in loads().items():
                        bf=np.kron(basis(s,t),np.eye(2))@bc[fs]; bn=bc[side]
                        def system(A):return F[:2*m,:2*m]+V.T@A[:10,:10]@V,F[:2*m,2*m:]@bf+V.T@A[:10,10:]@bn
                        def response(A,u):
                            x=np.r_[u,bf]; y=np.r_[V@u,bn]; f=F@x; v=A@y
                            return np.r_[f[2*m:],v[10:]],.5*(x@f+y@v)
                        K,g=system(N); u0=np.linalg.solve(K,-g); f0,e0=response(N,u0)
                        for model,seed,data,idx in models:
                            j=idx[key]; require(rel(data['reference'][j],N)<1e-12,'Reference mismatch'); A=data[f'70_{model}_{seed}'][j]; H,q=system(A)
                            initial=np.linalg.solve(H,-q); r0=K@initial+g
                            for n,B in list(coarse.items())+[(256,N)]:
                                C,c0=system(B); require(np.linalg.eigvalsh(C)[0]>0,'Nonpositive coarse system')
                                floor=rel(np.linalg.solve(C,-c0),u0)
                                for method,M in [('learned',H),('ec_metric',G),('coarse_direct',C)]:
                                    require(np.linalg.eigvalsh(M)[0]>0,'Nonpositive preconditioner')
                                    start=time.perf_counter(); path=solve_path(H,q,C,c0,M); solve_s=time.perf_counter()-start
                                    prev=None
                                    for it,(u,alpha) in enumerate(path):
                                        r=K@u+g; rc=C@u+c0; nr=np.linalg.norm(r); nc=np.linalg.norm(rc); f,e=response(A,u); fp,ep=response(N,u); err=u-u0
                                        gap=float(.5*err@K@err); ce=float(.5*u@C@u+c0@u)
                                        monotone=prev is None or ce<=prev+1e-12*max(1.,abs(prev)); prev=ce
                                        cosine=float(r@rc/(nr*nc)) if min(nr,nc)>1e-14*max(np.linalg.norm(g),1e-30) else None
                                        rows.append(dict(realization=rid,family=family,side=side,trace_nodes=m,load=load,model=model,seed=seed,mesh=n,method=method,iteration=it,alpha=alpha,trace_error=rel(u,u0),physical_balance=nr/max(np.linalg.norm(g),1e-30),coarse_balance=nc/max(np.linalg.norm(c0),1e-30),residual_error=np.linalg.norm(rc-r)/max(nr,1e-30),residual_cosine=cosine,initial_scaled_residual_error=np.linalg.norm(rc-r)/max(np.linalg.norm(r0),1e-30),reaction_error=rel(f,f0),physical_reaction_error=rel(fp,f0),energy_error=abs(e-e0)/max(abs(e0),1e-30),physical_energy_error=abs(ep-e0)/max(abs(e0),1e-30),energy_gap=gap,coarse_energy_monotone=monotone,coarse_solution_floor=floor,solve_s=solve_s))
            print(rid,'complete',flush=True)
    write(o/'comparison.csv',rows); write(o/'operator_audit.csv',aud); write(o/'operator_fidelity.csv',fidelity)
    metrics=['trace_error','physical_balance','coarse_balance','physical_reaction_error','reaction_error','physical_energy_error','energy_error','energy_gap','initial_scaled_residual_error','coarse_solution_floor']
    buckets=defaultdict(list)
    for r in rows:buckets[r['model'],r['mesh'],r['method'],r['iteration']].append(r)
    agg=[]
    for (model,n,method,it),rr in sorted(buckets.items()):
        cos=[r['residual_cosine'] for r in rr if r['residual_cosine'] is not None]
        agg.append(dict(model=model,mesh=n,method=method,iteration=it,count=len(rr),residual_cosine=float(np.mean(cos)) if cos else None,**{k:float(np.mean([r[k] for r in rr])) for k in metrics},worst_trace_error=max(r['trace_error'] for r in rr),worst_physical_balance=max(r['physical_balance'] for r in rr)))
    write(o/'aggregate.csv',agg)
    # Paired per-case improvements, stratified by family, load and trace resolution.
    pairs=defaultdict(dict)
    for r in rows:
        if r['iteration'] in (0,5):pairs[tuple(r[k] for k in ['realization','family','side','trace_nodes','load','model','seed','mesh','method'])][r['iteration']]=r
    strata=defaultdict(list)
    for key,pair in pairs.items():
        x,y=pair[0],pair[5]; strata[key[1],key[3],key[4],key[5],key[7],key[8]].append((x,y))
    detail=[]
    for key,rr in sorted(strata.items()):
        detail.append(dict(zip(['family','trace_nodes','load','model','mesh','method'],key),count=len(rr),trace_reduction=1-sum(y['trace_error'] for x,y in rr)/max(sum(x['trace_error'] for x,y in rr),1e-30),balance_reduction=1-sum(y['physical_balance'] for x,y in rr)/max(sum(x['physical_balance'] for x,y in rr),1e-30),fraction_worsened=float(np.mean([y['physical_balance']>x['physical_balance']+1e-12 for x,y in rr]))))
    write(o/'stratified.csv',detail)
    for metric in metrics[:9]:
        fig,ax=plt.subplots(figsize=(8,5))
        for n in levels+[256]:
            for method in ['learned','ec_metric','coarse_direct']:
                rr=[r for r in agg if r['model']=='multiscale_gnn' and r['mesh']==n and r['method']==method]; ax.plot([r['iteration'] for r in rr],[max(r[metric],1e-16) for r in rr],'-o',label=f'{n} {method}')
        ax.set(yscale='log',xlabel='Correction iteration',ylabel=metric,title='MGNN: coarse residual versus oracle (256)'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(o/'plots'/f'{metric}.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,4))
    for k,metric in enumerate(['operator_error','coarse_build_s']):
        ax[k].boxplot([[r[metric] for r in fidelity if r['mesh']==n] for n in levels]); ax[k].set_xticks([1,2,3],labels=levels); ax[k].set(xlabel='Volume mesh elements per axis',ylabel=metric,yscale='log')
    fig.tight_layout(); fig.savefig(o/'plots'/'coarse_fidelity_cost.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); ax.axis('off')
    for i,label in enumerate(['Known FE + learned initial solution','Mortar transfer V to five-node trace','Coarse Q4 operator + dual transfer V.T','Coarse-only correction and line search','Independent reference evaluation']):
        y=.92-i*.20; ax.text(.5,y,label,ha='center',va='center',bbox=dict(boxstyle='round',fc='white',ec='black'),transform=ax.transAxes)
        if i<4:ax.annotate('',xy=(.5,y-.15),xytext=(.5,y-.05),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->'))
    fig.tight_layout(); fig.savefig(o/'plots'/'method_diagram.png',dpi=140); plt.close(fig)
    oracle=max(r['trace_error'] for r in rows if r['mesh']==256 and r['method']=='coarse_direct' and r['iteration']==1)
    passed=oracle<1e-9 and all(r['coarse_energy_monotone'] and all(np.isfinite(r[k]) for k in metrics) for r in rows)
    summary=dict(stage='EC04A3D2A',study=a.study,rows=len(rows),groups=len(groups),meshes=levels,oracle_one_step_max=oracle,numerical_pass=bool(passed),scope='Coarse volume FE on learned side only; exact known FE side retained; reference used for evaluation and separately labeled mesh=256 oracle. Analytic material fields supplied. No deployment speedup established.',targets=[])
    for n in levels:
        rr=[r for r in agg if r['model']=='multiscale_gnn' and r['mesh']==n and r['method']=='learned']; x,y=rr[0],rr[-1]; tr=1-y['trace_error']/max(x['trace_error'],1e-30); br=1-y['physical_balance']/max(x['physical_balance'],1e-30); cos=x['residual_cosine']; summary['targets'].append(dict(mesh=n,trace_reduction=tr,balance_reduction=br,initial_cosine=cos,proposed_target_pass=bool(tr>=.8 and br>=.9 and cos is not None and cos>=.9)))
    (o/'summary.json').write_text(json.dumps(summary,indent=2));
    with zipfile.ZipFile(o/'EC04A3D2A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f.suffix in {'.csv','.json','.png'}:z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2)); require(passed,'Numerical gate failed')

if __name__=='__main__':main()
