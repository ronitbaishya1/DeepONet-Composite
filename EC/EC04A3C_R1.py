"""Replay A3C with AR3C multiscale predictions; no training or FE assembly."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def archive(p,name):
    z=zipfile.ZipFile(p/name if p.is_dir() else p)
    require(z.testzip() is None,'Corrupt archive');return z
def read(z,k):
    with np.load(io.BytesIO(z.read(k)),allow_pickle=False) as d:return dict(d)
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def basis(x,s):return np.column_stack([np.interp(x,s,v) for v in np.eye(len(s))])
def transfer(s,t):
    M=np.zeros((len(t),len(t)));C=np.zeros((len(t),len(s)));q,w=np.polynomial.legendre.leggauss(3);knots=np.unique(np.r_[s,t])
    for a,b in zip(knots[:-1],knots[1:]):
        x=(a+b)/2+(b-a)/2*q;J=basis(x,t);I=basis(x,s);v=w*(b-a)/2
        M+=J.T@(v[:,None]*J);C+=J.T@(v[:,None]*I)
    return np.linalg.solve(M,C)
def loads():
    s=np.linspace(0,1,5)
    return {'affine':(np.c_[.001*s,.0005*s].ravel(),np.c_[.001+.0002*s,-.0003*s].ravel()),'smooth':(np.c_[.001*np.sin(np.pi*s),.0005*np.cos(np.pi*s)].ravel(),np.c_[.0007*np.cos(np.pi*s),.0004*np.sin(np.pi*s)].ravel()),'localized':(np.c_[.001*np.exp(-((s-.3)/.18)**2),.0004*s].ravel(),np.c_[.0007*np.exp(-((s-.7)/.2)**2),-.0004*s].ravel()),'bending':(np.c_[.001*(s-.5),.0005*s**2].ravel(),np.c_[-.001*(s-.5),.0008*s**2].ravel())}
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser()
    for k in ['ar3b','ar3c','coupling','dataset','out']:ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--study',choices=['check','standard'],required=True);a=ap.parse_args();o=a.out
    require(not o.exists() or not any(o.iterdir()),'Protected output directory')
    with archive(a.ar3b,'EC04A2B3B1AR3B_results.zip') as zb,archive(a.ar3c,'EC04A2B3B1AR3C_results.zip') as zc,archive(a.coupling,'EC04A3C_results.zip') as zf,archive(a.dataset,'EC04A2B3A1A_results.zip') as zd:
        for z in [zb,zc,zf]:
            su=json.loads(z.read('summary.json'));require(su['study']=='standard' and su['numerical_pass'],'Standard numerical pass required')
        p=[read(z,'predictions.npz') for z in [zb,zc]];ix=[{str(k):i for i,k in enumerate(d['ids'])} for d in p]
        old=list(csv.DictReader(io.StringIO(zf.read('comparison.csv').decode()))); audits=list(csv.DictReader(io.StringIO(zf.read('operator_audit.csv').decode())))
        lookup={(r['realization'],int(r['learned_side']),int(r['trace_nodes']),r['load'],r['model']):r for r in old}
        audit={(r['field'],int(r['side']),int(r['trace_nodes'])):r for r in audits}
        groups=[g for g in json.loads(zd.read('manifest.json')) if g['split']=='test' and g['paired']];require(len(groups)==10,'Expected ten paired test groups')
        if a.study=='check':groups=groups[:1]
        seeds=[11] if a.study=='check' else [11,23,37];models=[('exact',0,0),('ridge',0,0)]+[(m,s,k) for k,ms in [(0,['cnn','gnn','ec_gnn']),(1,['multiscale_gnn','ec_multiscale_gnn'])] for m in ms for s in seeds]
        rows=[];replay=[]
        for group in groups:
            rid=group['realization']
            for side in (0,1):
                fs=1-side;key=f'{rid}_{side}_256';N=read(zd,f'operators/{key}_5_q3.npz')['K_c'];j=[i[key] for i in ix]
                for k in (0,1):require(rel(p[k]['reference'][j[k]],N)<1e-12,'Reference mismatch')
                require(rel(p[0]['70_ridge_0'][j[0]],p[1]['70_ridge_0'][j[1]])<1e-10,'Ridge baseline mismatch')
                for m in (5,9,17):
                    require(audit[rid,fs,m]['numerical_pass']=='True','FE audit failed');F=read(zf,f'operators/{rid}_{fs}_256_{m}_q3.npz')['K_c']
                    if m==5:require(rel(F,read(zd,f'operators/{rid}_{fs}_256_5_q3.npz')['K_c'])<1e-10,'FE replay mismatch')
                    s=np.linspace(0,1,m);t=np.linspace(0,1,5);P=transfer(s,t);V=np.kron(P,np.eye(2));D=np.diff(np.eye(m),axis=0);Dt=np.diff(np.eye(5),axis=0);commute=np.linalg.norm(Dt@P-Dt@P@np.linalg.pinv(D)@D)
                    for load,bc in loads().items():
                        bf=np.kron(basis(s,t),np.eye(2))@bc[fs];bn=bc[side]
                        def system(A):return F[:2*m,:2*m]+V.T@A[:10,:10]@V,F[:2*m,2*m:]@bf+V.T@A[:10,10:]@bn
                        def response(A,u):
                            x=np.r_[u,bf];y=np.r_[V@u,bn];f=F@x;h=A@y;return np.r_[f[2*m:],h[10:]],.5*(x@f+y@h),h[:10],f[:2*m]
                        K,g=system(N);u0=np.linalg.solve(K,-g);f0,e0,_,_=response(N,u0)
                        for model,seed,k in models:
                            name='exact' if model=='exact' else f'70_{model}_{seed}';A=N if model=='exact' else p[k][name][j[k]];H,h=system(A);u=np.linalg.solve(H,-h);f,e,fn,ff=response(A,u);fp,ep,fnphys,ffphys=response(N,u);r=K@u+g
                            row=dict(realization=rid,family=group['parameters']['family'],learned_side=side,trace_nodes=m,load=load,model=model,seed=seed,trace_error=rel(u,u0),exterior_reaction_error=rel(f,f0),energy_error=abs(e-e0)/max(abs(e0),1e-30),physical_reaction_error=rel(fp,f0),physical_energy_error=abs(ep-e0)/max(abs(e0),1e-30),physical_balance=np.linalg.norm(r)/max(np.linalg.norm(g),1e-30),physical_balance_absolute=np.linalg.norm(r),physical_balance_force_scaled=np.linalg.norm(r)/max(np.linalg.norm(ffphys)+np.linalg.norm(V.T@fnphys),1e-30),projected_balance=np.linalg.norm(H@u+h)/max(np.linalg.norm(h),1e-30),commuting=commute,work=abs((V@u)@fn-u@(V.T@fn))/max(np.linalg.norm(V@u)*np.linalg.norm(fn),1e-30),min_eigenvalue=np.linalg.eigvalsh(H)[0]);rows.append(row)
                            if k==0:
                                prior=lookup[rid,side,m,load,name];err=max(abs(row[q]-float(prior[q])) for q in ['trace_error','exterior_reaction_error','energy_error','physical_balance','physical_balance_absolute']);replay.append(err)
            print(rid,'complete',flush=True)
    require(max(replay)<1e-8,'Prior A3C replay mismatch');o.mkdir(parents=True,exist_ok=True);write(o/'comparison.csv',rows)
    metrics=['trace_error','exterior_reaction_error','energy_error','physical_balance','physical_balance_absolute','physical_balance_force_scaled','physical_reaction_error','physical_energy_error'];names=list(dict.fromkeys(r['model'] for r in rows));agg=[]
    for model in names:
        for m in (0,5,9,17):
            rr=[r for r in rows if r['model']==model and (m==0 or r['trace_nodes']==m)];agg.append(dict(model=model,trace_nodes=m,count=len(rr),**{q:float(np.mean([r[q] for r in rr])) for q in metrics}))
    write(o/'aggregate.csv',agg)
    for q in metrics:
        for model in names:
            plt.plot([5,9,17],[next(r[q] for r in agg if r['model']==model and r['trace_nodes']==m)*(1 if q.endswith('absolute') else 100) for m in (5,9,17)],'-o',label=model)
        plt.xlabel('FE trace nodes');plt.ylabel(q+('' if q.endswith('absolute') else ' (%)'));plt.legend(fontsize=7);plt.tight_layout();plt.savefig(o/(q+'.png'),dpi=160);plt.close()
    passed=all(all(np.isfinite(r[q]) for q in metrics) and r['projected_balance']<1e-8 and r['commuting']<1e-10 and r['work']<1e-10 and r['min_eigenvalue']>0 for r in rows)
    summary=dict(study=a.study,cases=len(rows),groups=len(groups),numerical_pass=passed,prior_replay_max_abs=max(replay),prior_replay_count=len(replay),scope='Cached audited A3C FE operators; same mortar FE-FE reference; no new FE assembly, PyDEC execution, training or fine matching reference')
    (o/'summary.json').write_text(json.dumps(summary,indent=2));
    with zipfile.ZipFile(o/'EC04A3C_R1_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in o.iterdir():
            if f.is_file() and f.suffix!='.zip':z.write(f,f.name)
    print(summary);require(passed,'Numerical gate failed')
if __name__=='__main__':main()
