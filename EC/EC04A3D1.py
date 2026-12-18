"""Exact-residual oracle; not a deployable correction."""
import argparse,json,zipfile,csv,io
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from EC04A3C_R1 import archive,read,rel,basis,transfer,loads,write,require

def main():
 p=argparse.ArgumentParser()
 for k in ['ar3b','ar3c','coupling','dataset','out']:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--study',choices=['check','standard'],required=True);a=p.parse_args();o=a.out
 require(not o.exists() or not any(o.iterdir()),'Protected output directory')
 rows=[]
 with archive(a.ar3b,'EC04A2B3B1AR3B_results.zip') as zb,archive(a.ar3c,'EC04A2B3B1AR3C_results.zip') as zc,archive(a.coupling,'EC04A3C_results.zip') as zf,archive(a.dataset,'EC04A2B3A1A_results.zip') as zd:
  for z in (zb,zc,zf):
   s=json.loads(z.read('summary.json'));require(s['study']=='standard' and s['numerical_pass'],'Invalid source')
  b,c=[read(z,'predictions.npz') for z in (zb,zc)];ix=[{str(v):i for i,v in enumerate(d['ids'])} for d in (b,c)]
  audits={(r['field'],int(r['side']),int(r['trace_nodes'])):r for r in csv.DictReader(io.StringIO(zf.read('operator_audit.csv').decode()))}
  groups=[g for g in json.loads(zd.read('manifest.json')) if g['split']=='test' and g['paired']];require(len(groups)==10,'Expected ten groups')
  if a.study=='check':groups=groups[:1]
  models=[('ridge',0,b,ix[0])]+[(m,s,c,ix[1]) for m in ('multiscale_gnn','ec_multiscale_gnn') for s in ([11] if a.study=='check' else [11,23,37])]
  for group in groups:
   rid=group['realization']
   for side in (0,1):
    fs=1-side;key=f'{rid}_{side}_256';N=read(zd,f'operators/{key}_5_q3.npz')['K_c']
    for m in (5,9,17):
     require(audits[rid,fs,m]['numerical_pass']=='True','FE audit failed');F=read(zf,f'operators/{rid}_{fs}_256_{m}_q3.npz')['K_c'];s=np.linspace(0,1,m);t=np.linspace(0,1,5);V=np.kron(transfer(s,t),np.eye(2));D=np.diff(np.eye(m),axis=0);h=1/(m-1);mass=np.full(m,h);mass[[0,-1]]*=.5;G=np.kron(np.diag(mass)+.08**2/h*D.T@D,np.eye(2))
     for load,bc in loads().items():
      bf=np.kron(basis(s,t),np.eye(2))@bc[fs];bn=bc[side]
      def system(A):return F[:2*m,:2*m]+V.T@A[:10,:10]@V,F[:2*m,2*m:]@bf+V.T@A[:10,10:]@bn
      def response(A,u):
       x=np.r_[u,bf];y=np.r_[V@u,bn];f=F@x;v=A@y;return np.r_[f[2*m:],v[10:]],.5*(x@f+y@v)
      K,g=system(N);u0=np.linalg.solve(K,-g);f0,e0=response(N,u0)
      for model,seed,data,idx in models:
       j=idx[key];require(rel(data['reference'][j],N)<1e-12,'Reference mismatch');A=data[f'70_{model}_{seed}'][j];H,q=system(A);initial=np.linalg.solve(H,-q)
       for method,M in [('learned',H),('ec_metric',G),('exact',K)]:
        require(np.linalg.eigvalsh(M)[0]>0,'Nonpositive metric');u=initial.copy();alpha=0.
        for it in range(6):
         r=K@u+g;f,e=response(A,u);fp,ep=response(N,u);err=u-u0;dual=np.sqrt(max(0,r@np.linalg.solve(G,r)));en=float(.5*err@K@err)
         rows.append(dict(realization=rid,family=group['parameters']['family'],side=side,trace_nodes=m,load=load,model=model,seed=seed,method=method,iteration=it,alpha=alpha,trace_error=rel(u,u0),reaction_error=rel(f,f0),energy_error=abs(e-e0)/max(abs(e0),1e-30),physical_reaction_error=rel(fp,f0),physical_energy_error=abs(ep-e0)/max(abs(e0),1e-30),physical_balance=np.linalg.norm(r)/max(np.linalg.norm(g),1e-30),dual_residual=dual,energy_gap=en,learned_balance=np.linalg.norm(H@u+q)/max(np.linalg.norm(q),1e-30)))
         d=-np.linalg.solve(M,r);den=d@K@d;alpha=float(-r@d/den) if den>1e-28 else 0.;u+=alpha*d
   print(rid,'complete',flush=True)
 o.mkdir(parents=True,exist_ok=True);write(o/'comparison.csv',rows)
 metrics=['trace_error','reaction_error','energy_error','physical_reaction_error','physical_energy_error','physical_balance','dual_residual','energy_gap','learned_balance'];agg=[]
 for model in ('ridge','multiscale_gnn','ec_multiscale_gnn'):
  for method in ('learned','ec_metric','exact'):
   for it in range(6):
    rr=[r for r in rows if r['model']==model and r['method']==method and r['iteration']==it];agg.append(dict(model=model,method=method,iteration=it,count=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
 write(o/'aggregate.csv',agg)
 for k in metrics:
  for model in ('ridge','multiscale_gnn','ec_multiscale_gnn'):
   for method in ('learned','ec_metric','exact'):
    rr=[r for r in agg if r['model']==model and r['method']==method];plt.plot([r['iteration'] for r in rr],[max(r[k],1e-16) for r in rr],'-o',label=model+' '+method)
  plt.yscale('log');plt.xlabel('Correction iteration');plt.ylabel(k);plt.legend(fontsize=6);plt.tight_layout();plt.savefig(o/(k+'.png'),dpi=150);plt.close()
 oracle=max(r['trace_error'] for r in rows if r['method']=='exact' and r['iteration']==1);monotone=all(rows[i]['energy_gap']<=rows[i-1]['energy_gap']+1e-12 for i in range(1,len(rows)) if rows[i]['iteration']>0);passed=oracle<1e-9 and monotone and all(np.isfinite(r[k]) for r in rows for k in metrics)
 summary=dict(study=a.study,rows=len(rows),oracle_one_step_max=oracle,energy_monotone=monotone,numerical_pass=passed,scope='Exact residual and exact line search for all methods; normalized P1 metric ell=.08; cached operators; not deployable')
 (o/'summary.json').write_text(json.dumps(summary,indent=2));
 with zipfile.ZipFile(o/'EC04A3D1_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in o.iterdir():
   if f.suffix!='.zip':z.write(f,f.name)
 print(summary);require(passed,'Numerical gate failed')
if __name__=='__main__':main()
