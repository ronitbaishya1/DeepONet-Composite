import argparse,io,json,zipfile,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from pydec import simplicial_complex
from pydec.fem.innerproduct import whitney_innerproduct
import EC04A2B3A1P3_coupling as p
import EC04A2B3A0_operator_convergence as fe
import matplotlib.pyplot as plt
def main():
 a=argparse.ArgumentParser();a.add_argument('--study',choices=['check','standard'],required=True);a.add_argument('--metric',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a=a.parse_args()
 o=a.out;assert not o.exists() or not any(o.iterdir());(o/'operators').mkdir(parents=True)
 path=a.metric/'EC01CB_results.zip' if a.metric.is_dir() else a.metric
 graphs=[]
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  for name in z.namelist():
   if name.endswith('guarded_compact.npz'):
    d=dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False));graphs.append((Path(name).stem,d))
 if not graphs: raise ValueError('No guarded_compact graphs found')
 if a.study=='check':
  graphs=[(name,d) for name,d in graphs if name=='K11_Z8_guarded_compact']
  if not graphs: raise ValueError('K11_Z8 check graph missing')
 rows=[];audits=[];metrics=[]
 for ns,nt in ([(5,9)] if a.study=='check' else [(5,9),(9,5),(9,17)]):
  s=np.linspace(0,1,ns);t=np.linspace(0,1,nt);V=np.kron(p.transfer(s,t),np.eye(2));M=p.mass(s);B=p.incidence(s)
  sc=simplicial_complex((s[:,None],np.c_[np.arange(ns-1),np.arange(1,ns)]))
  lo=np.argsort(np.asarray(sc[0].simplices).ravel());hi=np.argsort(np.asarray(sc[1].simplices).min(1))
  W0=whitney_innerproduct(sc,0).toarray()[np.ix_(lo,lo)]
  W1=whitney_innerproduct(sc,1).toarray()[np.ix_(hi,hi)]
  assert np.max(abs(W0-M))<1e-9 and np.max(abs(W1-np.diag(1/np.diff(s))))<1e-9
  controls={'P1':M+.08**2*B.T@np.diag(1/np.diff(s))@B,'Whitney':W0+.08**2*B.T@W1@B,'DEC':np.diag(M.sum(1))+.08**2*B.T@np.diag(1/np.diff(s))@B}
  for field in (['uniform'] if a.study=='check' else list(fe.FIELDS)):
   n=16 if a.study=='check' else 64
   L=fe.run_one(field,0,n,[ns],o,audits,[])[ns][0];R=fe.run_one(field,1,n,[nt],o,audits,[])[nt][0]
   K=L[:2*ns,:2*ns]+V.T@R[:2*nt,:2*nt]@V
   for name,d in graphs:
    xy=d['coords'];y=(xy[:,1]-xy[:,1].min())/np.ptp(xy[:,1]);J=fe.projection(y,s)[::2,::2];e=d['edges'].astype(int);w=d['weights'];m=d['mass'];DJ=J[e[:,1]]-J[e[:,0]]
    # Normalize mass and affine derivative energy separately to unit trace length.
    A=J.T@(m[:,None]*J)/m.sum();H=DJ.T@(w[:,None]*DJ);scale=s@H@s
    if scale<=0:raise ValueError('nonpositive affine graph energy')
    H/=scale;G=A+.08**2*H
    eig=np.linalg.eigvalsh(G); rank_J=int(np.linalg.matrix_rank(J)); valid=bool(rank_J==ns and eig[0]>1e-10*max(abs(eig[-1]),1e-30))
    metrics.append(dict(extension_rank=rank_J,metric_valid=valid,graph=name,ns=ns,nt=nt,field=field,candidate_pass=bool(d['candidate_pass']),min_metric=float(np.linalg.eigvalsh(G).min()),constant_error=float(np.linalg.norm(H@np.ones(ns))),affine_energy=float(s@H@s)))
    if not valid:continue
    for j in ([1] if a.study=='check' else [1,2,3,4]):
     l=np.c_[.001*np.sin(j*np.pi*s),.0005*np.cos(j*np.pi*s)].ravel();r=np.c_[.0007*np.cos(j*np.pi*t),.0004*np.sin(j*np.pi*t)].ravel()
     g=L[:2*ns,2*ns:]@l+V.T@R[:2*nt,2*nt:]@r;full=solve(K,-g,assume_a='pos')
     def response(u):
      ul=np.r_[u,l];ur=np.r_[V@u,r];return np.r_[(L@ul)[:2*ns],(R@ur)[:2*nt]],.5*(ul@L@ul+ur@R@ur)
     f0,E0=response(full)
     for method,metric in dict(controls,Approach_C=G).items():
      for rank in [4,6,8,10]:
       st=time.perf_counter();u,Z=p.enrich(K,g,np.kron(M,np.eye(2)),np.kron(metric,np.eye(2)),s,rank);elapsed=time.perf_counter()-st
       f,E=response(u);rows.append(dict(graph=name,candidate_pass=bool(d['candidate_pass']),field=field,ns=ns,nt=nt,load=j,rank=rank,method=method,trace_error=fe.rel(u,full),reaction_error=fe.rel(f,f0),energy_error=abs(E-E0)/max(abs(E0),1e-30),projected_balance=float(np.linalg.norm(Z.T@(K@u+g))/max(np.linalg.norm(g),1e-30)),seconds=elapsed))
 fe.csvout(o/'metric_audit.csv',metrics);fe.csvout(o/'operator_audit.csv',audits)
 if not rows: raise RuntimeError('No admissible induced metrics; inspect metric_audit.csv')
 fe.csvout(o/'comparison.csv',rows)
 for key in ['trace_error','reaction_error','energy_error']:
  for method in ['P1','Whitney','DEC','Approach_C']:
   plt.plot([4,6,8,10],[np.mean([r[key] for r in rows if r['method']==method and r['rank']==k])*100 for k in [4,6,8,10]],'-o',label=method)
  plt.yscale('log');plt.legend();plt.ylabel(key+' (%)');plt.xlabel('rank');plt.tight_layout();plt.savefig(o/(key+'.png'));plt.close()
 (o/'summary.json').write_text(json.dumps(dict(cases=len(rows),graphs=len(graphs),valid_metrics=sum(r['metric_valid'] for r in metrics),skipped_metrics=sum(not r['metric_valid'] for r in metrics),numerical_pass=all(r['numerical_pass'] for r in audits) and all(r['projected_balance']<1e-8 for r in rows),scope='archived bulk metric induced by constant-through-width extension, normalized mass and affine energy; uniform trace meshes; DEC diagonal 1D analytical equivalent; not full bulk solver'),indent=2))
 with zipfile.ZipFile(o/'EC04A2B3A1P4_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in o.rglob('*'):
   if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
if __name__=='__main__':main()
