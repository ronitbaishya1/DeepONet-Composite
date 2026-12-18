import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator
import EC04A2B3A0_operator_convergence as fe
from EC04A2B3B1AR2_physics import sensitivity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','standard'],required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 o=a.out;assert not o.exists() or not any(o.iterdir());o.mkdir(parents=True,exist_ok=True)
 path=a.previous/'EC04A2B3A1A_results.zip' if a.previous.is_dir() else a.previous
 rows=[]
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  manifest=json.loads(z.read('manifest.json'));ids=[m['realization'] for m in manifest if m['split']=='train']
  chosen=[sorted(r for r in ids if r.startswith(f+'_'))[0] for f in ['uniform','correlated','independent','localized','remote']]
  if a.study=='check':chosen=chosen[:1]
  for name in sorted(z.namelist()):
   if name.endswith('.npz'):
    rid,s,n,_,_=Path(name).stem.rsplit('_',4)
    if rid in chosen and int(n)==256:rows.append((rid,int(s),int(n),'train',dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False))))
 Q=np.stack([r[4]['Q'] for r in rows]);levels=[8,16] if a.study=='check' else [8,16,32,64,128]
 prev=None;conv=[];fd=[];original=fe.material
 for n in levels:
  delta,ref=sensitivity(rows,Q,n)
  if prev is not None:
   for j,r in enumerate(rows):conv.append(dict(realization=r[0],side=r[1],coarse=n//2,fine=n,error=fe.rel(prev[j],delta[j])))
  prev=delta
  np.savez_compressed(o/f'sensitivity_{n}.npz',delta=delta,reference=ref,ids=np.array([r[0]+'_'+str(r[1]) for r in rows]))
  if n not in ([8] if a.study=='check' else [32,64]):continue
  for j,r in enumerate(rows):
   side=r[1];d=r[4];interp=RegularGridInterpolator((d['x'][:,0],d['z'][0,:]),d['C_over_ref']);x=np.linspace(side,side+1,n+1);y=np.linspace(0,1,n+1);ids=np.arange((n+1)**2).reshape(n+1,n+1);N=2*ids.size
   edge=lambda k:(2*ids[:,k,None]+np.arange(2)).ravel()
   b=np.r_[edge(-1 if side==0 else 0),edge(0 if side==0 else -1)];i=np.setdiff1d(np.arange(N),b);P=block_diag(fe.projection(y,np.linspace(0,1,5)),fe.projection(y,np.linspace(0,1,5)))@Q[j]
   def condensed(eps):
    def mat(xx,zz,field):
     C=original(xx,zz,'uniform');D=interp(np.stack([xx,zz],axis=-1))*float(d['reference_modulus'])-C;v=C+eps*D
     if np.linalg.eigvalsh(v).min()<=0:raise ValueError('non-SPD perturbation')
     return v
    try:
     fe.material=mat;K=fe.assemble(x,y,ids,N,'uniform',3)
    finally:fe.material=original
    U=np.zeros((N,17));U[b]=P;U[i]=splu(K[i][:,i]).solve(-K[i][:,b]@P)
    return U.T@(K@U)
   for eps in [.01,.001,.0001]:
    deriv=(condensed(eps)-condensed(-eps))/(2*eps)
    fd.append(dict(realization=r[0],side=side,n=n,epsilon=eps,error=fe.rel(deriv,delta[j])))
  print('mesh',n,'complete',flush=True)
 fe.csvout(o/'mesh_convergence.csv',conv);fe.csvout(o/'finite_difference.csv',fd)
 for data,key in [(conv,'fine'),(fd,'epsilon')]:
  for r in rows:
   sub=[v for v in data if v['realization']==r[0] and v['side']==r[1] and (key!='epsilon' or v['n']==min(vv['n'] for vv in fd))]
   plt.loglog([v[key] for v in sub],[max(v['error'],1e-16)*100 for v in sub],'-o',label=r[0]+'_'+str(r[1]))
  plt.xlabel(key);plt.ylabel('relative discrepancy (%)');plt.legend(fontsize=6);plt.tight_layout();plt.savefig(o/(key+'.png'));plt.close()
 (o/'summary.json').write_text(json.dumps(dict(study=a.study,levels=levels,subdomains=len(rows),fd_pass=all(v['error']<=1e-4 for v in fd if v['epsilon']==.0001),mesh32_64_pass=all(v['error']<=.01 for v in conv if v['fine']==64) if 64 in levels else None,mesh64_128_pass=all(v['error']<=.005 for v in conv if v['fine']==128) if 128 in levels else None),indent=2))
 with zipfile.ZipFile(o/'EC04A2B3B1AR3A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in o.iterdir():
   if f.suffix!='.zip':z.write(f,f.name)
if __name__=='__main__':main()
