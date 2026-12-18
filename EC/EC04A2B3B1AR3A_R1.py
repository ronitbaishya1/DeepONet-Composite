import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
import EC04A2B3A0_operator_convergence as fe
from EC04A2B3B1AR2_physics import sensitivity
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
 p=argparse.ArgumentParser()
 for k in ['previous','out']:p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--study',choices=['check','standard'],required=True);a=p.parse_args()
 o=a.out;fe.require(not o.exists() or not any(o.iterdir()),'protected output');o.mkdir(parents=True,exist_ok=True)
 path=a.previous/'EC04A2B3A1A_results.zip' if a.previous.is_dir() else a.previous
 rows=[]
 with zipfile.ZipFile(path) as z:
  manifest=json.loads(z.read('manifest.json'))
  first=lambda f:sorted(g['realization'] for g in manifest if g['split']=='train' and g['parameters']['family']==f)[0]
  # Include both sides because the existing sensitivity routine requires them.
  chosen=[first('independent')] if a.study=='check' else [first(f) for f in ['independent','localized','uniform']]
  for rid in chosen:
   for side in (0,1):
    with np.load(io.BytesIO(z.read(f'operators/{rid}_{side}_256_5_q3.npz')),allow_pickle=False) as d:rows.append((rid,side,256,'train',dict(d)))
 Q=np.stack([r[4]['Q'] for r in rows])
 for side in (0,1):
  qs=[Q[j] for j,r in enumerate(rows) if r[1]==side]
  fe.require(all(np.allclose(q,qs[0],atol=1e-12,rtol=0) for q in qs),'inconsistent Q basis')
 levels=[8,16] if a.study=='check' else [128,256];prev=None;conv=[]
 for n in levels:
  delta,ref=sensitivity(rows,Q,n)
  fe.require(np.isfinite(delta).all() and np.linalg.eigvalsh(ref).min()>0,'invalid sensitivity')
  if prev is not None:
   for j,r in enumerate(rows):conv.append(dict(realization=r[0],side=r[1],coarse=n//2,fine=n,error=fe.rel(prev[j],delta[j])))
  prev=delta
  np.savez_compressed(o/f'sensitivity_{n}.npz',delta=delta,reference=ref,ids=np.array([r[0]+'_'+str(r[1]) for r in rows]))
  print('mesh',n,'complete',flush=True)
 fe.csvout(o/'mesh_convergence.csv',conv)
 plt.bar([r['realization']+'_'+str(r['side']) for r in conv],[100*r['error'] for r in conv]);plt.xticks(rotation=30,ha='right');plt.axhline(.25,ls='--');plt.ylabel('Sensitivity discrepancy (%)');plt.tight_layout();plt.savefig(o/'convergence.png');plt.close()
 summary=dict(study=a.study,levels=levels,subdomains=len(rows),numerical_pass=True,refinement_pass=all(r['error']<=.0025 for r in conv) if a.study=='standard' else None)
 (o/'summary.json').write_text(json.dumps(summary,indent=2))
 with zipfile.ZipFile(o/'EC04A2B3B1AR3A_R1_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in o.iterdir():
   if f.suffix!='.zip':z.write(f,f.name)
 print(summary)
if __name__=='__main__':main()
