import argparse,pathlib,json,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pydec import simplicial_complex
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):raise RuntimeError('Output not empty')
results=[]
for n in [4,8,16]:
 for dim in [1,2]:
  if dim==1:v=np.linspace(0,1,n+1)[:,None]; cells=np.array([[i,i+1] for i in range(n)])
  else:
   v=np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1)]);cells=[]
   for i in range(n):
    for j in range(n):
     k=i*(n+1)+j;cells.extend([[k,k+n+1,k+n+2],[k,k+n+2,k+1]])
   cells=np.array(cells)
  sc=simplicial_complex((v,cells)); d=[];errors=[]
  for k in range(dim):
   lo=np.asarray(sc[k].simplices);hi=np.asarray(sc[k+1].simplices);lookup={tuple(s):i for i,s in enumerate(lo)};b=np.zeros((len(hi),len(lo)))
   for i,s in enumerate(hi):
    for j in range(len(s)):b[i,lookup[tuple(np.delete(s,j))]]=(-1)**j
   actual=sc[k].d.toarray();errors.append(float(np.max(abs(actual-b))));d.append(actual)
  chain=float(np.max(abs(d[1]@d[0]))) if dim==2 else 0.;results.append(dict(n=n,dimension=dim,incidence_error=max(errors),chain_error=chain,passed=max(errors)==0 and chain==0))
(out/'audit.json').write_text(json.dumps(results,indent=2));plt.bar(range(len(results)),[r['incidence_error']+r['chain_error'] for r in results]);plt.xticks(range(len(results)),[f"{r['dimension']}D/{r['n']}" for r in results]);plt.ylabel('Absolute topology residual');plt.tight_layout();plt.savefig(out/'topology.png');plt.close()
with zipfile.ZipFile(out/'EC04A2B3A1P_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in out.iterdir():
  if f.suffix!='.zip':z.write(f,f.name)
print(results)
