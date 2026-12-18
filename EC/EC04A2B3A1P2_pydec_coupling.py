import argparse,pathlib,zipfile,io,json,itertools
import numpy as np
from scipy import sparse as sp
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pydec import simplicial_complex
p=argparse.ArgumentParser();p.add_argument('--coupling',required=True);p.add_argument('--metric',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):raise RuntimeError('Output not empty')
def archive(path,name):
 p=pathlib.Path(path);return zipfile.ZipFile(p/name if p.is_dir() else p)
def mx(x):return float(np.max(np.abs(x),initial=0))
def parity(s):return (-1)**sum(s[i]>s[j] for i in range(len(s)) for j in range(i+1,len(s)))
def aligned(v,cells):
 sc=simplicial_complex((v,cells));dim=cells.shape[1]-1;ds=[];errors=[];signs=[]
 for k in range(dim):
  lo=np.asarray(sc[k].simplices);hi=np.asarray(sc[k+1].simplices);lookup={tuple(sorted(s)):i for i,s in enumerate(lo)};B=np.zeros((len(hi),len(lo)))
  for i,s in enumerate(hi):
   s=sorted(s)
   for j in range(len(s)):B[i,lookup[tuple(s[:j]+s[j+1:])]]=(-1)**j
  D=sc[k].d.toarray();assert np.array_equal(abs(D),abs(B)), 'Entity support mismatch'
  # Vertex signs fixed; infer next orientation from every nonzero incidence.
  prev=np.ones(len(lo)) if k==0 else signs[-1];T=np.zeros(len(hi))
  for i in range(len(hi)):
   ix=np.flatnonzero(B[i]);rat=D[i,ix]*prev[ix]/B[i,ix];T[i]=rat[0];assert np.all(rat==T[i]),'Inconsistent orientation'
  signs.append(T);errors.append(mx(T[:,None]*D*prev[None,:]-B));ds.append(T[:,None]*D*prev[None,:])
 return sc,ds,errors,signs
def line(y):
 sc,ds,err,sg=aligned(y[:,None],np.c_[np.arange(len(y)-1),np.arange(1,len(y))]);D=ds[0];lo=np.asarray(sc[0].simplices).ravel();hi=np.asarray(sc[1].simplices);order=np.argsort(np.min(hi,axis=1));D=D[order][:,np.argsort(lo)];return sc,D,err
rows=[]
for n in [4,8,16]:
 v=np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1)]);cells=[]
 for i in range(n):
  for j in range(n):
   k=i*(n+1)+j;cells.extend([[k,k+n+1,k+n+2],[k,k+n+2,k+1]])
 sc,d,e,sg=aligned(v,np.array(cells));rows.append(dict(n=n,dimension=2,aligned_error=max(e),chain=mx(d[1]@d[0]),flipped_faces=int(np.sum(sg[-1]<0))))
 y=np.linspace(0,1,n+1);sc,D,e=line(y);rows.append(dict(n=n,dimension=1,aligned_error=max(e),chain=0,flipped_faces=0))
pd.DataFrame(rows).to_csv(out/'topology.csv',index=False)
# Actual archived mortar cases: aligned PyDEC derivative, independent metric and virtual work.
cr=[]
with archive(a.coupling,'EC04A1_results.zip') as z:
 for name in sorted(z.namelist()):
  if not name.endswith('_mortar_adjoint.npz'):continue
  d=dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False));s,t,P,R=d['s'],d['t'],d['P'],d['R1'];_,Ds,_=line(s);_,Dt,_=line(t);V=np.kron(P,np.eye(2));fl,fr=d['f_left'],d['f_right'];u,w=d['u_left'],d['u_right'];cr.append(dict(case=name,commuting=mx(Dt@P-R@Ds),constant=mx(P@np.ones(len(s))-1),affine=mx(P@s-t),adjoint=mx(d['Q']-V.T),weak_balance=np.linalg.norm(fl+V.T@fr)/max(np.linalg.norm(fl),np.linalg.norm(V.T@fr),1e-30),work=abs(u@fl+w@fr)/max(abs(u@fl)+abs(w@fr),1e-30)))
assert cr,'No archived mortar cases';pd.DataFrame(cr).to_csv(out/'coupling.csv',index=False)
# Approach C graph: use abstract edge complex (no triangulation, no added faces).
mr=[]
with archive(a.metric,'EC01CB_results.zip') as z:
 for name in sorted(z.namelist()):
  if not name.endswith('_guarded_compact.npz'):continue
  d=dict(np.load(io.BytesIO(z.read(name)),allow_pickle=False));v,e,w,m=d['coords'],d['edges'],d['weights'],d['mass'];sc=simplicial_complex((v,e));lo=np.asarray(sc[0].simplices).ravel();hi=np.asarray(sc[1].simplices);lookup={tuple(sorted(s)):i for i,s in enumerate(hi)};idx=[lookup[tuple(sorted(s))] for s in e];D=sc[0].d.tocsr()[idx][:,np.argsort(lo)];B=sp.coo_matrix((np.tile([-1.,1.],len(e)),(np.repeat(np.arange(len(e)),2),e.ravel())),shape=(len(e),len(v))).tocsr();sign=np.asarray(D.multiply(B).sum(axis=1)).ravel()/2;assert np.all(abs(sign)==1);D=sp.diags(sign)@D;K=B.T@sp.diags(w)@B;J=D.T@sp.diags(w)@D;mr.append(dict(case=name,candidate_pass=bool(d['candidate_pass']),incidence=mx((D-B).data),stiffness=mx((J-K).data),constant=mx(J@np.ones(len(v))),min_weight=float(w.min()),min_mass=float(m.min())))
assert mr,'No guarded compact graphs';pd.DataFrame(mr).to_csv(out/'approach_C.csv',index=False)
# 1D Whitney and circumcentric metrics, independently assembled on nonuniform grids.
wr=[]
from pydec import whitney_innerproduct
for n in [4,8,16]:
 y=np.linspace(0,1,n+1)**1.3;sc,D,_=line(y);M=np.zeros((n+1,n+1));h=np.diff(y)
 for i,l in enumerate(h):M[i:i+2,i:i+2]+=l*np.array([[2,1],[1,2]])/6
 W0=whitney_innerproduct(sc,0).toarray();W1=whitney_innerproduct(sc,1).toarray();lo=np.asarray(sc[0].simplices).ravel();hi=np.asarray(sc[1].simplices);W0=W0[np.ix_(np.argsort(lo),np.argsort(lo))];ix=np.argsort(np.min(hi,axis=1));W1=W1[np.ix_(ix,ix)];H0=sc[0].star.toarray()[np.ix_(np.argsort(lo),np.argsort(lo))];H1=sc[1].star.toarray()[np.ix_(ix,ix)];wr.append(dict(n=n,whitney0=mx(W0-M),whitney1=mx(W1-np.diag(1/h)),hodge0=mx(H0-np.diag(M.sum(1))),hodge1=mx(H1-np.diag(1/h)),affine_energy=abs(y@D.T@W1@D@y-1)))
pd.DataFrame(wr).to_csv(out/'metrics.csv',index=False)
for name,data,cols in [('topology',rows,['aligned_error','chain']),('coupling',cr,['commuting','weak_balance','work']),('approach_C',mr,['incidence','stiffness','constant']),('metrics',wr,['whitney0','whitney1','hodge0','hodge1','affine_energy'])]:
 pd.DataFrame(data)[cols].clip(lower=1e-17).plot(logy=True);plt.ylabel('Absolute or normalized residual');plt.tight_layout();plt.savefig(out/(name+'.png'));plt.close()
(out/'summary.json').write_text(json.dumps(dict(topology=len(rows),coupling=len(cr),graphs=len(mr),metric=len(wr),topology_pass=all(max(r['aligned_error'],r['chain'])<1e-12 for r in rows),coupling_pass=all(max(r[k] for k in ['commuting','constant','affine','adjoint','weak_balance','work'])<1e-8 for r in cr),graph_replay_pass=all(max(r['incidence'],r['stiffness'],r['constant'])<1e-8 for r in mr),metric_pass=all(max(r[k] for k in ['whitney0','whitney1','hodge0','hodge1','affine_energy'])<1e-9 for r in wr)),indent=2))
with zipfile.ZipFile(out/'EC04A2B3A1P2_results.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in out.iterdir():
  if f.suffix!='.zip':z.write(f,f.name)
