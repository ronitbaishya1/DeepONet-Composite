import argparse,json,zipfile,time
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from pydec import simplicial_complex
import EC04A2B3A0_operator_convergence as fe
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def incidence(y):
    sc=simplicial_complex((y[:,None],np.c_[np.arange(len(y)-1),np.arange(1,len(y))]))
    lo=np.asarray(sc[0].simplices).ravel(); hi=np.asarray(sc[1].simplices)
    D=sc[0].d.toarray()[np.argsort(hi.min(1))][:,np.argsort(lo)]
    B=np.diff(np.eye(len(y)),axis=0)
    signs=np.sum(D*B,axis=1)/2
    assert np.all(abs(signs)==1)
    return signs[:,None]*D
def mass(y):
    M=np.zeros((len(y),len(y)))
    for i,h in enumerate(np.diff(y)): M[i:i+2,i:i+2]+=h*np.array([[2,1],[1,2]])/6
    return M
def transfer(s,t):
    C=np.zeros((len(t),len(s))); pts,w=np.polynomial.legendre.leggauss(3)
    knots=np.unique(np.r_[s,t])
    for a,b in zip(knots[:-1],knots[1:]):
        x=(a+b)/2+(b-a)/2*pts
        I=fe.projection(x,s)[::2,::2]; J=fe.projection(x,t)[::2,::2]
        C+=J.T@((w*(b-a)/2)[:,None]*I)
    return solve(mass(t),C,assume_a='pos')
def enrich(K,g,M,G,s,rank):
    Z=np.empty((len(g),0))
    def add(v):
        nonlocal Z
        v=v.copy()
        for _ in range(2):v-=Z@(Z.T@M@v)
        norm=np.sqrt(v@M@v)
        if norm>1e-12:Z=np.c_[Z,v/norm]
    for v in np.kron(np.c_[np.ones(len(s)),s],np.eye(2)).T:add(v)
    while True:
        u=Z@solve(Z.T@K@Z,-Z.T@g,assume_a='pos')
        if Z.shape[1]>=rank:return u,Z
        old=Z.shape[1];add(solve(G,-(K@u+g),assume_a='pos'))
        if Z.shape[1]==old:
            for v in np.eye(len(g)):
                add(v)
                if Z.shape[1]>old:break
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','standard'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);a=p.parse_args()
    path=a.previous/'EC04A2B3A1P2_results.zip' if a.previous.is_dir() else a.previous
    with zipfile.ZipFile(path) as z:
        su=json.loads(z.read('summary.json'));assert all(su[k] for k in ['topology_pass','coupling_pass','graph_replay_pass','metric_pass'])
    o=a.out;assert not o.exists() or not any(o.iterdir());(o/'operators').mkdir(parents=True)
    rows=[]; audits=[]
    for field in (['uniform'] if a.study=='check' else list(fe.FIELDS)):
        for ns,nt in ([(5,9)] if a.study=='check' else [(5,9),(9,5),(9,17)]):
            n=16 if a.study=='check' else 64
            L=fe.run_one(field,0,n,[ns],o,audits,[])[ns][0];R=fe.run_one(field,1,n,[nt],o,audits,[])[nt][0]
            s=np.linspace(0,1,ns);t=np.linspace(0,1,nt);P=transfer(s,t);V=np.kron(P,np.eye(2))
            M=np.kron(mass(s),np.eye(2));K=L[:2*ns,:2*ns]+V.T@R[:2*nt,:2*nt]@V
            B=np.diff(np.eye(ns),axis=0);D=incidence(s);Dt=incidence(t)
            # P1 trace metric used by EC04A2, not the optimized bulk graph metric.
            W=np.diag(1/np.diff(s)); G=[M+.08**2*np.kron(J.T@W@J,np.eye(2)) for J in [B,D]]
            assert np.max(abs(D-B))<1e-12
            # Induced edge transfer: integrate derivative of source P1 interpolant.
            R1=Dt@P@np.linalg.pinv(B)
            commute=np.max(abs(Dt@P-R1@B))
            for j in ([1] if a.study=='check' else [1,2,3,4]):
                l=np.c_[.001*np.sin(j*np.pi*s),.0005*np.cos(j*np.pi*s)].ravel()
                r=np.c_[.0007*np.cos(j*np.pi*t),.0004*np.sin(j*np.pi*t)].ravel()
                g=L[:2*ns,2*ns:]@l+V.T@R[:2*nt,2*nt:]@r
                full=solve(K,-g,assume_a='pos')
                for rank in [4,6,min(10,2*ns)]:
                    vals=[];times=[]
                    for metric in G:
                        st=time.perf_counter();u,Z=enrich(K,g,M,metric,s,rank);times.append(time.perf_counter()-st)
                        ul=np.r_[u,l];ur=np.r_[V@u,r];fl=(L@ul)[:2*ns];fr=(R@ur)[:2*nt]
                        vals.append((u,fl,fr,.5*(ul@L@ul+ur@R@ur),np.linalg.norm(Z.T@(fl+V.T@fr))/max(np.linalg.norm(fl),1e-30)))
                    x,y=vals
                    rows.append(dict(field=field,ns=ns,nt=nt,load=j,rank=rank,displacement=fe.rel(x[0],y[0]),traction=fe.rel(np.r_[x[1],x[2]],np.r_[y[1],y[2]]),energy=abs(x[3]-y[3])/max(abs(y[3]),1e-30),projected_balance=max(x[4],y[4]),full_trace_error=fe.rel(y[0],full),commuting=commute,original_s=times[0],pydec_s=times[1]))
    fe.csvout(o/'comparison.csv',rows);fe.csvout(o/'operator_audit.csv',audits)
    for k in ['displacement','traction','energy','projected_balance','full_trace_error']:
        plt.figure();plt.plot(np.maximum([r[k] for r in rows],1e-17));plt.yscale('log');plt.ylabel(k);plt.tight_layout();plt.savefig(o/(k+'.png'));plt.close()
    (o/'summary.json').write_text(json.dumps(dict(cases=len(rows),pass_=all(max(r[k] for k in ['displacement','traction','energy','projected_balance','commuting'])<1e-8 for r in rows) and all(r['numerical_pass'] for r in audits),scope='fresh elastic FE-FE P1 trace enrichment; not bulk optimized Approach C or learned FE-NO'),indent=2))
    with zipfile.ZipFile(o/'EC04A2B3A1P3_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in o.rglob('*'):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
if __name__=='__main__':main()
