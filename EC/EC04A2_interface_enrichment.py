#!/usr/bin/env python3
"""Reduced mortar-adjoint interface: matched ranks, held-out POD, graph/cochain
spectral modes, residual enrichment. Weak residual != strong mortar mismatch.
No learned constitutive operator, no fracture/history transfer.
"""
import argparse,io,json,time,zipfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import solve,eigh,cholesky,svd,solve_triangular
from numpy.polynomial.legendre import legvander
import EC04A1_compatible_coupling as A
B,F=A.B,A.F
METHODS=('polynomial','piecewise_linear','pod','graph_lumped','cochain_metric','adaptive_riesz','adaptive_lumped_filter','adaptive_schur_diag','adaptive_cochain')

def norm(x):return float(np.linalg.norm(x))
def rel(x,y):return norm(x-y)/max(norm(y),1e-30)
def add(Z,v,M):
    v=np.asarray(v).copy();nv=np.sqrt(max(float(v@M@v),0.))
    if nv<1e-30:return Z,False
    for _ in range(2):v-=Z@(Z.T@M@v)
    n=np.sqrt(max(float(v@M@v),0.))
    if n<1e-10*nv:return Z,False
    return np.column_stack((Z,v/n)),True
def extend(Z,V,M,r):
    for v in V.T:
        if Z.shape[1]>=r:break
        Z,_=add(Z,v,M)
    if Z.shape[1]!=r:raise ValueError('Rank not attained')
    return Z

def reference(ny,nx,kinds):
    # Independent conforming monolithic Q4 solve on [0,2]x[0,1], with
    # left/right half matrices retained to recover each interface reaction.
    y=A.grid(ny,False);x=np.linspace(0,2,2*nx+1);ids=np.arange(len(y)*len(x)).reshape(len(y),len(x));N=2*ids.size
    dx=1/nx;dy=1/ny;s=np.array([-1,1,1,-1]);t=np.array([-1,-1,1,1]);ke=np.zeros((8,8))
    for xi in F.GAUSS:
        for eta in F.GAUSS:
            gx=s*(1+t*eta)/(2*dx);gy=t*(1+s*xi)/(2*dy);G=np.zeros((3,8));G[0,::2]=gx;G[1,1::2]=gy;G[2,::2]=gy;G[2,1::2]=gx;ke+=G.T@F.C@G*dx*dy/4
    def half(i,j):
        a=ids[:,i:j+1];nodes=np.stack((a[:-1,:-1],a[:-1,1:],a[1:,1:],a[1:,:-1]),-1).reshape(-1,4);d=(2*nodes[:,:,None]+np.arange(2)).reshape(-1,8);return sp.coo_matrix((np.tile(ke.ravel(),len(d)),(np.repeat(d,8,axis=1).ravel(),np.tile(d,(1,8)).ravel())),shape=(N,N)).tocsc()
    Kl=half(0,nx);Kr=half(nx,2*nx);K=Kl+Kr;dof=lambda i:(2*ids[:,i,None]+np.arange(2)).ravel();left,right,mid=dof(0),dof(-1),dof(nx);ext=np.r_[left,right];free=np.setdiff1d(np.arange(N),ext);lu=splu(K[free][:,free]);out={};M=np.kron(A.mass(y),np.eye(2))
    for k in kinds:
        u=np.zeros(N);u[ext]=np.r_[A.load(y,0,k),A.load(y,2,k)];u[free]=lu.solve(-K[free][:,ext]@u[ext]);r=K@u;out[k]=dict(y=y,v=u[mid],fl=(Kl@u)[mid],fr=(Kr@u)[mid],energy=float(.5*u@r),eq=float(np.max(abs(r[free]))),M=M)
    return out

@lru_cache(maxsize=128)
def quadrature(s,t):
    s,t=np.asarray(s),np.asarray(t);x,q=A.quad(s,t);return x,q,A.interp(s,x),A.interp(t,x)
def trace_error(s,v,t,w):
    x,q,I,J=quadrature(tuple(s),tuple(t));a=I@v.reshape(-1,2);b=J@w.reshape(-1,2);return float(np.sqrt(np.sum(q[:,None]*(a-b)**2)/max(np.sum(q[:,None]*b*b),1e-30)))

def model(L,R):
    s,t=L['y'],R['y'];P,C,V,Q,M,Mr=A.transfer(s,t,'mortar_adjoint');D=A.inc(len(s));K1=D.T@np.diag(1/np.diff(s))@D;H=np.kron(K1,np.eye(2));Ml=np.diag(M.sum(axis=1));K=L['S']+V.T@R['S']@V;K=(K+K.T)/2
    # Full consistent P1 Hodge vs lumped nodal graph metric: both conventional
    # compatible one-dimensional discretizations, not a unique MEEC claim.
    _,E1=eigh(H,M);_,E0=eigh(H,Ml);aff=np.kron(np.c_[np.ones(len(s)),s],np.eye(2));Z=extend(np.empty((len(K),0)),aff,M,4)
    # Held-out training: boundary excitations distinct from the four evaluation profiles.
    training=[]
    for j in range(1,13):
        a=np.c_[.0007*np.sin((j+.3)*np.pi*s),.0004*np.cos((j+.7)*np.pi*s)].ravel();b=np.c_[.0006*np.cos((j+.4)*np.pi*t),.0005*np.sin((j+.8)*np.pi*t)].ravel();training.append(solve(K,-(L['C']@a+V.T@R['C']@b),assume_a='pos'))
        a=np.zeros_like(a);b=np.c_[.0009*np.exp(-((t-(.12+.06*j))/.20)**2),.0004*np.sin((j+.5)*np.pi*t)].ravel();training.append(solve(K,-V.T@R['C']@b,assume_a='pos'))
    X=np.column_stack(training);X-=Z@(Z.T@M@X);U=cholesky(M,lower=False);W,S,_=svd(U@X,full_matrices=False);pod=solve_triangular(U,W,lower=False)
    return dict(L=L,R=R,s=s,t=t,P=P,C=C,V=V,M=M,Mr=Mr,K=K,H=H,Z=Z,E0=E0,E1=E1,pod=pod,pod_singular=S,training_count=len(training))
def reduced(K,g,Z):return Z@solve(Z.T@K@Z,-Z.T@g,assume_a='pos')
def basis(m,method,rank,g):
    s,M,K,Z=m['s'],m['M'],m['K'],m['Z'].copy();fallback=0;solves=0
    if method=='polynomial':Z=extend(Z,np.kron(legvander(2*s-1,rank//2-1),np.eye(2)),M,rank)
    elif method=='piecewise_linear':Z=extend(Z,np.kron(A.interp(np.linspace(0,1,rank//2),s),np.eye(2)),M,rank)
    elif method=='pod':Z=extend(Z,m['pod'],M,rank)
    elif method=='graph_lumped':Z=extend(Z,m['E0'],M,rank)
    elif method=='cochain_metric':Z=extend(Z,m['E1'],M,rank)
    else:
        G={'adaptive_riesz':M,'adaptive_lumped_filter':np.diag(M.sum(axis=1))+.08**2*m['H'],'adaptive_schur_diag':np.diag(np.diag(K)),'adaptive_cochain':M+.08**2*m['H']}[method]
        while Z.shape[1]<rank:
            v=reduced(K,g,Z);solves+=1;r=K@v+g;vnew=solve(G,-r,assume_a='pos');ZZ,ok=add(Z,vnew,M)
            if not ok or norm(r)<1e-12*max(norm(g),1e-30):ZZ=extend(Z,m['E1'],M,Z.shape[1]+1);fallback+=1
            Z=ZZ
    return Z,solves,fallback

def diagnostics(m,k,v,g,Z,ref,vfull,full_energy):
    s,t,L,R,V,M,Mr,K=m['s'],m['t'],m['L'],m['R'],m['V'],m['M'],m['Mr'],m['K'];w=V@v;a,b=A.load(s,0,k),A.load(t,2,k);fl,el,eq1,_,_=A.state(L,v,a);fr,er,eq2,_,_=A.state(R,w,b);r=fl+V.T@fr;scale=max(norm(fl),norm(V.T@fr),1e-30);riesz=solve(M,r,assume_a='pos');resolved=Z@(Z.T@M@riesz);rnorm=np.sqrt(max(float(r@riesz),0.));orth=riesz-resolved
    x,wt,Is,It=quadrature(tuple(s),tuple(t));tl=Is@solve(M,fl,assume_a='pos').reshape(-1,2);tr=It@solve(Mr,fr,assume_a='pos').reshape(-1,2);ul=Is@v.reshape(-1,2);ur=It@w.reshape(-1,2)
    def n(z):return float(np.sqrt(np.sum(wt[:,None]*z*z)))
    strong=tl+tr;Vq=np.kron(Is,np.eye(2))@Z;weighted=np.repeat(np.sqrt(wt),2);Y=weighted[:,None]*Vq;z=weighted*strong.ravel();outside=norm(z-Y@np.linalg.lstsq(Y,z,rcond=None)[0])/max(norm(z),1e-30)
    force=norm(fl.reshape(-1,2).sum(0)+fr.reshape(-1,2).sum(0));moment=abs(float(s@fl.reshape(-1,2)[:,0]+t@fr.reshape(-1,2)[:,0]));en=el+er;d=v-vfull
    return dict(full_weak_relative=norm(r)/scale,projected_weak_relative=norm(Z.T@r)/max(norm(Z.T@fl),norm(Z.T@(V.T@fr)),1e-30),weak_riesz_norm=rnorm,weak_outside_basis_norm=float(np.sqrt(max(orth@M@orth,0.))),strong_traction_relative=n(strong)/max(n(tl),n(tr),1e-30),strong_traction_absolute=n(strong),strong_outside_basis_fraction=outside,strong_displacement_relative=n(ul-ur)/max(n(ul),n(ur),1e-30),net_force_imbalance_N=force,net_moment_imbalance_Nmm=moment,work_imbalance_Nmm=abs(float(v@fl+w@fr)),interior_equilibrium_N=max(eq1,eq2),reference_trace_relative=trace_error(s,v,ref['y'],ref['v']),reference_right_trace_relative=trace_error(t,w,ref['y'],ref['v']),reference_left_traction_relative=trace_error(s,solve(M,fl),ref['y'],ref['traction_left']),reference_energy_relative=abs(en-ref['energy'])/max(ref['energy'],1e-30),full_mortar_trace_relative=float(np.sqrt(max(d@M@d,0.)/max(vfull@M@vfull,1e-30))),full_mortar_energy_norm_error=float(np.sqrt(max(d@K@d,0.)/max(vfull@K@vfull,1e-30))),energy_Nmm=en,energy_above_full_Nmm=en-full_energy,orthogonality_error=float(np.max(abs(Z.T@M@Z-np.eye(Z.shape[1])))),constant_affine_span_error=float(np.max(abs(m['Z']-Z@(Z.T@M@m['Z']))))),dict(v=v,w=w,fl=fl,fr=fr,Z=Z,weak_residual=r,quad_x=x,quad_weights=wt,strong_residual=strong)

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);a=p.parse_args();src=B.Source(a.previous);su=src.json('EC04A1_summary.json');lock=src.json('source_hashes.json');A.E.A.require(su['study']=='standard' and su['EC04A1_numerical_pass'],'Need accepted A1 standard');A.E.A.require(lock['script']==B.sha(Path(A.__file__).read_bytes()) and lock['mechanical']==B.sha(Path(F.__file__).read_bytes()),'A1 hash mismatch');o=a.out;A.E.A.require(not o.exists() or not any(o.iterdir()),'Protected nonempty output');(o/'plots').mkdir(parents=True);(o/'interfaces').mkdir()
    pairs={'check':[(6,11,True)],'pilot':[(6,11,False),(6,11,True),(11,6,True)],'standard':[(6,11,False),(6,11,True),(11,6,True),(12,23,False),(12,23,True),(23,12,True)]}[a.study];kinds=['affine','localized'] if a.study=='check' else ['affine','smooth','localized','bending'];ranks=[4,6,10] if a.study=='check' else [4,6,10,12]
    # Isolate axial and transverse reference changes independently; standard includes 128x64 per half.
    levels=[(32,16),(64,16),(64,32)] if a.study=='check' else [(64,32),(128,32),(64,64),(128,64)]
    refs={h:reference(*h,kinds) for h in levels};fine=refs[levels[-1]];refrows=[]
    for rr in fine.values():rr['traction_left']=solve(rr['M'],rr['fl'],assume_a='pos')
    for h in levels[:-1]:
        for k in kinds:
            c=refs[h][k];r=fine[k];refrows.append(dict(load=k,coarse_ny=h[0],coarse_nx=h[1],fine_ny=levels[-1][0],fine_nx=levels[-1][1],trace_relative_difference=trace_error(c['y'],c['v'],r['y'],r['v']),energy_relative_difference=abs(c['energy']-r['energy'])/max(r['energy'],1e-30),traction_relative_difference=trace_error(c['y'],solve(c['M'],c['fl']),r['y'],solve(r['M'],r['fl'])),equilibrium_N=c['eq']))
    B.table(o/'reference_refinement.csv',refrows);rows=[];full=[];aud=[]
    for ns,nt,graded in pairs:
        s,t=A.grid(ns,graded),A.grid(nt,graded);m=model(A.build(s,True,ns),A.build(t,False,nt));K,M,V=m['K'],m['M'],m['V'];prefix=f'S{ns}_T{nt}_G{int(graded)}';rng=np.random.default_rng(771);dv=rng.normal(size=len(K));f=rng.normal(size=V.shape[0]);work=abs(float(dv@(V.T@f)-(V@dv)@f))/max(norm(dv)*norm(f),1e-30);comm=float(np.max(abs(A.inc(len(t))@m['P']-m['C']@A.inc(len(s)))));aud.append(dict(mesh=prefix,virtual_work_probe_error=work,commuting_error=comm,constant_error=float(np.max(abs(m['P']@np.ones(len(s))-1))),affine_error=float(np.max(abs(m['P']@s-t))),min_schur_eig=float(eigh(K,eigvals_only=True)[0]),training_snapshots=m['training_count']))
        for k in kinds:
            L,R=m['L'],m['R'];g=L['C']@A.load(s,0,k)+V.T@(R['C']@A.load(t,2,k));vfull=solve(K,-g,assume_a='pos');_,el,_,_,_=A.state(L,vfull,A.load(s,0,k));_,er,_,_,_=A.state(R,V@vfull,A.load(t,2,k));fe=el+er;key=f'{prefix}_{k}_mortar_adjoint';
            with np.load(io.BytesIO(src.read('interfaces/'+key+'.npz'))) as ar:reg=rel(vfull,ar['u_left']);regP=float(np.max(abs(m['P']-ar['P'])))
            Zfull=extend(np.empty((len(K),0)),np.eye(len(K)),M,len(K));fr,fa=diagnostics(m,k,vfull,g,Zfull,fine[k],vfull,fe);full.append(dict(case=key,mesh=prefix,load=k,rank=len(K),archive_relative_trace=reg,archive_transfer_error=regP,**fr));np.savez_compressed(o/'interfaces'/f'{key}_full.npz',s=s,t=t,P=m['P'],R1=m['C'],**fa)
            for rank in ranks:
                for method in METHODS:
                    st=time.perf_counter();Z,solves,fallback=basis(m,method,rank,g);v=reduced(K,g,Z);r,ar=diagnostics(m,k,v,g,Z,fine[k],vfull,fe);key2=f'{prefix}_{k}_{method}_R{rank}';r.update(case=key2,mesh=prefix,load=k,method=method,rank=rank,full_rank=len(K),rank_fraction=rank/len(K),enrichment_reduced_solves=solves,rank_fill_fallbacks=fallback,full_mortar_strong_traction_floor=fr['strong_traction_relative'],strong_traction_delta_from_full=r['strong_traction_relative']-fr['strong_traction_relative'],runtime_s=time.perf_counter()-st);r['numerical_pass']=bool(r['projected_weak_relative']<1e-8 and r['orthogonality_error']<1e-8 and r['constant_affine_span_error']<1e-8 and r['interior_equilibrium_N']<1e-7 and r['net_force_imbalance_N']<1e-7 and r['net_moment_imbalance_Nmm']<1e-7 and r['work_imbalance_Nmm']<1e-9 and r['energy_above_full_Nmm']>=-1e-10);rows.append(r);np.savez_compressed(o/'interfaces'/f'{key2}.npz',s=s,t=t,P=m['P'],**ar)
        B.table(o/'case_metrics.csv',rows);B.table(o/'full_mortar_controls.csv',full);print(prefix,'completed',flush=True)
    paired=[]
    for r in rows:
        if r['method']=='polynomial':continue
        b=next(z for z in rows if z['mesh']==r['mesh'] and z['load']==r['load'] and z['rank']==r['rank'] and z['method']=='polynomial');paired.append(dict(candidate=r['case'],baseline=b['case'],mesh=r['mesh'],load=r['load'],rank=r['rank'],method=r['method'],full_weak_delta=r['full_weak_relative']-b['full_weak_relative'],strong_traction_delta=r['strong_traction_relative']-b['strong_traction_relative'],full_mortar_trace_delta=r['full_mortar_trace_relative']-b['full_mortar_trace_relative'],reference_trace_delta=r['reference_trace_relative']-b['reference_trace_relative']))
    B.table(o/'paired_comparisons.csv',paired);controls=[]
    for r in rows:
        if r['method']!='adaptive_cochain':continue
        for b in rows:
            if b['mesh']==r['mesh'] and b['load']==r['load'] and b['rank']==r['rank'] and b['method']!=r['method']:
                controls.append(dict(candidate=r['case'],baseline=b['case'],baseline_method=b['method'],mesh=r['mesh'],load=r['load'],rank=r['rank'],full_weak_delta=r['full_weak_relative']-b['full_weak_relative'],strong_traction_delta=r['strong_traction_relative']-b['strong_traction_relative'],full_mortar_trace_delta=r['full_mortar_trace_relative']-b['full_mortar_trace_relative'],reference_trace_delta=r['reference_trace_relative']-b['reference_trace_relative']))
    B.table(o/'cochain_ablation.csv',controls);B.table(o/'transfer_audit.csv',aud);B.dump(o/'source_hashes.json',dict(script=B.sha(Path(__file__).read_bytes()),previous_hashes=lock,previous_summary=B.sha(src.read('EC04A1_summary.json'))));B.dump(o/'experiment_plan.json',dict(pairs=pairs,loads=kinds,ranks=ranks,methods=METHODS,reference_levels=levels,training='24 deterministic boundary profiles per mesh, distinct from evaluation; no test solution used for POD or adaptive enrichment',filter_length=.08,scope='Elastic FE-FE. Same fixed mortar transfer, reduced Galerkin trace. Strong mismatch in full mortar is not a strict lower bound; weak residual differs from strong mismatch. P1 consistent metric is classical compatible FE, not a novel MEEC proof.'))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8));metrics=['full_weak_relative','strong_traction_relative','full_mortar_trace_relative','reference_trace_relative']
    for z,metric in zip(ax.flat,metrics):
        for method in METHODS:
            y=[np.mean([q[metric] for q in rows if q['rank']==r and q['method']==method and q['load']!='affine']) for r in ranks];z.plot(ranks,np.maximum(y,1e-16),'o-',label=method)
        if metric=='strong_traction_relative':z.axhline(np.mean([q[metric] for q in full if q['load']!='affine']),ls='--',label='full mortar mean')
        z.set_yscale('log');z.set_xlabel('Vector basis rank');z.set_title(metric);z.grid(alpha=.2)
    ax[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(o/'plots'/'01_rank_comparisons.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));ax.bar(range(len(refrows)),[100*q['energy_relative_difference'] for q in refrows]);ax.set_xticks(range(len(refrows)),[f"{q['load']} {q['coarse_ny']}/{q['coarse_nx']}" for q in refrows],rotation=60,ha='right');ax.set_ylabel('Reference energy difference (%)');fig.tight_layout();fig.savefig(o/'plots'/'02_reference_refinement.png',dpi=140);plt.close(fig)
    expected=len(pairs)*len(kinds)*len(ranks)*len(METHODS);summary=dict(stage='EC04A2',study=a.study,expected_cases=expected,cases=len(rows),passed=sum(q['numerical_pass'] for q in rows),full_controls=len(full),archive_regressions_passed=sum(q['archive_relative_trace']<1e-8 and q['archive_transfer_error']<1e-10 for q in full),transfer_audits=len(aud),EC04A2_numerical_pass=bool(len(rows)==expected and all(q['numerical_pass'] for q in rows) and all(q['archive_relative_trace']<1e-8 and q['archive_transfer_error']<1e-10 for q in full) and all(max(q['virtual_work_probe_error'],q['commuting_error'],q['constant_error'],q['affine_error'])<1e-8 and q['min_schur_eig']>0 for q in aud)),reference_convergence_certified=False,hybrid_FE_NO_validated=False,unique_exterior_calculus_advantage_certified=False);B.dump(o/'EC04A2_summary.json',summary)
    with zipfile.ZipFile(o/'EC04A2_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in o.rglob('*'):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
