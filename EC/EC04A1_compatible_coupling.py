#!/usr/bin/env python3
"""Two elastic Q4 subdomains with nonmatching interface. Verify work/commuting
transfer independently of learning. A commuting map is not claimed novel.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu,gmres,LinearOperator
from scipy.linalg import solve
import EC02B3B2_extended_propagation as E
B,F=E.B,E.F

def inc(n):return np.diff(np.eye(n),axis=0)
def interp(s,t,degree=1):
    p=np.zeros((len(t),len(s)))
    for j,x in enumerate(t):
        if degree==1:
            k=np.clip(np.searchsorted(s,x)-1,0,len(s)-2);ix=np.arange(k,k+2)
        else:
            k=np.clip(np.searchsorted(s,x)-1,0,len(s)-3);ix=np.arange(k,k+3)
        for i in ix:p[j,i]=np.prod([(x-s[k])/(s[i]-s[k]) for k in ix if k!=i])
    return p

def mass(y):
    M=np.zeros((len(y),len(y)))
    for i,h in enumerate(np.diff(y)):M[i:i+2,i:i+2]+=h*np.array([[2,1],[1,2]])/6
    return M

def quad(a,b):
    e=np.unique(np.r_[a,b]);d=np.diff(e);x=((e[1:]+e[:-1])[:,None]/2+d[:,None]/2*np.array([-1,1])/np.sqrt(3)).ravel();return x,np.repeat(d/2,2)
def mortar(s,t):
    x,w=quad(s,t);A=interp(s,x);C=interp(t,x);return solve(mass(t),C.T@(w[:,None]*A),assume_a='pos')
def cochain(s,t,P):
    # Right inverse of incidence on zero-sum rows, source anchored at first node.
    H=np.tril(np.ones((len(s),len(s)-1)),-1);return inc(len(t))@P@H

def build(y,left,nx):
    x=np.linspace(0,1,nx+1);n=len(y);ids=np.arange(len(x)*n).reshape(n,len(x));rr=[];cc=[];vv=[];s=np.array([-1,1,1,-1]);t=np.array([-1,-1,1,1]);ga=np.array([-1,1])/np.sqrt(3)
    for j,dy in enumerate(np.diff(y)):
        for i,dx in enumerate(np.diff(x)):
            nodes=np.array([ids[j,i],ids[j,i+1],ids[j+1,i+1],ids[j+1,i]]);d=(2*nodes[:,None]+np.arange(2)).ravel();k=np.zeros((8,8))
            for xi in ga:
                for eta in ga:
                    gx=s*(1+t*eta)/(2*dx);gy=t*(1+s*xi)/(2*dy);v=np.zeros((3,8));v[0,::2]=gx;v[1,1::2]=gy;v[2,::2]=gy;v[2,1::2]=gx;k+=v.T@F.C@v*dx*dy/4
            rr.extend(np.repeat(d,8));cc.extend(np.tile(d,8));vv.extend(k.ravel())
    N=2*ids.size;K=sp.coo_matrix((vv,(rr,cc)),shape=(N,N)).tocsc();inter=(2*ids[:, -1 if left else 0,None]+np.arange(2)).ravel();ext=(2*ids[:,0 if left else -1,None]+np.arange(2)).ravel();free=np.setdiff1d(np.arange(N),np.r_[inter,ext]);lu=splu(K[free][:,free]);H=-lu.solve(K[free][:,inter].toarray());J=-lu.solve(K[free][:,ext].toarray());S=K[inter][:,inter].toarray()+K[inter][:,free]@H;C=K[inter][:,ext].toarray()+K[inter][:,free]@J
    return dict(K=K,I=inter,E=ext,free=free,H=H,J=J,S=(S+S.T)/2,C=C,y=y)
def load(y,side,kind):
    if kind=='affine':return np.c_[np.full(len(y),.001*side),-.0003*y].ravel()
    if side==0:return np.zeros(2*len(y))
    if kind=='smooth':return np.c_[.001*np.sin(np.pi*y),.0005*np.cos(np.pi*y)].ravel()
    if kind=='localized':return np.c_[.001*np.exp(-((y-.37)/.12)**2),.0006*np.exp(-((y-.64)/.16)**2)].ravel()
    return np.c_[.001*(y-.5),.0005*np.sin(2*np.pi*y)].ravel()
def state(m,v,b):
    u=np.zeros(m['K'].shape[0]);u[m['I']]=v;u[m['E']]=b;u[m['free']]=m['H']@v+m['J']@b;r=m['K']@u;return r[m['I']],float(.5*u@r),float(np.max(abs(r[m['free']]),initial=0)),u,r

def transfer(s,t,method):
    P=interp(s,t,2 if method=='cochain_quadratic' else 1) if method!='mortar_adjoint' else mortar(s,t)
    # Independent edge interpolation is intentionally a noncommuting comparison.
    if method=='linear_independent':
        R=interp((s[1:]+s[:-1])/2,(t[1:]+t[:-1])/2) if len(s)>2 else np.ones((len(t)-1,1));R=np.diff(t)[:,None]*R/np.diff(s)[None,:]
    else:R=cochain(s,t,P)
    V=np.kron(P,np.eye(2));Ml=np.kron(mass(s),np.eye(2));Mr=np.kron(mass(t),np.eye(2));Q=Ml@np.kron(interp(t,s),np.eye(2))@np.linalg.inv(Mr) if method=='linear_independent' else V.T
    return P,R,V,Q,Ml,Mr

def case(L,R,method,kind):
    s,t=L['y'],R['y'];P,C,V,Q,Ml,Mr=transfer(s,t,method);a,b=load(s,0,kind),load(t,2,kind);g=L['C']@a+Q@(R['C']@b);K=L['S']+Q@R['S']@V;v=solve(K,-g);w=V@v;fl,el,eql,ul,rl=state(L,v,a);fr,er,eqr,ur,rr=state(R,w,b)
    # All solvers use the same left-Schur preconditioner; count GMRES callbacks.
    count=[0];pre=LinearOperator(K.shape,matvec=lambda z:solve(L['S'],z,assume_a='pos'));vg,info=gmres(K,-g,M=pre,rtol=1e-10,atol=0,callback=lambda _:count.__setitem__(0,count[0]+1),callback_type='pr_norm',restart=min(50,len(g)),maxiter=30)
    x,wt=quad(s,t);Is,It=interp(s,x),interp(t,x);vs=Is@v.reshape(-1,2);vt=It@w.reshape(-1,2);ts=Is@solve(Ml,fl).reshape(-1,2);tt=It@solve(Mr,fr).reshape(-1,2)
    def norm(z):return float(np.sqrt(np.sum(wt[:,None]*z*z)))
    adj=fl+V.T@fr;weak=fl+Q@fr;scale=max(np.linalg.norm(fl),np.linalg.norm(V.T@fr),1e-30);rng=np.random.default_rng(71);dv=rng.normal(size=len(v));test=rng.normal(size=len(w));we=abs(float(dv@(Q@test)-(V@dv)@test))/max(np.linalg.norm(dv)*np.linalg.norm(test),1e-30)
    # Relative out-of-span component of the strong traction mismatch in a fixed polynomial trace basis; not the K11 learned basis.
    Z=np.c_[np.ones(len(x)),x,x*x];Z=np.sqrt(wt[:,None])*Z;z=np.sqrt(wt[:,None])*(ts+tt);outside=np.linalg.norm(z-Z@np.linalg.lstsq(Z,z,rcond=None)[0])/max(np.linalg.norm(z),1e-30)
    row=dict(method=method,load=kind,source_nodes=len(s),target_nodes=len(t),constant_error=float(np.max(abs(P@np.ones(len(s))-1))),affine_error=float(np.max(abs(P@s-t))),commuting_error=float(np.max(abs(inc(len(t))@P-C@inc(len(s))))),virtual_work_probe_error=we,actual_interface_power_Nmm=abs(float(v@fl+w@fr)),weak_equilibrium_relative=float(np.linalg.norm(weak)/scale),adjoint_equilibrium_relative=float(np.linalg.norm(adj)/scale),strong_displacement_relative=norm(vs-vt)/max(norm(vs),norm(vt),1e-30),strong_traction_relative=norm(ts+tt)/max(norm(ts),norm(tt),1e-30),net_force_imbalance_N=float(np.linalg.norm(fl.reshape(-1,2).sum(axis=0)+fr.reshape(-1,2).sum(axis=0))),net_moment_imbalance_Nmm=abs(float(s@fl.reshape(-1,2)[:,0]+t@fr.reshape(-1,2)[:,0])),traction_residual_outside_quadratic_basis=float(outside),energy_Nmm=el+er,interior_equilibrium_N=max(eql,eqr),gmres_iterations=count[0],gmres_info=int(info),gmres_relative_error=float(np.linalg.norm(vg-v)/max(np.linalg.norm(v),1e-30)),min_transfer_weight=float(P.min()))
    row['affine_patch_max_error_mm']=float(max(np.max(abs(v.reshape(-1,2)-np.c_[np.full(len(s),.001),-.0003*s])),np.max(abs(w.reshape(-1,2)-np.c_[np.full(len(t),.001),-.0003*t])))) if kind=='affine' else None
    row['schur_relative_asymmetry']=float(np.linalg.norm(K-K.T)/max(np.linalg.norm(K),1e-30))
    arr=dict(s=s,t=t,P=P,R1=C,Q=Q,u_left=v,u_right=w,f_left=fl,f_right=fr,full_left=ul,full_right=ur)
    return row,arr

def grid(n,graded):
    y=np.linspace(0,1,n+1)
    if graded:y[1:-1:2]-=.35/n
    return y

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);a=p.parse_args();o=a.out;E.A.require(not o.exists() or not any(o.iterdir()),'Protected nonempty output');(o/'plots').mkdir(parents=True);(o/'interfaces').mkdir();pairs={'check':[(4,7,False)],'pilot':[(6,11,False),(6,11,True),(11,6,True)],'standard':[(6,11,False),(6,11,True),(11,6,True),(12,23,False),(12,23,True),(23,12,True)]}[a.study];loads=['affine','localized'] if a.study=='check' else ['affine','smooth','localized','bending'];methods=['linear_independent','linear_adjoint','mortar_adjoint','cochain_quadratic'];nr=32 if a.study=='check' else 64;nx=nr//2;yr=grid(nr,False);yc=grid(nr//2,False);refs={};refrows=[]
    for name,y,n in [('fine',yr,nx),('coarse',yc,nx//2)]:
        L,R=build(y,True,n),build(y,False,n)
        for k in loads:refs[name,k]=case(L,R,'linear_adjoint',k)
    def errors(ar,ref,side='left',field='u'):
        key='s' if side=='left' else 't';s,t=ar[key],ref[key];x,w=quad(s,t);a,b=ar[field+'_'+side],ref[field+'_'+side]
        if field=='f':a=solve(np.kron(mass(s),np.eye(2)),a);b=solve(np.kron(mass(t),np.eye(2)),b)
        aa=interp(s,x)@a.reshape(-1,2);bb=interp(t,x)@b.reshape(-1,2);return float(np.sqrt(np.sum(w[:,None]*(aa-bb)**2)/max(np.sum(w[:,None]*bb**2),1e-30)))
    for k in loads:
        r,ar=refs['fine',k];c,ac=refs['coarse',k];refrows.append(dict(load=k,fine_elements_y=nr,coarse_elements_y=nr//2,trace_relative_difference=errors(ac,ar),energy_relative_difference=abs(c['energy_Nmm']-r['energy_Nmm'])/max(r['energy_Nmm'],1e-30)))
    rows=[]
    for ns,nt,g in pairs:
        s,t=grid(ns,g),grid(nt,g);L,R=build(s,True,ns),build(t,False,nt)
        for k in loads:
            for m in methods:
                st=time.perf_counter();r,ar=case(L,R,m,k);ref,ra=refs['fine',k];key=f'S{ns}_T{nt}_G{int(g)}_{k}_{m}';r.update(case=key,graded=g,reference_trace_relative=errors(ar,ra),reference_right_trace_relative=errors(ar,ra,'right'),reference_left_traction_relative=errors(ar,ra,'left','f'),reference_right_traction_relative=errors(ar,ra,'right','f'),reference_energy_relative=abs(r['energy_Nmm']-ref['energy_Nmm'])/max(ref['energy_Nmm'],1e-30),runtime_s=time.perf_counter()-st);r['numerical_pass']=bool(r['interior_equilibrium_N']<1e-7 and r['weak_equilibrium_relative']<1e-8 and r['gmres_info']==0 and r['gmres_relative_error']<1e-7 and r['constant_error']<1e-10 and r['affine_error']<1e-10 and (m=='linear_independent' or max(r['commuting_error'],r['virtual_work_probe_error'],r['adjoint_equilibrium_relative'])<1e-8));rows.append(r);np.savez_compressed(o/'interfaces'/f'{key}.npz',**ar)
        B.table(o/'case_metrics.csv',rows);print(ns,nt,g,'completed',flush=True)
    paired=[]
    for ns,nt,g in pairs:
        for k in loads:
            group=[r for r in rows if r['source_nodes']==ns+1 and r['target_nodes']==nt+1 and r['graded']==g and r['load']==k];base=next(r for r in group if r['method']=='linear_adjoint')
            for r in group:
                if r is base:continue
                paired.append(dict(candidate=r['case'],baseline=base['case'],trace_relative_delta=r['reference_trace_relative']-base['reference_trace_relative'],strong_traction_delta=r['strong_traction_relative']-base['strong_traction_relative'],work_probe_delta=r['virtual_work_probe_error']-base['virtual_work_probe_error'],gmres_iteration_delta=r['gmres_iterations']-base['gmres_iterations']))
    B.table(o/'paired_comparisons.csv',paired);B.table(o/'reference_refinement.csv',refrows);B.dump(o/'experiment_plan.json',dict(pairs=pairs,loads=loads,methods=methods,reference_y_elements=nr,scope='Elastic FE-FE, nonmatching vertical trace, plane stress inherited material; cochain induced by nodal transfer on open line; no learned operator, fracture or adaptive history.'))
    B.dump(o/'source_hashes.json',dict(script=B.sha(Path(__file__).read_bytes()),mechanical=B.sha(Path(F.__file__).read_bytes())))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8));metrics=['virtual_work_probe_error','commuting_error','strong_traction_relative','reference_trace_relative']
    for z,k in zip(ax.flat,metrics):
        for i,m in enumerate(methods):
            vals=[max(r[k],1e-16) for r in rows if r['method']==m];z.scatter(np.full(len(vals),i),vals,s=13,label=m)
        z.set_yscale('log');z.set_xticks(range(len(methods)),methods,rotation=20,ha='right',fontsize=8);z.set_title(k);z.grid(alpha=.2)
    fig.tight_layout();fig.savefig(o/'plots/01_coupling_metrics.png',dpi=140);plt.close(fig)
    su=dict(stage='EC04A1',study=a.study,expected_cases=len(pairs)*len(loads)*len(methods),cases=len(rows),passed=sum(r['numerical_pass'] for r in rows),reference_pairs=len(refrows),EC04A1_numerical_pass=all(r['numerical_pass'] for r in rows),reference_convergence_certified=False,hybrid_FE_NO_validated=False,fracture_history_transfer_tested=False);B.dump(o/'EC04A1_summary.json',su)
    with zipfile.ZipFile(o/'EC04A1_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in o.rglob('*'):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(su,indent=2))
if __name__=='__main__':main()
