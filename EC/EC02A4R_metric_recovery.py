#!/usr/bin/env python3
"""Targeted EC02A4 metric recovery. No coupled mechanics or history transfer.
Full QP retains original objective and support. Tensor QP is a restricted candidate.
"""
import argparse,csv,json,time,zipfile,traceback
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.optimize import linprog
import casadi as ca
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from EC02A1_variational_audit import Source,sha,dump
from EC02A4_localization import tensor,pack,trajectory,reconstruct,diff,stats,loading,NLEG,CENTERS
from ec_moment_core import support,moments
from ec_fracture_energy import rect,cal,K0,Potential
from EC02A3_damage_evolution import analytic

H=np.array([.5,.5]); TOL=1e-7; KTOL=1e-6; ELL=.025

def table(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def moment_error(A,b,w,nmom):
    rhs=b.reshape(-1,nmom);return float(np.max(np.abs((A@w-b).reshape(-1,nmom))/np.maximum(np.max(abs(rhs),axis=1),1e-30)[:,None]))

def scaled(A,b,phi,ref):
    s=np.sqrt(phi);Q=A@sp.diags(s);rn=np.sqrt(np.asarray(Q.power(2).sum(axis=1)).ravel());rn=np.where(rn>1e-14,rn,1.)
    return s,(sp.diags(1/rn)@Q).tocsc(),b/rn,ref/s

def feasibility(A,b,phi,ref,nmom,seconds):
    s,Q,rhs,zr=scaled(A,b,phi,ref);t=time.perf_counter();r=linprog(np.zeros(len(s)),A_eq=Q,b_eq=rhs,bounds=(0,None),method='highs',options={'time_limit':seconds,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    w=None;mr=None
    if r.x is not None and np.all(np.isfinite(r.x)):
        w=np.maximum(0,s*r.x);mr=moment_error(A,b,w,nmom)
        if mr>=TOL or min(r.x)<-1e-9:w=None
    return w,dict(lp_status=int(r.status),lp_message=str(r.message),lp_seconds=time.perf_counter()-t,lp_moment_residual=mr,lp_witness=w is not None)

def qp(A,b,phi,ref,nmom,initial,maxiter,seconds):
    s,Q,rhs,zr=scaled(A,b,phi,ref);z=ca.MX.sym('z',len(s));t=time.perf_counter()
    opt=ca.nlpsol('recovery','ipopt',{'x':z,'f':.5*ca.sumsqr(z-zr),'g':ca.DM(Q)@z}, {'ipopt.print_level':0,'ipopt.sb':'yes','print_time':False,'ipopt.max_iter':maxiter,'ipopt.max_cpu_time':seconds,'ipopt.tol':1e-10,'ipopt.acceptable_tol':1e-9,'ipopt.bound_relax_factor':0.,'error_on_fail':False})
    init=zr if initial is None else initial/s
    r=opt(x0=np.maximum(init,0),lbx=0,ubx=np.inf,lbg=rhs,ubg=rhs);st=opt.stats();v=np.array(r['x']).ravel();la=np.array(r['lam_g']).ravel();lx=np.array(r['lam_x']).ravel()
    if not np.all(np.isfinite(np.r_[v,la,lx])):raise ValueError('nonfinite interior-point output')
    raw=s*v;w=np.maximum(raw,0);zp=w/s;dual=Q.T@la;sc=max(1.,float(np.max(abs(zr))),float(np.max(abs(zp))),float(np.max(abs(dual))),float(np.max(abs(lx))))
    mr=moment_error(A,b,w,nmom);station=float(np.max(abs(zp-zr+dual+lx))/sc);sign=float(max(0.,lx.max())/sc);comp=float(np.max(abs(zp*lx))/max(1.,np.max(abs(zp))*np.max(abs(lx))))
    ok=bool(st.get('success',False) and mr<TOL and min(raw)>=-1e-10 and max(station,sign,comp)<KTOL)
    return w,dict(qp_status=str(st.get('return_status')),qp_success=bool(st.get('success')),qp_iterations=int(st.get('iter_count',0)),qp_seconds=time.perf_counter()-t,moment_residual=mr,stationarity_rel=station,dual_sign_rel=sign,complementarity_rel=comp,raw_min_weight=float(raw.min()),objective=float(.5*np.sum((zp-zr)**2)),qp_pass=ok)

def axis_problem(b,axis,rad,local):
    u=(b[:-1]+b[1:])/2;d=np.diff(b);n=len(u);I=(u>=H[axis]-1e-9)&(u<=b[-1]-H[axis]+1e-9);idx=np.full(n,-1);idx[I]=np.arange(I.sum());e=np.array([(i,j) for i in range(n) for j in range(i+1,n)],dtype=int);dist=u[e[:,1]]-u[e[:,0]];hh=.5*(d[e[:,0]]+d[e[:,1]]) if local else H[axis];r=dist/hh;keep=(r<rad-1e-7);e=e[keep];r=r[keep];dist=dist[keep];eta=dist/H[axis];rr=[];cc=[];vv=[]
    for end,sign in [(0,1),(1,-1)]:
        k=np.flatnonzero(I[e[:,end]]);i=idx[e[k,end]];rr.extend(np.c_[2*i,2*i+1].ravel());cc.extend(np.repeat(k,2));vv.extend(np.c_[sign*eta[k],eta[k]**2].ravel())
    A=sp.csr_matrix((vv,(rr,cc)),shape=(2*I.sum(),len(e)));rhs=np.c_[np.zeros(I.sum()),2*d[I]/H[axis]**2].ravel();phi=(1-r/rad)**2;ref=np.where(e[:,1]==e[:,0]+1,1/dist,0.)
    return e,A,rhs,phi,ref

def tensor_fit(xb,zb,rad,local,args):
    ans=[];rows=[]
    for axis,b in enumerate((xb,zb)):
        e,A,rhs,phi,ref=axis_problem(b,axis,rad,local);lp,lr=feasibility(A,rhs,phi,ref,2,args.lp_seconds);w,qr=qp(A,rhs,phi,ref,2,lp,args.max_iter,args.qp_seconds);rows.append(dict(axis='xz'[axis],**lr,**qr));ans.append((e,w))
    if not all(r['qp_pass'] for r in rows):return None,rows
    nx=len(xb)-1;nz=len(zb)-1;ex,wx=ans[0];ez,wz=ans[1];dx=np.diff(xb);dz=np.diff(zb)
    e=np.vstack([np.concatenate([ex+j*nx for j in range(nz)]),np.concatenate([ez*nx+i for i in range(nx)])]);w=np.r_[np.concatenate([wx*v for v in dz]),np.concatenate([wz*v for v in dx])]
    order=np.lexsort((e[:,1],e[:,0]));return (e[order],w[order]),rows

def validate(x,m,e,w,I):
    A,b=moments(x,e,m,I,H);mr=moment_error(A,b,w,5);P=pack(x,m,e,w);B,K=P[-2:];ee=e[w>1e-10*max(w.max(),1e-30)];adj=sp.coo_matrix((np.ones(len(ee)),(ee[:,0],ee[:,1])),shape=(len(x),len(x)));nc=int(connected_components(adj,directed=False,return_labels=False));gap=None;sr=None
    if nc==1 and min(w)>=0:
        M=sp.diags(m);ev,vec=eigsh(K,k=2,M=M,sigma=-1e-6,which='LM',tol=1e-9);j=np.argsort(ev)[1];gap=float(ev[j]);v=vec[:,j];sr=float(np.linalg.norm(K@v-gap*m*v)/max(np.linalg.norm(gap*m*v),1e-30))
    const=float(np.max(abs(K@np.ones(len(x))))/max(1.,float(abs(K).max())));sym=K-K.T;symrel=float(abs(sym).max()/max(1.,float(abs(K).max())))
    ok=bool(mr<TOL and min(w)>=0 and nc==1 and gap is not None and gap>1e-10 and sr<1e-5 and const<1e-12 and symrel<1e-12)
    return P,dict(moment_residual_2d=mr,components=nc,spectral_gap=gap,spectral_residual=sr,constant_rel=const,symmetry_rel=symrel,min_weight=float(w.min()),candidate_edges=len(e),active_edges=len(ee),metric_pass=ok)

def embed(e,w,target):
    d=dict(zip(map(tuple,e),w));idx=set(map(tuple,target));missing=sum(1 for k,v in d.items() if v>0 and k not in idx)
    return None if missing else np.array([d.get(tuple(k),0.) for k in target])

def reconstruct_grid(ind,axis):
    xb=np.linspace(0,24,49);zb=np.linspace(0,8,17);ids=np.asarray(ind['split_'+axis],int);b=xb if axis=='x' else zb;b=np.sort(np.r_[b,(b[ids]+b[ids+1])/2]);return (b,zb) if axis=='x' else (xb,b)

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--lp-seconds',type=float,default=5.);p.add_argument('--qp-seconds',type=float,default=60.);p.add_argument('--max-iter',type=int,default=200);a=p.parse_args();out=a.out
    src=Source(a.previous,'EC02A4_summary.json');s=src.summary
    if s['study']!='standard' or not s['EC02A4_numerical_pass']:raise ValueError('Require passed EC02A4 standard')
    here=Path(__file__);lock=json.loads(src.read('source_hashes.json'))
    for k,f in [('EC02A4_script','EC02A4_localization.py'),('EC02A3_script','EC02A3_damage_evolution.py'),('energy_module','ec_fracture_energy.py'),('audit_script','EC02A1_variational_audit.py'),('metric_module','EC01CA_positive_metric.py'),('moment_module','ec_moment_core.py')]:
        if lock[k]!=sha(here.with_name(f).read_bytes()):raise ValueError('Archived script hash mismatch '+f)
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    for d in ('plots','operators','trajectories'):(out/d).mkdir(parents=True,exist_ok=True)
    plan=json.loads(src.read('experiment_plan.json'));assert plan['evaluation_grid']==[576,256] and plan['steps_per_leg']==NLEG
    inds=json.loads(src.read('indicators.json'));attempt0={r['case']:r for r in json.loads(src.read('metric_attempts.json'))};refinfo={(r['center'],r['model'],float(r['ell_mm'])):r for r in csv.DictReader(src.read('reference_convergence.csv').decode().splitlines())};archive={(r['case'],r['operator'],r['model'],float(r['ell_mm']),r['center']):r for r in csv.DictReader(src.read('case_metrics.csv').decode().splitlines())};q,qm,_,_=rect(*plan['evaluation_grid']);cases=[(r,ax) for r in inds for ax in ('x','z') if a.study=='standard' or (r['center']=='original' and (a.study=='pilot' or ax=='z'))];attempts=[];metrics=[];comparisons=[];steps=[];errors=[];decisions=[];sources={};m0rows=[]
    dump(out/'source_hashes.json',dict(EC02A4=src.hash,EC02A4R_script=sha(here.read_bytes()),prior_hashes=lock,indicators=sha(src.read('indicators.json')),metric_attempts=sha(src.read('metric_attempts.json'))))
    dump(out/'experiment_plan.json',dict(study=a.study,cases=[f'adaptive_{ax}_{r["center"]}' for r,ax in cases],moment_tolerance=TOL,qp_KKT_tolerance=KTOL,lp_seconds=a.lp_seconds,qp_seconds=a.qp_seconds,max_iter=a.max_iter,selection='first accepted full QP at 2.8 then 3.4, else first verified tensor candidate, else labeled FV fallback; no reference-error selection',models=[['M2',ELL]],local_support='symmetric arithmetic mean cell widths, restricted axial candidate; attempted only if global tensor construction fails'))
    # exact M0 reference on the common evaluation points (not a new coupled solve)
    for center in sorted({r['center'] for r,_ in cases}):
        key=('ref_high','FV','M0',0.,center);r=archive[key];ar,dig=src.npz('trajectories/'+r['trajectory']);sources[r['trajectory']]=dig;v,_=reconstruct(ar['coords'],ar['D'][::NLEG],q);spatial=loading(q,center);y,_,c=cal(.35);loads=np.maximum.accumulate(ar['load'])[::NLEG];Y=y*(loads[:,None]*spatial[None,:])**2;exact=np.clip((1-np.sqrt(y/np.maximum(Y,y)))/c,0,1-1e-8);m0rows.append(dict(center=center,**diff(v,exact,q,qm)))
    for ind,axis in cases:
        center=ind['center'];name=f'adaptive_{axis}_{center}';print('CASE',name,flush=True)
        try:
            xb,zb=reconstruct_grid(ind,axis);fv=tensor(xb,zb);x,m,e0,w0,*_=fv;I=np.all((x>=H-1e-9)&(x<=np.array([24.,8.])-H+1e-9),axis=1);r=archive[(name,'FV','M2',ELL,center)];old,dig=src.npz('trajectories/'+r['trajectory']);sources[r['trajectory']]=dig
            if not np.array_equal(x,old['coords']) or not np.array_equal(m,old['mass']):raise ValueError('Recovered grid mismatch')
            if attempt0[name]['accepted']:raise ValueError('Expected failed prior metric')
            refrow=archive[('ref_high','FV','M2',ELL,center)];ref,dig=src.npz('trajectories/'+refrow['trajectory']);sources[refrow['trajectory']]=dig;refv,_=reconstruct(ref['coords'],ref['D'][::NLEG],q);okref=refinfo[(center,'M2',ELL)]['reference_agreement']=='True';oldv,_=reconstruct(x,old['D'][::NLEG],q)
            compar=dict(case=name,operator='FV_archived',reference_agreement=okref,solver_pass=r['passed']=='True',construction_seconds=0.,runtime_s=float(r['runtime_s']),FV_replay_max_abs=0.,**stats(old['D'][-1],x,m),**diff(oldv,refv,q,qm));comparisons.append(compar)
            # re-solve FV to verify source and measure current-run solve time
            d,t,l,ss,elapsed=trajectory(fv,'M2',ELL,center);replay=float(np.max(abs(d-old['D'])));assert replay<=2e-6 and all(z['passed'] for z in ss);compar['FV_replay_max_abs']=replay;compar['runtime_s']=elapsed
            candidates={};selected=None;tensor_selected=None
            for rad in (2.8,3.4):
                start=time.perf_counter();T,arows=tensor_fit(xb,zb,rad,False,a);attempts.extend(dict(case=name,method='tensor_axis',radius=rad,**z) for z in arows);Tstart=time.perf_counter()-start;tw=None
                e,phi=support(x,H,rad);A,b=moments(x,e,m,I,H);oldweights=dict(zip(map(tuple,e0),w0));wr=np.array([oldweights.get(tuple(k),0.) for k in e]);orig=next(v for v in attempt0[name]['attempts'] if v['radius']==rad)
                if T is not None:
                    te,tw0=T;P,vr=validate(x,m,te,tw0,I);tw=embed(te,tw0,e);witness=tw is not None and moment_error(A,b,tw,5)<TOL
                    label=f'tensor_r{rad:g}';metrics.append(dict(case=name,operator=label,radius=rad,construction_seconds=Tstart,full_support_witness=bool(witness),**vr))
                    if vr['metric_pass']:
                        candidates[label]=(P,Tstart);tensor_selected=tensor_selected or label
                    if not witness:tw=None
                start=time.perf_counter();lp,lr=feasibility(A,b,phi,wr,5,a.lp_seconds);initial=lp if lp is not None else tw;w,qr=qp(A,b,phi,wr,5,initial,a.max_iter,a.qp_seconds);P,vr=validate(x,m,e,w,I);elapsed=time.perf_counter()-start;label=f'full_r{rad:g}';accepted=bool(qr['qp_pass'] and vr['metric_pass']);attempts.append(dict(case=name,method='full_QP',radius=rad,original_status=orig.get('solver_status'),original_moment=orig.get('moment_residual'),initialization='LP' if lp is not None else 'tensor_witness' if tw is not None else 'reference',tensor_feasible_witness=tw is not None,**lr,**qr,accepted=accepted));metrics.append(dict(case=name,operator=label,radius=rad,construction_seconds=elapsed+(Tstart if lp is None and tw is not None else 0),full_support_witness=bool(qr["moment_residual"]<TOL and qr["raw_min_weight"]>=-1e-10),**dict(vr,metric_pass=accepted)))
                print(label,qr['qp_status'],qr['moment_residual'], 'accepted',accepted,flush=True)
                if accepted:candidates[label]=(P,metrics[-1]['construction_seconds']);selected=label;break
            if tensor_selected is None:
                start=time.perf_counter();T,arows=tensor_fit(xb,zb,3.4,True,a);attempts.extend(dict(case=name,method='local_tensor_axis',radius=3.4,**z) for z in arows)
                if T is not None:
                    P,vr=validate(x,m,*T,I);label='tensor_local_r3.4';elapsed=time.perf_counter()-start;metrics.append(dict(case=name,operator=label,radius=3.4,construction_seconds=elapsed,full_support_witness=False,**vr))
                    if vr['metric_pass']:candidates[label]=(P,elapsed);tensor_selected=label
            selected=selected or tensor_selected or 'FV_fallback';decisions.append(dict(case=name,selected=selected,recovered=selected!='FV_fallback',FV_replay_max_abs=replay,reference_agreement=okref))
            for label,(P,construction) in candidates.items():
                xx,mm,ee,ww,*_=P;np.savez_compressed(out/'operators'/f'{name}__{label}.npz',coords=xx,mass=mm,edges=ee,weights=ww,interior=I,h=H,candidate_pass=True,source_trajectory_sha256=sources[r['trajectory']]);D,t,l,ss,elapsed=trajectory(P,'M2',ELL,center);np.savez_compressed(out/'trajectories'/f'{name}__{label}.npz',coords=x,mass=m,D=D,time=t,load=l);v,_=reconstruct(x,D[::NLEG],q);comparisons.append(dict(case=name,operator=label,reference_agreement=okref,solver_pass=all(z['passed'] for z in ss),construction_seconds=construction,runtime_s=elapsed,FV_replay_max_abs=replay,**stats(D[-1],x,m),**diff(v,refv,q,qm)));steps.extend(dict(case=name,operator=label,**z) for z in ss)
        except Exception as exc:
            errors.append(dict(case=name,error=repr(exc),traceback=traceback.format_exc()));print(errors[-1],flush=True)
        dump(out/'attempts.json',attempts);dump(out/'errors.json',errors)
    for name,rows in [('metric_metrics',metrics),('damage_comparison',comparisons),('step_metrics',steps),('decisions',decisions),('M0_exact_reference',m0rows)]:table(out/(name+'.csv'),rows)
    dump(out/'source_trajectories.json',sources)
    # actual numerical results only; missing methods are omitted
    fig,ax=plt.subplots(figsize=(10,4));rr=[r for r in attempts if r['method']=='full_QP'];j=np.arange(len(rr));ax.semilogy(j,[max(r['original_moment'],1e-16) for r in rr],'o',label='Archived OSQP');ax.semilogy(j,[max(r['moment_residual'],1e-16) for r in rr],'s',label='Interior point');ax.axhline(TOL,ls='--',color='gray');ax.set_xticks(j,[r['case'].replace('adaptive_','')+' r'+str(r['radius']) for r in rr],rotation=35,ha='right');ax.set_ylabel('Moment residual');ax.legend();fig.tight_layout();fig.savefig(out/'plots/01_moment_recovery.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));labels=list(dict.fromkeys(r['operator'] for r in comparisons));names=[f'adaptive_{ax}_{r["center"]}' for r,ax in cases];j=np.arange(len(names));bw=.8/max(1,len(labels));
    for k,label in enumerate(labels):
        vals={r['case']:r['final_rel_l2'] for r in comparisons if r['operator']==label};ax.bar(j-.4+bw*(k+.5),[vals.get(n,np.nan) for n in names],bw,label=label)
    ax.set_xticks(j,[n.replace('adaptive_','') for n in names],rotation=25);ax.set_ylabel('Final relative L2 to A4 fine reference');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'plots/02_damage_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));rr=metrics;ax.bar(np.arange(len(rr)),[r['construction_seconds'] for r in rr]);ax.set_xticks(np.arange(len(rr)),[r['case'].replace('adaptive_','')+' '+r['operator'] for r in rr],rotation=45,ha='right',fontsize=7);ax.set_ylabel('Construction seconds (including verification as recorded)');fig.tight_layout();fig.savefig(out/'plots/03_construction_cost.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.bar([r['center'] for r in m0rows],[r['max_knot_rel_l2'] for r in m0rows]);ax.axhline(.02,ls='--',color='gray');ax.set_ylabel('Archived fine M0 vs exact M0, max knot relative L2');fig.tight_layout();fig.savefig(out/'plots/04_M0_exact_reference.png',dpi=150);plt.close(fig)
    summary=dict(stage='EC02A4R',study=a.study,expected_geometries=len(cases),completed_geometries=len(decisions),recovered_geometries=sum(r['recovered'] for r in decisions),full_QP_recovered=sum(r['selected'].startswith('full') for r in decisions),fallback_geometries=sum(not r['recovered'] for r in decisions),metric_candidates_passed=sum(r['metric_pass'] for r in metrics),damage_cases=len(comparisons),damage_steps=len(steps),passed_damage_steps=sum(r['passed'] for r in steps),M0_exact_reference_records=len(m0rows),errors=len(errors),EC02A4R_numerical_pass=bool(len(decisions)==len(cases) and not errors and all(r['solver_pass'] for r in comparisons)),all_metrics_recovered=bool(len(decisions)==len(cases) and all(r['recovered'] for r in decisions)),physical_validation=False,dynamic_history_transfer=False,notes='Full QP original support/objective; tensor is a restricted alternative. LP time limit is unresolved, not infeasible. A verified tensor witness establishes numerical feasibility of full support if embedded. Selection before damage comparison, not tuned on reference error. Only M2 ell .025 on original A4 refined grids. M0 exact reference checked independently; M1 and M2 .001 under-resolved references not refined here.')
    dump(out/'EC02A4R_summary.json',summary)
    with zipfile.ZipFile(out/'EC02A4R_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if summary['EC02A4R_numerical_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
