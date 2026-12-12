#!/usr/bin/env python3
"""EC01C-B: boundary weak-form correction and guarded positive metrics."""
import argparse,json,time,zipfile,traceback,warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh,spsolve,MatrixRankWarning
from scipy.sparse.csgraph import connected_components
import casadi as ca
from ec_moment_core import moments,operators,incidence
from EC01B_metric_fit import sha,csvwrite,rms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

LX,LZ=24.,8.

def boundary(x,h,hole):
    pts=[];normals=[];weights=[];parts=[]
    for axis,at,sgn in [(0,0.,-1.),(0,LX,1.),(1,0.,-1.),(1,LZ,1.)]:
        other=1-axis;length=[LX,LZ][other];n=max(2,int(np.ceil(length/h[other])));ds=length/n
        for t in ((np.arange(n)[:,None]+.5+np.array([-1,1])[None,:]/(2*np.sqrt(3)))*ds).ravel():
            p=np.zeros(2);p[axis]=at;p[other]=t;normal=np.zeros(2);normal[axis]=sgn
            pts.append(p);normals.append(normal);weights.append(ds/2);parts.append(0)
    if hole:
        n=max(64,int(np.ceil(4*np.pi/min(h)))*2);theta=(np.arange(n)+.5)*2*np.pi/n
        v=np.column_stack((np.cos(theta),np.sin(theta)))
        pts.extend([12,4]+2*v);normals.extend(-v);weights.extend(np.full(n,4*np.pi/n));parts.extend(np.ones(n,int))
    p=np.array(pts);normal=np.array(normals);qweight=np.array(weights)
    tree=cKDTree(x/h);k=min(12,len(x));dist,ids=tree.query(p/h,k=k)
    rr=[];cc=[];vv=[];maxcond=0.
    for i,(d,j) in enumerate(zip(dist,ids)):
        a=np.vstack((np.ones(k),((x[j]-p[i])/h).T));s=1/(1+d*d);g=(a*s)@a.T
        if np.linalg.matrix_rank(g)<3:raise ValueError('Rank-deficient boundary trace')
        c=s*(a.T@np.linalg.solve(g,[1.,0.,0.]));rr.extend([i]*k);cc.extend(j);vv.extend(c);maxcond=max(maxcond,np.linalg.cond(g))
    T=sp.csr_matrix((vv,(rr,cc)),shape=(len(p),len(x)));near=sp.csr_matrix((np.ones(len(p)),(np.arange(len(p)),ids[:,0])),shape=T.shape)
    err=np.max(abs(T@np.column_stack((np.ones(len(x)),x))-np.column_stack((np.ones(len(p)),p))))
    return p,normal,qweight,T,near,dict(trace_affine_max_error=float(err),trace_max_l1=float(np.max(np.asarray(abs(T).sum(axis=1)))),trace_max_gram_condition=float(maxcond),boundary_length_mm=float(qweight.sum()),boundary_points=len(p)),np.array(parts)

def fields(x):
    X,Z=x.T;a=(X-12)/24;b=(Z-4)/8;zero=np.zeros(len(x));one=np.ones(len(x))
    yield 'x',a,np.column_stack((one/24,zero)),zero
    yield 'z',b,np.column_stack((zero,one/8)),zero
    yield 'xx',a*a,np.column_stack((2*a/24,zero)),one*(-2/24**2)
    yield 'xz',a*b,np.column_stack((b/24,a/8)),zero
    yield 'zz',b*b,np.column_stack((zero,2*b/8)),one*(-2/8**2)
    k=np.pi/24;l=np.pi/8
    u=np.cos(k*X)*np.cos(l*Z);g=np.column_stack((-k*np.sin(k*X)*np.cos(l*Z),-l*np.cos(k*X)*np.sin(l*Z)))
    yield 'cos',u,g,(k*k+l*l)*u
    u=np.sin(k*X)*np.cos(2*l*Z)+.2*np.cos(3*k*X);g=np.column_stack((k*np.cos(k*X)*np.cos(2*l*Z)-.6*k*np.sin(3*k*X),-2*l*np.sin(k*X)*np.sin(2*l*Z)))
    yield 'mixed',u,g,(k*k+4*l*l)*np.sin(k*X)*np.cos(2*l*Z)+.2*(3*k)**2*np.cos(3*k*X)

def quadrature(hole):
    s,w=np.polynomial.legendre.leggauss(48);X,Z=np.meshgrid(12*(s+1),4*(s+1));p=np.column_stack((X.ravel(),Z.ravel()));mass=(48*np.outer(w,w)).ravel()
    if hole:
        r=s+1;theta=(np.arange(128)+.5)*2*np.pi/128;R,Th=np.meshgrid(r,theta);p=np.vstack((p,np.column_stack((12+R.ravel()*np.cos(Th.ravel()),4+R.ravel()*np.sin(Th.ravel())))));mass=np.r_[mass,-(np.tile(w*r,(128,1))*2*np.pi/128).ravel()]
    return {name:float(np.dot(mass,np.sum(g*g,axis=1))) for name,u,g,f in fields(p)}

def prepare(x,m,h,hole):
    p,n,q,T,near,td,part=boundary(x,h,hole);probes=[];exact=quadrature(hole)
    for (name,u,g,f),(_,ub,gb,fb) in zip(fields(x),fields(p)):
        flux=q*np.sum(gb*n,axis=1);target=m*f+T.T@flux;nearest=m*f+near.T@flux
        probes.append(dict(name=name,u=u,f=f,flux=flux,target=target,nearest=nearest,energy=exact[name],trace_rel=float(np.linalg.norm(np.sqrt(q)*(T@u-ub))/max(np.linalg.norm(np.sqrt(q)*ub),1e-30))))
    return probes,td,(p,n,q,T,part)

def qp(A,b,e,x,I,phi,ref,lower,probes,beta,max_iter):
    s=np.sqrt(phi);S=sp.diags(s);Q=(A@S).tocsc();norm=np.sqrt(np.asarray(Q.power(2).sum(axis=1)).ravel());norm=np.maximum(norm,1e-14);Q=(sp.diags(1/norm)@Q).tocsc();rhs=b/norm;zr=ref/s;lb=lower/s
    B=incidence(len(x),e);blocks=[];targets=[]
    for d in probes[:5]:
        F=(B.T@sp.diags(B@d['u'])@S)[~I,:].tocsr();rn=np.sqrt(np.asarray(F.power(2).sum(axis=1)).ravel());rn=np.maximum(rn,1e-12)
        blocks.append(sp.diags(1/rn)@F);targets.append(d['target'][~I]/rn)
    R=sp.vstack(blocks).tocsc();t=np.concatenate(targets)
    H=(sp.eye(len(e),format='csc')+beta*(R.T@R)).tocsc();g=-zr-beta*(R.T@t)
    HH=ca.DM(H);QQ=ca.DM(Q);solver=ca.conic('boundary_qp','osqp',{'h':HH.sparsity(),'a':QQ.sparsity()},{'osqp':{'verbose':False,'eps_abs':1e-9,'eps_rel':1e-9,'max_iter':max_iter,'polish':True},'error_on_fail':False,'print_time':False})
    r=solver(h=HH,a=QQ,g=g,lba=rhs,uba=rhs,lbx=lb,ubx=np.full(len(e),np.inf));st=solver.stats();z=np.array(r['x']).ravel();la=np.array(r['lam_a']).ravel();lx=np.array(r['lam_x']).ravel()
    if not np.isfinite(np.r_[z,la,lx]).all():raise ValueError('Nonfinite QP result')
    # An infeasibility certificate is not a candidate vector.
    status=str(st.get('return_status','unknown'))
    if 'infeasible' in status.lower():raise ValueError('QP status: '+status)
    raw=z*s;w=np.maximum(raw,lower);z=w/s;d=H@z+g;dual=Q.T@la;scale=max(1,np.max(abs(d)),np.max(abs(dual)),np.max(abs(lx)))
    stat=float(np.max(abs(d+dual+lx))/scale);comp=float(np.max(abs((z-lb)*lx))/max(1,np.max(abs(z-lb))*np.max(abs(lx))))
    return w,dict(solver_status=status,solver_success=bool(st.get('success',False)),stationarity_rel=stat,dual_sign_rel=float(max(0,lx.max())/scale),complementarity_rel=comp,raw_floor_violation=float(np.max(np.maximum(lower-raw,0))),qp_pass=bool(st.get('success',False) and stat<1e-6 and comp<1e-6 and max(0,lx.max())/scale<1e-6),beta=beta)

def graph_metrics(x,m,e,w,I,h,probes):
    B,K,L=operators(len(x),e,w,m);A,b=moments(x,e,m,I,h);res=(A@w-b).reshape(-1,5);scale=np.maximum(np.max(abs(b.reshape(-1,5)),axis=1),1e-30);mr=float(np.max(abs(res)/scale[:,None]));tol=1e-10*max(w.max(),1e-30);active=w>tol;ee=e[active];adj=sp.coo_matrix((np.ones(2*len(ee)),(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=K.shape);nc=int(connected_components(adj,directed=False,return_labels=False));out=dict(moment_residual=mr,moment_pass=mr<1e-7,PSD_by_weights=bool(w.min()>=0),effective_components=nc,active_edges=int(active.sum()),edges=len(e),min_weight=float(w.min()),weighted_edge_mm=float(np.dot(w,np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1))/max(w.sum(),1e-30)))
    gap=None;evres=None
    if nc==1 and out['PSD_by_weights']:
        M=sp.diags(1/np.sqrt(m));F=(M@K@M).tocsc()
        try:
            vals,v=eigsh(F,k=3,sigma=-1e-6,which='LM',tol=1e-9);idx=np.argsort(vals);vals=vals[idx];v=v[:,idx];gap=float(vals[1]);evres=float(np.linalg.norm(F@v[:,1]-gap*v[:,1])/max(abs(gap),1e-30))
        except Exception as exc:out['eigen_error']=str(exc)
    out.update(spectral_gap=gap,spectral_residual=evres,spectral_pass=bool(gap is not None and gap>1e-10 and evres<1e-5))
    out['constant_residual']=float(np.max(abs(B@np.ones(len(x)))));out['symmetry_residual']=float(np.max(abs((K-K.T).data),initial=0.));rows=[]
    for d in probes:
        u=d['u'];target=d['target'];ku=K@u;diff=ku-target;f=d['f'];name=d['name'];rr=dict(field=name,energy_ratio=float(u@ku/d['energy']),trace_rel=d['trace_rel'],compatibility_defect=float(target.sum()),compatibility_relative=float(abs(target.sum())/max(np.sum(abs(target)),1e-30)),interior_flux_load_relative=float(np.linalg.norm((target-m*f)[I])/max(np.linalg.norm(target-m*f),1e-30)))
        # Relative weak residual with common full-domain denominator; contributions comparable even if local target vanishes.
        denom=max(np.linalg.norm(target/np.sqrt(m)),1e-12)
        for label,mask in [('interior',I),('collar',~I),('full',np.ones(len(x),bool))]:
            rr['weak_'+label+'_rel']=float(np.linalg.norm(diff[mask]/np.sqrt(m[mask]))/denom)
        rr['nearest_weak_full_rel']=float(np.linalg.norm((ku-d['nearest'])/np.sqrt(m))/max(np.linalg.norm(d['nearest']/np.sqrt(m)),1e-12));rr['solution_rel']=None;rr['solve_residual_rel']=None
        if name in ('cos','mixed') and nc==1 and out['PSD_by_weights']:
            rhs=target-m*target.sum()/m.sum();v=np.zeros(len(x));rr['rhs_projection_rel']=float(np.linalg.norm(rhs-target)/max(np.linalg.norm(target),1e-30))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error',MatrixRankWarning);v[1:]=spsolve(K[1:,1:].tocsc(),rhs[1:])
                v-=np.dot(m,v)/m.sum();uc=u-np.dot(m,u)/m.sum()
                if np.isfinite(v).all():rr['solution_rel']=rms(v-uc,m)/max(rms(uc,m),1e-30);rr['solve_residual_rel']=float(np.linalg.norm(K@v-rhs)/max(np.linalg.norm(rhs),1e-30))
            except (ValueError,RuntimeError,MatrixRankWarning):pass
        rows.append(rr)
    out.update(poly_collar_mean_rel=float(np.mean([r['weak_collar_rel'] for r in rows[:5]])),linear_energy_x_ratio=rows[0]['energy_ratio'],linear_energy_z_ratio=rows[1]['energy_ratio'],cos_solution_rel=rows[5]['solution_rel'],mixed_solution_rel=rows[6]['solution_rel'],cos_energy_ratio=rows[5]['energy_ratio'],mixed_energy_ratio=rows[6]['energy_ratio']);return out,rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--ec01a',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--max-iter',type=int,default=40000);a=p.parse_args();pa,prev,out=a.ec01a,a.previous,a.out
    sa=json.loads((pa/'EC01A_summary.json').read_text());sc=json.loads((prev/'EC01CA_summary.json').read_text());hashes=json.loads((prev/'source_hashes.json').read_text())
    if not(sa.get('EC01A_pass') and sa['study']=='standard' and sc['study']=='standard' and sc['errors']==0 and sc['candidate_records']==56):raise ValueError('Require completed EC01A and EC01CA standard')
    names=sorted(hashes)
    if a.study=='check':names=['cartesian_24x8','K11_BASE']
    elif a.study=='pilot':names=['cartesian_24x8','jittered_24x8','local_refinement_24x8','hole_24x8','anisotropic_24x4','K11_BASE','K11_Z8']
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);(out/'operators').mkdir();rows=[];fr=[];errors=[];prov={};maps=[]
    for name in names:
        ap=pa/'operators'/f'{name}.npz';cp=prev/'operators'/f'{name}_reference_r2.8.npz'
        if sha(ap)!=hashes[name]['EC01A']:raise ValueError('EC01A hash mismatch '+name)
        with np.load(ap,allow_pickle=False) as z:x,m,e0,w0=[z[k] for k in ['coords','mass','edges','weights']]
        with np.load(cp,allow_pickle=False) as z:
            if not bool(z['candidate_pass']) or str(z['source_sha256'])!=sha(ap) or str(z['ec01b_sha256'])!=hashes[name]['2.8'] or not np.array_equal(z['coords'],x) or not np.array_equal(z['mass'],m):raise ValueError('Reference provenance mismatch '+name)
            e,wca,I,h=[z[k] for k in ['edges','weights','interior','h']]
        prov[name]={'EC01A':sha(ap),'EC01CA':sha(cp)};hole=name.startswith('hole');probes,td,trace=prepare(x,m,h,hole);pnt,nrm,q,T,part=trace
        dist=np.linalg.norm((x[e[:,1]]-x[e[:,0]])/h,axis=1);phi=np.maximum((1-dist/2.8)**2,1e-14);old={tuple(k):v for k,v in zip(e0,w0)};oldmask=np.array([tuple(k) in old for k in e]);compact=(dist<2.2)|oldmask
        for label,mask,kind in [('legacy',None,'legacy'),('CA_reference',None,'CA'),('boundary_full',np.ones(len(e),bool),'plain'),('guarded_full',np.ones(len(e),bool),'guard'),('guarded_compact',compact,'compact')]:
            t=time.perf_counter()
            try:
                extra={};floor=None
                if kind=='legacy':ee,ww=e0,w0
                elif kind=='CA':ee,ww=e,wca
                else:
                    ee=e[mask];ref=wca[mask];floor=np.zeros(len(ee)) if kind=='plain' else .1*ref if kind=='guard' else .1*ref*oldmask[mask]
                    A,b=moments(x,ee,m,I,h);ww,extra=qp(A,b,ee,x,I,phi[mask],ref,floor,probes,1.,a.max_iter)
                r,detail=graph_metrics(x,m,ee,ww,I,h,probes);cand=kind not in ['legacy','CA'];r.update(case=name,model=label,**td,area_mm2=float(m.sum()),area_error_mm2=float(m.sum()-(192-4*np.pi if hole else 192)),legacy_edges_missing_from_CA=int(len(old)-oldmask.sum()),elapsed_s=time.perf_counter()-t,**extra)
                r['candidate_pass']=bool(cand and r.get('qp_pass',False) and r['moment_pass'] and r['PSD_by_weights'] and r['effective_components']==1 and r['spectral_pass'] and td['trace_affine_max_error']<1e-9 and r['constant_residual']<1e-12 and r['symmetry_residual']<1e-10)
                r['full_energy_bound_verified']=bool(kind=='guard' and np.array_equal(ee,e) and np.all(ww>=.1*wca));rows.append(r);fr.extend(dict(case=name,model=label,**v) for v in detail)
                if cand:
                    np.savez_compressed(out/'operators'/f'{name}_{label}.npz',coords=x,mass=m,edges=ee,weights=ww,interior=I,h=h,lower=floor,candidate_pass=r['candidate_pass'],source_sha256=prov[name]['EC01CA'],trace_points=pnt,trace_normals=nrm,trace_weights=q,trace_indptr=T.indptr,trace_indices=T.indices,trace_data=T.data,trace_shape=T.shape,trace_boundary_part=part)
                if name in ('K11_BASE','K11_Z8','local_refinement_24x8','hole_24x8') and label in ('CA_reference','guarded_compact'):maps.append((name,label,x,ee,ww))
                print(name,label,'moment',f'{r["moment_residual"]:.2e}','gap',r['spectral_gap'],'mixed',r['mixed_solution_rel'],'pass',r['candidate_pass'],flush=True)
            except Exception as exc:errors.append(dict(case=name,model=label,error=str(exc),traceback=traceback.format_exc()));print('ERROR',name,label,exc,flush=True)
    if not rows:raise RuntimeError('No records')
    csvwrite(out/'metrics.csv',rows);csvwrite(out/'field_metrics.csv',fr);(out/'errors.json').write_text(json.dumps(errors,indent=2));(out/'source_hashes.json').write_text(json.dumps(prov,indent=2));cand=[r for r in rows if r['model'] not in ('legacy','CA_reference')];lookup={(r['case'],r['model']):r for r in rows};labels=['legacy','CA_reference','boundary_full','guarded_full','guarded_compact']
    summary=dict(stage='EC01C-B',study=a.study,point_clouds=len(names),records=len(rows),expected_candidates=3*len(names),candidate_records=len(cand),candidate_pass_count=sum(r['candidate_pass'] for r in cand),by_model={l:dict(records=sum(r['model']==l for r in cand),passed=sum(r['model']==l and r['candidate_pass'] for r in cand)) for l in labels[2:]},full_energy_bound_count=sum(r['full_energy_bound_verified'] for r in cand),errors=len(errors),source_summary_sha256=sha(prev/'EC01CA_summary.json'),fracture_energy_certified=False,physical_validation=False,model_selected=False,notes=['Fixed archived masses and interior mask; soft affine trace weak collar residual, not exact boundary conditions. Boundary loads may reach interior nodes. Hole area mismatch retained and compatibility correction reported. Compact support is subset of archived support, retaining legacy edges present in that support; no full energy bound for compact. Failed optimization results are diagnostics only. No accuracy gate or independent validation.'])
    (out/'EC01CB_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    for fn,keys in [('01_boundary_energy',['poly_collar_mean_rel','linear_energy_z_ratio']),('02_manufactured_solutions',['cos_solution_rel','mixed_solution_rel']),('03_spectral_locality',['spectral_gap','active_edges']),('04_optimization',['moment_residual','stationarity_rel'])]:
        fig,axs=plt.subplots(1,2,figsize=(13,max(4,.48*len(names)+1)),sharey=True);y=np.arange(len(names))
        for i,l in enumerate(labels):
            for ax,key in zip(axs,keys):
                vals=[lookup.get((n,l),{}).get(key) for n in names];ax.barh(y+(i-2)*.15,[max(float(v),1e-16) if v is not None and np.isfinite(v) else np.nan for v in vals],height=.14,label=l);ax.set_xlabel(key)
                if key in ('spectral_gap','moment_residual','stationarity_rel','cos_solution_rel','mixed_solution_rel'):ax.set_xscale('log')
                if key=='linear_energy_z_ratio':ax.axvline(1,color='gray',ls='--',lw=.7)
        axs[0].set_yticks(y,names);axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'plots'/f'{fn}.png',dpi=140);plt.close(fig)
    if maps:
        fig,axs=plt.subplots(len(maps),1,figsize=(11,2.2*len(maps)),squeeze=False)
        for ax,(name,l,x,e,w) in zip(axs[:,0],maps):
            mask=w>1e-10*max(w.max(),1e-30);ax.add_collection(LineCollection(x[e[mask]],linewidths=.2+2*np.sqrt(w[mask]/max(w.max(),1e-30)),alpha=.45));ax.scatter(*x.T,s=3);ax.autoscale();ax.set_aspect('equal');ax.set_title(name+' '+l)
        fig.tight_layout();fig.savefig(out/'plots/05_active_edges.png',dpi=130);plt.close(fig)
    with zipfile.ZipFile(out/'EC01CB_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ('.csv','.json','.npz','.png'):z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2));return 0 if not errors else 2
if __name__=='__main__':raise SystemExit(main())
