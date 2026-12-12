#!/usr/bin/env python3
"""Positive metric QP on archived EC01A/B supports. Numerical audit, not fracture calibration."""
import argparse,json,time,zipfile,traceback
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
import casadi as ca
from ec_moment_core import moments,operators,support
from EC01B_metric_fit import diagnostics,setup,rms,csvwrite,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def fit_positive(A,b,phi,ref,max_iter):
    s=np.sqrt(phi);Q=(A@sp.diags(s)).tocsc()
    norm=np.sqrt(np.asarray(Q.power(2).sum(axis=1)).ravel());norm=np.where(norm>1e-14,norm,1.)
    Q=(sp.diags(1/norm)@Q).tocsc();rhs=b/norm;zr=ref/s
    H=ca.DM(sp.eye(len(s),format='csc'));M=ca.DM(Q)
    solver=ca.conic('metric_qp','osqp',{'h':H.sparsity(),'a':M.sparsity()},
        {'osqp':{'verbose':False,'eps_abs':1e-9,'eps_rel':1e-9,'max_iter':max_iter,'polish':True},'error_on_fail':False,'print_time':False})
    r=solver(h=H,a=M,g=-zr,lba=rhs,uba=rhs,lbx=np.zeros(len(s)),ubx=np.full(len(s),np.inf))
    st=solver.stats();z=np.array(r['x']).ravel();la=np.array(r['lam_a']).ravel();lx=np.array(r['lam_x']).ravel()
    if not np.all(np.isfinite(np.r_[z,la,lx])):raise RuntimeError('Nonfinite QP result')
    raw=s*z;w=np.maximum(raw,0.);zp=w/s;dual=Q.T@la
    scale=max(1.,np.max(abs(zr)),np.max(abs(zp)),np.max(abs(dual)),np.max(abs(lx)))
    return w,dict(solver_status=str(st.get('return_status','unknown')),solver_success=bool(st.get('success',False)),raw_min_weight=float(raw.min()),clip_l2=float(np.linalg.norm(w-raw)),stationarity_rel=float(np.max(abs(zp-zr+dual+lx))/scale),dual_sign_rel=float(max(0.,lx.max())/scale),complementarity_rel=float(np.max(abs(zp*lx))/max(1.,np.max(abs(zp))*np.max(abs(lx)))),objective=float(.5*np.dot(zp-zr,zp-zr)))

def components(n,e,w,threshold):
    ee=e[w>threshold];g=sp.coo_matrix((np.ones(2*len(ee)),(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=(n,n)).tocsr()
    return int(connected_components(g,directed=False,return_labels=False))

def extra_fields(x,m,e,w,I,free):
    B,K,L=operators(len(x),e,w,m);X,Z=x.T;out={}
    for k,(a,b) in enumerate([(np.pi/24,np.pi/8),(2*np.pi/24,3*np.pi/8)]):
        u=np.cos(a*X)*np.cos(b*Z);f=(a*a+b*b)*u;err=L@u-f
        for name,mask in [('interior',I),('collar',~I),('full',np.ones(len(x),bool))]:
            out[f'cos{k+1}_{name}_rel']=rms(err[mask],m[mask])/max(rms(f[mask],m[mask]),1e-30)
    out['free_boundary_cos_solution_rel']=None
    if free:
        u=np.cos(np.pi*X/24)*np.cos(np.pi*Z/8);f=((np.pi/24)**2+(np.pi/8)**2)*u
        f-=np.dot(m,f)/m.sum();u-=np.dot(m,u)/m.sum();v=np.zeros(len(x))
        v[1:]=spsolve(K[1:,1:].tocsc(),(m*f)[1:]);v-=np.dot(m,v)/m.sum()
        if np.isfinite(v).all():out['free_boundary_cos_solution_rel']=rms(v-u,m)/max(rms(u,m),1e-30)
    ww=np.maximum(w,0);out['positive_weighted_edge_length_mm']=float(np.dot(ww,np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1))/max(ww.sum(),1e-30))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--ec01a',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--max-iter',type=int,default=40000);a=p.parse_args()
    pa,prev,out=a.ec01a,a.previous,a.out
    sb=json.loads((prev/'EC01B_summary.json').read_text());sa=json.loads((pa/'EC01A_summary.json').read_text())
    if not(sb.get('EC01B_moment_pass') and sb.get('study')=='standard' and sa.get('EC01A_pass') and sb['source_summary_sha256']==sha(pa/'EC01A_summary.json')):raise ValueError('Require matching passed standard EC01A/B')
    hashes=json.loads((prev/'source_hashes.json').read_text());names=sorted(hashes)
    if a.study=='check':names=['cartesian_24x8','K11_BASE']
    elif a.study=='pilot':names=['cartesian_24x8','jittered_24x8','local_refinement_24x8','hole_24x8','anisotropic_24x4','K11_BASE','K11_Z8']
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);(out/'operators').mkdir();rows=[];errors=[];prov={};maps=[]
    for name in names:
        ap=pa/'operators'/f'{name}.npz'
        if sha(ap)!=hashes[name]:raise ValueError('EC01A source hash mismatch '+name)
        with np.load(ap,allow_pickle=False) as f:x,m,e0,w0=[f[k] for k in ['coords','mass','edges','weights']]
        h,I=setup(name,x);old={tuple(sorted(map(int,p))):float(w) for p,w in zip(e0,w0)};prov[name]={'EC01A':sha(ap)}
        def evaluate(label,e,w,rad,extra):
            A,b=moments(x,e,m,I,h);bb=b.reshape(-1,5);mr=float(np.max(abs((A@w-b).reshape(-1,5))/np.maximum(np.max(abs(bb),axis=1),1e-30)[:,None]));diag=diagnostics(x,m,e,w,I,h)
            psd=bool(np.all(w>=0));tol=1e-10*max(w.max(),1e-30);nc=components(len(x),e,w,tol)
            mom=bool(mr<1e-7 and diag['affine_flux_rms']<1e-6 and diag['weighted_symmetry_rel']<1e-12 and diag['internal_flux_balance_rel']<1e-12 and diag['constant_gradient']==0)
            opt=bool(extra.get('solver_success',False) and all(extra.get(k,1)<1e-6 for k in ['stationarity_rel','dual_sign_rel','complementarity_rel']))
            passed=bool(mom and psd and opt and nc==1)
            row=dict(case=name,model=label,radius_factor=rad,nodes=len(x),edges=len(e),interior_nodes=int(I.sum()),moment_max_scaled_residual=mr,moment_pass=mom,PSD_by_weights=psd,QP_optimality_pass=opt,candidate_pass=passed,positive_components=components(len(x),e,w,0),effective_components=nc,effective_active_edges=int(np.sum(w>tol)),**diag,**extra_fields(x,m,e,w,I,psd and nc==1 and not name.startswith('hole')),**extra)
            rows.append(row);print(name,label,'moment',f'{mr:.2e}','smooth',f'{diag["smooth_operator_rel"]:.4g}','candidate',passed,flush=True);return row
        evaluate('legacy',e0,w0,None,{})
        for rad in (2.8,3.4):
            fp=prev/'operators'/f'{name}_fit_r{rad}.npz';prov[name][str(rad)]=sha(fp)
            with np.load(fp,allow_pickle=False) as f:
                if any(not np.array_equal(f[k],v) for k,v in [('coords',x),('mass',m),('interior',I),('h',h)]) or str(f['source_sha256'])!=hashes[name]:raise ValueError('EC01B source mismatch '+name)
                e=f['edges'];signed=f['weights']
            es,phi=support(x,h,rad,name.startswith('hole'))
            if not np.array_equal(e,es):raise ValueError('Support mismatch '+name)
            A,b=moments(x,e,m,I,h);keys=[tuple(map(int,p)) for p in e];ref=np.array([old.get(k,0.) for k in keys]);miss=len(set(old)-set(keys))
            deg=np.bincount(e.ravel(),minlength=len(x));r2=np.sum((x[e[:,1]]-x[e[:,0]])**2,axis=1);heur=4*(m[e[:,0]]+m[e[:,1]])/((deg[e[:,0]]+deg[e[:,1]])*r2)
            evaluate(f'heuristic_r{rad}',e,heur,rad,{});evaluate(f'signed_r{rad}',e,signed,rad,{})
            for kind,wr in [('positive',np.zeros(len(e))),('reference',ref)]:
                label=f'{kind}_r{rad}';t=time.perf_counter()
                try:
                    w,extra=fit_positive(A,b,phi,wr,a.max_iter);extra.update(reference_missing_edges=miss,elapsed_s=time.perf_counter()-t)
                    row=evaluate(label,e,w,rad,extra)
                    np.savez_compressed(out/'operators'/f'{name}_{label}.npz',coords=x,mass=m,edges=e,weights=w,interior=I,h=h,radius=rad,source_sha256=hashes[name],ec01b_sha256=prov[name][str(rad)],candidate_pass=row['candidate_pass'])
                    if rad==2.8 and name in ['K11_BASE','K11_Z8','jittered_24x8','local_refinement_24x8']:maps.append((name,label,x,e,w))
                except Exception as exc:
                    errors.append(dict(case=name,model=label,error=str(exc),traceback=traceback.format_exc()));print('ERROR',name,label,str(exc),flush=True)
    csvwrite(out/'metrics.csv',rows);(out/'errors.json').write_text(json.dumps(errors,indent=2));(out/'source_hashes.json').write_text(json.dumps(prov,indent=2))
    cand=[r for r in rows if r['model'].startswith(('positive_','reference_'))]
    summary=dict(stage='EC01C-A',study=a.study,point_clouds=len(names),records=len(rows),expected_candidates=4*len(names),candidate_records=len(cand),moment_pass_count=sum(r['moment_pass'] for r in cand),PSD_by_weights_count=sum(r['PSD_by_weights'] for r in cand),QP_optimality_pass_count=sum(r['QP_optimality_pass'] for r in cand),candidate_pass_count=sum(r['candidate_pass'] for r in cand),EC01CA_all_candidates_pass=len(cand)==4*len(names) and all(r['candidate_pass'] for r in cand),errors=len(errors),fracture_energy_certified=False,physical_validation=False,model_selected=False,source_summary_sha256=sha(prev/'EC01B_summary.json'),notes=['PSD is algebraic, not fracture calibration. Free-boundary cosine test restricted to rectangles. Solver nonconvergence is not infeasibility. Legacy reference zero on new edges.'])
    (out/'EC01CA_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    labels=['legacy','heuristic_r2.8','signed_r2.8','positive_r2.8','reference_r2.8'];lookup={(r['case'],r['model']):r for r in rows}
    for fn,keys in [('01_accuracy',['smooth_operator_rel','dirichlet_solution_rel']),('02_consistency_locality',['moment_max_scaled_residual','positive_weighted_edge_length_mm']),('03_boundary',['cos1_interior_rel','cos1_collar_rel']),('04_optimization',['stationarity_rel','complementarity_rel'])]:
        fig,axs=plt.subplots(1,2,figsize=(13,max(4,.5*len(names)+1)),sharey=True);y=np.arange(len(names))
        for i,label in enumerate(labels):
            for ax,key in zip(axs,keys):
                vals=[lookup.get((n,label),{}).get(key) for n in names];ax.barh(y+(i-2)*.15,[max(float(v),1e-16) if v is not None and np.isfinite(v) else np.nan for v in vals],height=.14,label=label);ax.set_xscale('log');ax.set_xlabel(key)
        axs[0].set_yticks(y,names);axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'plots'/f'{fn}.png',dpi=140);plt.close(fig)
    if maps:
        fig,axs=plt.subplots(len(maps),1,figsize=(11,2.5*len(maps)),squeeze=False)
        for ax,(name,label,x,e,w) in zip(axs[:,0],maps):
            mask=w>1e-10*max(w.max(),1e-30);ax.add_collection(LineCollection(x[e[mask]],linewidths=.2+2*np.sqrt(w[mask]/max(w.max(),1e-30)),colors='#268b91',alpha=.4));ax.scatter(*x.T,s=3,c='gray');ax.autoscale();ax.set_aspect('equal');ax.set_title(name+' '+label)
        fig.tight_layout();fig.savefig(out/'plots/05_active_edges.png',dpi=130);plt.close(fig)
    with zipfile.ZipFile(out/'EC01CA_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ['.csv','.json','.png','.npz']:z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2));return 0 if not errors else 2
if __name__=='__main__':raise SystemExit(main())
