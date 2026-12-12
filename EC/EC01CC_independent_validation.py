#!/usr/bin/env python3
"""EC01CC: independent spatial verification; no physical fracture certification."""
import argparse,json,time,zipfile,traceback
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu
from EC01A_compatible_graph import rect,rect_edges
from EC01B_metric_fit import sha,rms,csvwrite
from EC01CA_positive_metric import fit_positive
from EC01CB_boundary_metric import prepare,qp,graph_metrics
from ec_moment_core import support,moments,operators
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RADII=(2.2,2.4,2.6,2.8)
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))
def read(p):return json.loads(p.read_text())
def mr(A,b,w):
    bb=b.reshape(-1,5);return float(np.max(abs((A@w-b).reshape(-1,5))/np.maximum(np.max(abs(bb),axis=1),1e-30)[:,None]))
def ok(r):return bool(r['moment_pass'] and r['PSD_by_weights'] and r['effective_components']==1 and r['spectral_pass'] and r['constant_residual']<1e-12 and r['symmetry_residual']<1e-10)

def cloud(family,nx,nz,seed):
    h=np.array([24/nx,8/nz]);x,m=rect(nx,nz);rng=np.random.default_rng(seed);hole=family.startswith('hole');aux={}
    if family in ('jitter','hole_raw','hole_quad'):x+=rng.uniform(-.23,.23,x.shape)*h
    if family=='local':
        center=rng.uniform(7,17);z0=rng.uniform(2.5,5.5);near=((x[:,0]-center)/(2.4*h[0]))**2+((x[:,1]-z0)/(2.2*h[1]))**2<1
        aux={'refinement_center_x':float(center),'refinement_center_z':float(z0)}
        children=x[near,None,:]+np.array([[-.25,-.25],[-.25,.25],[.25,-.25],[.25,.25]])*h
        x=np.vstack((x[~near],children.reshape(-1,2)));m=np.r_[m[~near],np.repeat(m[near]/4,4)]
    if hole:
        keep=np.linalg.norm(x-[12,4],axis=1)>2.;x=x[keep];m=m[keep];aux['raw_area_mm2']=float(m.sum())
        if family=='hole_quad':
            q,_=rect(nx*12,nz*12);q=q[np.linalg.norm(q-[12,4],axis=1)>2.];_,idx=cKDTree(x).query(q);m=np.bincount(idx,minlength=len(x)).astype(float)
            if np.any(m<=0):raise ValueError('Zero quadrature mass')
            m*=(192-4*np.pi)/m.sum()
    I=np.all((x>=h-1e-9)&(x<=np.array([24,8])-h+1e-9),axis=1)
    if hole:I&=np.linalg.norm(x-[12,4],axis=1)>=2+max(h)-1e-9
    if not I.any():raise ValueError('No interior')
    t0=time.perf_counter()
    if family in ('cartesian','k11_x','k11_z'):e,w,_=rect_edges(nx,nz)
    else:
        e,_=support(x,h,1.8,hole);deg=np.bincount(e.ravel(),minlength=len(x));r2=np.sum((x[e[:,1]]-x[e[:,0]])**2,axis=1);w=4*(m[e[:,0]]+m[e[:,1]])/((deg[e[:,0]]+deg[e[:,1]])*r2)
    aux['legacy_edge_build_s']=time.perf_counter()-t0
    return x,m,e,w,I,h,hole,aux

def independent_fields(x):
    X,Z=x.T
    for name,k,l,phase,phasez in [('mode_21',2*np.pi/24,np.pi/8,0.,0.),('shifted_12',np.pi/24,2*np.pi/8,.31,-.23)]:
        a=k*X+phase;b=l*Z+phasez;u=np.cos(a)*np.cos(b);g=np.column_stack((-k*np.sin(a)*np.cos(b),-l*np.cos(a)*np.sin(b)))
        yield name,u,g,(k*k+l*l)*u
    a=(X-9.3)/1.7;b=(Z-5.1)/1.15;u=np.exp(-.5*(a*a+b*b));g=np.column_stack((-a*u/1.7,-b*u/1.15));f=((1-a*a)/1.7**2+(1-b*b)/1.15**2)*u
    yield 'localized_gaussian',u,g,f

def exact_energy(hole):
    s,w=np.polynomial.legendre.leggauss(64);X,Z=np.meshgrid(12*(s+1),4*(s+1));p=np.column_stack((X.ravel(),Z.ravel()));m=(48*np.outer(w,w)).ravel()
    if hole:
        r=s+1;th=(np.arange(192)+.5)*2*np.pi/192;R,T=np.meshgrid(r,th);p=np.vstack((p,np.column_stack((12+R.ravel()*np.cos(T.ravel()),4+R.ravel()*np.sin(T.ravel())))));m=np.r_[m,-(np.tile(w*r,(192,1))*2*np.pi/192).ravel()]
    return {n:float(m@np.sum(g*g,axis=1)) for n,u,g,f in independent_fields(p)}

def evaluate(x,m,e,w,I,trace,hole):
    _,K,L=operators(len(x),e,w,m);p,n,q,T,_=trace;energy=exact_energy(hole);rows=[];t=time.perf_counter();lu=splu(K[1:,1:].tocsc());factor=time.perf_counter()-t
    for (name,u,g,f),(_,ub,gb,_) in zip(independent_fields(x),independent_fields(p)):
        flux=q*np.sum(gb*n,axis=1);rhs=m*f+T.T@flux;pr=rhs-m*rhs.sum()/m.sum();t=time.perf_counter();v=np.r_[0.,lu.solve(pr[1:])];solve=time.perf_counter()-t
        v-=m@v/m.sum();uc=u-m@u/m.sum();err=K@u-rhs;den=max(np.linalg.norm(rhs/np.sqrt(m)),1e-30)
        rows.append(dict(field=name,solution_rel=rms(v-uc,m)/max(rms(uc,m),1e-30),interior_derivative_rel=rms((L@u-f)[I],m[I])/max(rms(f[I],m[I]),1e-30),weak_full_rel=float(np.linalg.norm(err/np.sqrt(m))/den),weak_collar_rel=float(np.linalg.norm(err[~I]/np.sqrt(m[~I]))/den),energy_ratio=float(u@(K@u)/energy[name]),trace_rel=float(np.linalg.norm(np.sqrt(q)*(T@u-ub))/max(np.linalg.norm(np.sqrt(q)*ub),1e-30)),rhs_compatibility_rel=float(abs(rhs.sum())/max(np.sum(abs(rhs)),1e-30)),rhs_projection_rel=float(np.linalg.norm(pr-rhs)/max(np.linalg.norm(rhs),1e-30)),solve_residual_rel=float(np.linalg.norm(K@v-pr)/max(np.linalg.norm(pr),1e-30)),factor_s=factor,solve_s=solve))
    if not all(np.isfinite(v) for r in rows for k,v in r.items() if k!='field'):raise ValueError('Nonfinite field metric')
    return rows

def specs(study):
    dev=[('jitter',24,8,31001),('local',24,8,31002),('hole_quad',24,8,31003)]
    test=[(f,n,n//3,s) for f,s in [('jitter',71001),('local',71002),('hole_quad',71003)] for n in (24,48)]
    if study=='check':return dev[:1],[test[0],('k11_z',144,4,0)]
    if study=='pilot':return dev,test+[('k11_z',144,n,0) for n in (4,8)]
    return dev,test+[('hole_raw',n,n//3,71003) for n in (24,48)]+[('k11_z',144,n,0) for n in (4,8,16,32)]+[('k11_x',n,16,0) for n in (36,72,144)]+[('cartesian',n,n//3,0) for n in (24,48,96)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--ec01ca',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--max-iter',type=int,default=40000);a=p.parse_args();out=a.out
    cb=read(a.previous/'EC01CB_summary.json');ca=read(a.ec01ca/'EC01CA_summary.json')
    if cb['study']!='standard' or cb['full_energy_bound_count']!=14 or cb['source_summary_sha256']!=sha(a.ec01ca/'EC01CA_summary.json') or ca['study']!='standard':raise ValueError('Require matching EC01CA/CB standard summaries')
    prior={};hashes=read(a.previous/'source_hashes.json')
    for n in ('K11_BASE','K11_Z8'):
        cp=a.ec01ca/'operators'/f'{n}_reference_r2.8.npz';bp=a.previous/'operators'/f'{n}_guarded_full.npz'
        with np.load(cp,allow_pickle=False) as c,np.load(bp,allow_pickle=False) as b:
            if sha(cp)!=hashes[n]['EC01CA'] or str(b['source_sha256'])!=sha(cp) or not bool(c['candidate_pass']) or not bool(b['candidate_pass']) or not all(np.array_equal(c[k],b[k]) for k in ('coords','mass','edges')) or not np.all(b['weights']>=.1*c['weights']):raise ValueError('Archived K11 provenance/energy bound mismatch')
            prior[n]={'CA_sha256':sha(cp),'CB_sha256':sha(bp),'energy_bound_verified':True,'nodes':len(c['coords'])}
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);(out/'operators').mkdir();dump(out/'source_hashes.json',{'CA_summary':sha(a.ec01ca/'EC01CA_summary.json'),'CB_summary':sha(a.previous/'EC01CB_summary.json'),'archived_K11':prior})
    rows=[];fr=[];attempts=[];fail=[];dev,test=specs(a.study);selected=[]
    def run_case(spec,split,policy):
        family,nx,nz,seed=spec;name=f'{family}_{nx}x{nz}_s{seed}';x,m,e0,w0,I,h,hole,aux=cloud(*spec);probes,td,trace=prepare(x,m,h,hole);base=dict(case=name,split=split,family=family,nx=nx,nz=nz,seed=seed,nodes=len(x),hx=float(h[0]),hz=float(h[1]),area=float(m.sum()),area_error=float(m.sum()-(192-4*np.pi if hole else 192)),**aux)
        def record(model,e,w,elapsed,rad,passed,gm):
            row=dict(**base,model=model,radius=rad,construction_s=elapsed,accepted=bool(passed),**gm);rows.append(row)
            if split=='heldout' and (passed or model=='legacy') and gm['effective_components']==1 and gm['PSD_by_weights']:
                try:fr.extend(dict(**base,model=model,**d) for d in evaluate(x,m,e,w,I,trace,hole))
                except Exception as ex:fail.append(dict(case=name,model=model,error=str(ex),traceback=traceback.format_exc()))
            np.savez_compressed(out/'operators'/f'{split}_{name}_{model}.npz',coords=x,mass=m,edges=e,weights=w,interior=I,h=h,accepted=passed,radius=rad,trace_points=trace[0],trace_normals=trace[1],trace_weights=trace[2],trace_indptr=trace[3].indptr,trace_indices=trace[3].indices,trace_data=trace[3].data,trace_shape=trace[3].shape)
            return row
        t0=time.perf_counter();gm,_=graph_metrics(x,m,e0,w0,I,h,probes);record('legacy',e0,w0,aux['legacy_edge_build_s']+time.perf_counter()-t0,0.,False,gm)
        old={tuple(k):v for k,v in zip(e0,w0)};ref_pass=False;start=time.perf_counter()
        for rad in (2.8,3.4):
            try:
                e,phi=support(x,h,rad,hole);r=np.array([old.get(tuple(k),0.) for k in e]);A,b=moments(x,e,m,I,h)
                if mr(A,b,r)<1e-7:wc=r;opt=True;status='reference_feasible_within_tolerance'
                else:
                    wc,d=fit_positive(A,b,phi,r,a.max_iter);opt=d['solver_success'] and all(d[k]<1e-6 for k in ('stationarity_rel','dual_sign_rel','complementarity_rel'));status=d['solver_status']
                gm,_=graph_metrics(x,m,e,wc,I,h,probes);ref_pass=bool(opt and ok(gm));attempts.append(dict(**base,model='CA',radius=rad,status=status,accepted=ref_pass,moment_residual=gm['moment_residual'],spectral_gap=gm['spectral_gap']))
                if ref_pass:break
            except Exception as ex:attempts.append(dict(**base,model='CA',radius=rad,status=str(ex),accepted=False))
        if not ref_pass:raise RuntimeError('No admissible reference at 2.8/3.4')
        ca_time=time.perf_counter()-start;cr=record('CA',e,wc,ca_time,rad,True,gm);ca_gap=gm['spectral_gap'];ca_boundary=gm['poly_collar_mean_rel'];ca_rad=rad
        dist=np.linalg.norm((x[e[:,1]]-x[e[:,0]])/h,axis=1);oldmask=np.array([tuple(k) in old for k in e]);fullmask=np.ones(len(e),bool)
        def attempt(radius,full):
            t=time.perf_counter();mask=fullmask if full else (dist<radius)|oldmask;ee=e[mask];ref=wc[mask];lower=.1*ref if full else .1*ref*oldmask[mask]
            try:
                A,b=moments(x,ee,m,I,h);w,d=qp(A,b,ee,x,I,phi[mask],ref,lower,probes,1.,a.max_iter);g,_=graph_metrics(x,m,ee,w,I,h,probes)
                accepted=bool(d['qp_pass'] and ok(g) and np.all(w>=lower) and g['spectral_gap']>=.5*ca_gap and g['poly_collar_mean_rel']<=1.001*ca_boundary)
                elapsed=time.perf_counter()-t;attempts.append(dict(**base,model='full' if full else 'compact',radius=radius,status=d['solver_status'],accepted=accepted,moment_residual=g['moment_residual'],spectral_gap=g['spectral_gap'],boundary=g['poly_collar_mean_rel'],elapsed_s=elapsed))
                return ee,w,g,radius,accepted,elapsed
            except Exception as ex:attempts.append(dict(**base,model='full' if full else 'compact',radius=radius,status=str(ex),accepted=False,elapsed_s=time.perf_counter()-t));return None
        start=time.perf_counter();chosen=None
        for rr in RADII:
            if rr>=ca_rad:break
            c=attempt(rr,False)
            if c and c[4]:chosen=c;break
        adaptive_search=time.perf_counter()-start
        full=attempt(ca_rad,True);full_elapsed=attempts[-1]['elapsed_s']
        if full and full[4]:record('guarded_full',full[0],full[1],ca_time+full[5],full[3],True,full[2])
        route='compact'
        if chosen is None:
            adaptive_search+=full_elapsed
            if full and full[4]:chosen=full;route='full'
            else:chosen=(e,wc,gm,ca_rad,True,0.);route='CA_fallback'
        ar=record('adaptive',chosen[0],chosen[1],ca_time+adaptive_search,chosen[3],True,chosen[2]);ar['adaptive_route']=route
        if policy:selected.append(dict(case=name,policy=policy,adaptive_route=route,selected_radius=ar['radius'] if policy=='adaptive' else cr['radius']))
        print(split,name,'adaptive',route,chosen[3],'CA gap',ca_gap,flush=True)
    for spec in dev:
        try:run_case(spec,'development',None)
        except Exception as ex:fail.append(dict(case=str(spec),split='development',error=str(ex),traceback=traceback.format_exc()));print('ERROR',spec,ex,flush=True)
    ds={}
    for model in ('CA','adaptive'):
        rr=[r for r in rows if r['split']=='development' and r['model']==model];ds[model]=float(np.mean([np.mean([r['cos_solution_rel'],r['mixed_solution_rel'],abs(r['cos_energy_ratio']-1),abs(r['mixed_energy_ratio']-1)]) for r in rr])) if len(rr)==len(dev) and all(r['cos_solution_rel'] is not None and r['mixed_solution_rel'] is not None for r in rr) else None
    policy='adaptive' if ds['adaptive'] is not None and ds['CA'] is not None and ds['adaptive']<ds['CA'] else 'CA'
    lock=dict(policy=policy,development_scores=ds,development_specs=dev,heldout_specs=test,selection_valid=all(v is not None for v in ds.values()),support_radii=RADII,guard_factor=.1,min_gap_ratio=.5,boundary_max_ratio=1.001,selection_rule='Minimum development mean of cos/mixed solution relative errors and absolute energy ratio errors; ties CA. Held-out fields never select support or policy.');dump(out/'policy_lock.json',lock)
    for spec in test:
        try:run_case(spec,'heldout',policy)
        except Exception as ex:fail.append(dict(case=str(spec),split='heldout',error=str(ex),traceback=traceback.format_exc()));print('ERROR',spec,ex,flush=True)
    for file,data in [('metrics',rows),('attempts',attempts),('field_metrics',fr),('selected',selected)]:
        if data:csvwrite(out/(file+'.csv'),data)
    # Independent manufactured-field replay on actual archived K11 geometries; not used for selection.
    replay=[]
    for n in ('K11_BASE','K11_Z8'):
        for label,path in [('CA',a.ec01ca/'operators'/f'{n}_reference_r2.8.npz'),('guarded_full',a.previous/'operators'/f'{n}_guarded_full.npz')]:
            try:
                with np.load(path,allow_pickle=False) as d:x,m,e,w,I,h=[d[k] for k in ('coords','mass','edges','weights','interior','h')]
                _,_,trace=prepare(x,m,h,False)
                replay.extend(dict(case=n,model=label,**r) for r in evaluate(x,m,e,w,I,trace,False))
            except Exception as ex:fail.append(dict(case=n,model=label,error=str(ex),traceback=traceback.format_exc()))
    if replay:csvwrite(out/'actual_K11_replay.csv',replay)
    dump(out/'errors.json',fail)
    agg={}
    for model in ('legacy','CA','guarded_full','adaptive'):
        rr=[r for r in fr if r['model']==model];agg[model]=dict(records=len(rr),mean_solution_rel=float(np.mean([r['solution_rel'] for r in rr])) if rr else None,mean_abs_energy_error=float(np.mean([abs(r['energy_ratio']-1) for r in rr])) if rr else None,max_solve_residual=float(max(r['solve_residual_rel'] for r in rr)) if rr else None)
    # Matched comparison prevents missing guarded-full candidates from biasing averages.
    keys_by_model={model:{(r['case'],r['field']) for r in fr if r['model']==model} for model in agg}
    common=set.intersection(*keys_by_model.values());matched={}
    for model in agg:
        rr=[r for r in fr if r['model']==model and (r['case'],r['field']) in common]
        matched[model]={'records':len(rr),'mean_solution_rel':float(np.mean([r['solution_rel'] for r in rr])) if rr else None,'mean_abs_energy_error':float(np.mean([abs(r['energy_ratio']-1) for r in rr])) if rr else None}
    conv=[]
    for family,axis in [('jitter','hx'),('local','hx'),('hole_quad','hx'),('hole_raw','hx'),('cartesian','hx'),('k11_x','hx'),('k11_z','hz')]:
        for model in ('legacy','CA','adaptive'):
            for field in ('mode_21','shifted_12','localized_gaussian'):
                rr=sorted([r for r in fr if r['family']==family and r['model']==model and r['field']==field],key=lambda r:-r[axis])
                for b,c in zip(rr,rr[1:]):conv.append(dict(family=family,model=model,field=field,axis=axis,h_coarse=b[axis],h_fine=c[axis],solution_coarse=b['solution_rel'],solution_fine=c['solution_rel'],observed_solution_order=float(np.log(max(b['solution_rel'],1e-30)/max(c['solution_rel'],1e-30))/np.log(b[axis]/c[axis]))))
    if conv:csvwrite(out/'convergence.csv',conv)
    ss=[r for r in fr if r['model']==policy];complete=len(selected)==len(test) and len(ss)==3*len(test) and not fail and lock['selection_valid'];summary=dict(stage='EC01CC',study=a.study,development_cases=len(dev),heldout_cases=len(test),selected_heldout_cases=len(selected),selected_policy=policy,development_scores=ds,aggregate=agg,matched_aggregate=matched,actual_K11_replay_records=len(replay),adaptive_routes={k:sum(r['adaptive_route']==k for r in selected) for k in ('compact','full','CA_fallback')},errors=len(fail),independent_study_complete=bool(complete),selected_solves_pass=bool(complete and all(r['solve_residual_rel']<1e-7 for r in ss)),fracture_energy_certified=False,physical_validation=False,notes=['Synthetic K11-like grids; actual BASE/Z8 audited and replayed separately. Directional refinement holds other spacing fixed. Hole quadrature nearest-node positive masses with exact total area, not exact higher moments. Development selection within each study; standard decisive. No held-out tuning or universal convergence claim. Timings include diagnostic work; not end-to-end simulation speed.'])
    dump(out/'EC01CC_summary.json',summary)
    names=[r['case'] for r in selected];models=['legacy','CA','guarded_full','adaptive'];y=np.arange(len(names))
    for fn,keys,source in [('01_heldout_accuracy',['solution_rel','energy_ratio'],fr),('03_stability_cost',['spectral_gap','active_edges','construction_s'],[r for r in rows if r['split']=='heldout']),('04_boundary_quadrature',['weak_collar_rel','rhs_compatibility_rel'],fr)]:
        fig,axs=plt.subplots(1,len(keys),figsize=(6*len(keys),max(4,.48*len(names)+1)),sharey=True);axs=np.atleast_1d(axs)
        for j,model in enumerate(models):
            for ax,key in zip(axs,keys):
                v=[]
                for name in names:
                    rr=[r for r in source if r['case']==name and r['model']==model and r.get(key) is not None];v.append(np.mean([abs(r[key]-1) if key=='energy_ratio' else r[key] for r in rr]) if rr else np.nan)
                ax.barh(y+(j-1.5)*.19,v,height=.18,label=model);ax.set_xlabel('absolute energy ratio error' if key=='energy_ratio' else key)
        axs[0].set_yticks(y,names);axs[0].legend();fig.tight_layout();fig.savefig(out/'plots'/(fn+'.png'),dpi=140);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    for ax,fam in zip(axs.ravel(),['jitter','local','hole_quad','cartesian','k11_x','k11_z']):
        axis='hz' if fam=='k11_z' else 'hx'
        for model in ('legacy','CA','adaptive'):
            rr=sorted([r for r in fr if r['family']==fam and r['model']==model and r['field']=='mode_21'],key=lambda r:r[axis]);
            if rr:ax.loglog([r[axis] for r in rr],[max(r['solution_rel'],1e-16) for r in rr],'o-',label=model)
        ax.set_title(fam);ax.set_xlabel('Refined spacing (mm)');ax.set_ylabel('Relative solution error')
    if axs[0,0].lines:axs[0,0].legend()
    fig.tight_layout();fig.savefig(out/'plots/02_convergence.png',dpi=140);plt.close(fig)
    with zipfile.ZipFile(out/'EC01CC_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ('.json','.csv','.npz','.png'):z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2));return 0 if complete and summary['selected_solves_pass'] else 2
if __name__=='__main__':raise SystemExit(main())
