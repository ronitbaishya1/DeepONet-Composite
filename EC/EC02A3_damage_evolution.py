#!/usr/bin/env python3
"""EC02A3: prescribed separation, irreversible frozen-mode damage updates."""
import argparse,json,zipfile,time,warnings
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ec_fracture_energy import A,GR,K0,cal,phase,Potential
from EC02A1_variational_audit import Source,sha,dump,table
from EC02A2_continuum_energy import load_ops
CAP=1.-1e-8; KTOL=1e-6; ACTIVE=1e-5
OPS=('legacy','CA','guarded_full')
MODELS=[('M0',0.),('M1_D',.25),('M1_D',1.),('M2',.001),('M2',.0025),('M2',.01),('M2',.05),('M2',.25)]
PATHS={'monotonic':([0.,3.5],[.35]*2),'cycle':([0.,3.5,.5,2.6,.5,4.5],[.35]*6),'high':([0.,5.,20.,.4,15.,30.],[.35]*6),'mixed':([0.,3.5,1.5,3.5,1.,4.5],[.1,.1,.85,.85,.2,.55]),'narrow':([0.,4.,.5,3.,5.],[.35]*5)}

def kkt(g,x,lo,scale):
    r=g/scale;r=np.where(x<=lo+1e-13,np.minimum(r,0.),r);r=np.where(x>=CAP-1e-13,np.maximum(r,0.),r)
    return float(np.max(abs(np.where(lo>=CAP-1e-13,0.,r))))

def analytic(p):
    y,c,Y=p.y[:,0],p.c[:,0],p.Y[:,0];v=np.zeros_like(Y);mask=Y>y
    v[mask]=(1-np.sqrt(y[mask]/Y[mask]))/c[mask]
    return np.clip(v,p.old,CAP)

def solve(p,model,force_numerical=False):
    lo=p.old;scale=p.m*np.maximum(p.y[:,0],p.Y[:,0]);f0,g0,_,_=p.evaluate(lo,False);r0=kkt(g0,lo,lo,scale)
    if model=='M0' and not force_numerical:x=analytic(p);method='analytic';nit=0
    elif r0<=KTOL:x=lo.copy();method='already_KKT';nit=0
    else:
        x=lo.copy();method='projected_newton'
        for nit in range(1,101):
            f,g,H,_=p.evaluate(x)
            if kkt(g,x,lo,scale)<=KTOL:break
            ii=np.flatnonzero(((x>lo+1e-13)|(g<0))&((x<CAP-1e-13)|(g>0))&(lo<CAP-1e-13));d=np.zeros_like(x)
            if not len(ii):break
            HH=H[ii][:,ii].tocsc();dg=HH.diagonal()
            if model=='M1_D':
                shift=max(0.,float(np.max(np.asarray(abs(HH).sum(axis=1)).ravel()-2*dg))+1e-10*max(float(abs(dg).max()),1e-20))
                if shift:HH=HH+sparse.eye(len(ii),format='csc')*shift
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('error');d[ii]=spsolve(HH,-g[ii])
            except Exception:d[:]=0.
            accepted=False
            for direction in (d,-g/np.maximum(abs(H.diagonal()),scale*1e-3)):
                if not np.isfinite(direction).all():continue
                step=1.
                for _ in range(45):
                    trial=np.clip(x+step*direction,lo,CAP);dx=trial-x;slope=float(g@dx)
                    if slope<0 and p.evaluate(trial,False)[0]<=f+1e-4*slope+1e-15*max(1.,abs(f)):
                        x=trial;accepted=True;break
                    step*=.5
                if accepted:break
            if not accepted:break
        if kkt(p.evaluate(x,False)[1],x,lo,scale)>KTOL:
            fac=np.sqrt(p.m/np.mean(p.m));norm=float(np.mean(scale));base=x.copy()
            def obj(z):
                F,G,_,_=p.evaluate(np.clip(z/fac,lo,CAP),False);return F/norm,G/(fac*norm)
            opt=minimize(obj,x*fac,jac=True,method='L-BFGS-B',bounds=list(zip(lo*fac,np.full(len(lo),CAP)*fac)),options=dict(maxiter=1000,ftol=1e-15,gtol=1e-10,maxls=50,maxcor=12))
            trial=np.clip(opt.x/fac,lo,CAP);f,g,_,_=p.evaluate(trial,False);fb,gb,_,_=p.evaluate(base,False)
            if f<=fb+1e-13*max(1.,abs(fb)) and kkt(g,trial,lo,scale)<kkt(gb,base,lo,scale):x=trial
            method+=' + LBFGSB';nit+=int(opt.nit)
    f,g,_,energy=p.evaluate(x,False);res=kkt(g,x,lo,scale)
    return x,dict(kkt=res,old_kkt=r0,potential_change_Nmm=float(f),reg_energy_Nmm=energy,iterations=nit,method=method,solver_pass=bool(res<=KTOL and f<=1e-12*max(1.,abs(p.oldgrad)) and np.min(x-lo)>=-1e-13 and np.min(x)>=0 and np.max(x)<=CAP+1e-13))

def run_case(name,op,operator,model,ell,path,nleg,out):
    x,m,e,w,B,L=operator;X,Z=x.T;amp,beta=PATHS[path];t=np.linspace(0,len(amp)-1,(len(amp)-1)*nleg+1);load=np.interp(t,np.arange(len(amp)),amp);mix=np.interp(t,np.arange(len(beta)),beta)
    sx,sz=(.65,.35) if path=='narrow' else (1.7,1.15);spatial=.15+.85*np.exp(-.5*((X-9.3)/sx)**2-.5*((Z-5.1)/sz)**2)
    old=np.zeros(len(x));states=[old.copy()];rows=[];clock=time.perf_counter()
    for i in range(1,len(t)):
        y,_,_=cal(mix[i]);mag=load[i]*spatial*np.sqrt(2*y/K0);delta=np.zeros((len(x),1,3));delta[:,0,0]=mag*np.sqrt(1-mix[i]);delta[:,0,1]=mag*np.sqrt(mix[i])
        p=Potential(m,L,old,delta,model,ell);D,r=solve(p,model);inc=D-old
        sub=bool(path!='mixed' and load[i]<max(load[:i])-1e-12);stationary=bool(r['old_kkt']<=KTOL)
        ae='';ap=True
        if model=='M0':
            numerical,nr=solve(p,model,True);ae=float(abs(numerical-D).max());ap=bool(nr['solver_pass'] and ae<=2e-6)
        rows.append(dict(case=name,operator=op,model=model,ell_mm=ell,path=path,steps_per_leg=nleg,step=i,time=float(t[i]),load=float(load[i]),beta=float(mix[i]),damage_max=float(D.max()),damage_mean=float(m@D/m.sum()),damage_increment_max=float(inc.max()),damage_increment_mean=float(m@inc/m.sum()),active_area_fraction=float(m[inc>ACTIVE].sum()/m.sum()),min_increment=float(inc.min()),subpeak_fixed_mode=sub,old_stationary=stationary,unexpected_stationary_activation=bool(stationary and inc.max()>ACTIVE),cap_nodes=int(np.count_nonzero(D>=CAP-1e-13)),M0_numerical_error=ae,M0_crosscheck_pass=ap,**r));states.append(D.copy());old=D
    D=np.asarray(states);key=f'{name}__{op}__{model}__ell{ell:g}__{path}__n{nleg}.npz'
    np.savez_compressed(out/'trajectories'/key,coords=x,mass=m,time=t,load=load,beta=mix,D=D,phase=phase(D),spatial_load=spatial)
    sub=[r for r in rows if r['subpeak_fixed_mode']]
    return rows,dict(case=name,operator=op,model=model,ell_mm=ell,path=path,steps_per_leg=nleg,steps=len(rows),nodes=len(x),damage_max=float(D.max()),damage_final_mean=float(m@D[-1]/m.sum()),max_kkt=max(r['kkt'] for r in rows),max_potential_increase_Nmm=max(0.,max(r['potential_change_Nmm'] for r in rows)),min_increment=min(r['min_increment'] for r in rows),max_subpeak_increment=max((r['damage_increment_max'] for r in sub),default=0.),subpeak_steps=len(sub),stationary_activation_failures=sum(r['unexpected_stationary_activation'] for r in rows),cap_nodes_max=max(r['cap_nodes'] for r in rows),step_pass_count=sum(r['solver_pass'] for r in rows),passed=bool(all(r['solver_pass'] and r['M0_crosscheck_pass'] and not r['unexpected_stationary_activation'] for r in rows)),runtime_s=time.perf_counter()-clock,trajectory=key)

def plans(study):
    k=lambda z:f'heldout_k11_z_144x{z}_s0';j='heldout_jitter_24x8_s71001';l='heldout_local_48x16_s71002'
    if study=='check':names=['K11_BASE',j];models=[('M0',0.),('M1_D',1.),('M2',.0025),('M2',.05)];n=4
    elif study=='pilot':names=['K11_BASE','K11_Z8',k(16),j];models=MODELS;n=6
    else:names=['K11_BASE','K11_Z8',k(16),k(32),j,l];models=MODELS;n=8
    runs=[(name,op,model,ell,'cycle',n) for name in names for op in OPS for model,ell in models if model!='M0' or op=='legacy']
    anchor=names[-1] if study=='check' else k(16)
    for model,ell in [('M0',0.),('M1_D',1.),('M2',.0025),('M2',.05)]:
        op='legacy' if model=='M0' else 'CA'
        runs.extend((anchor,op,model,ell,path,n) for path in ('monotonic','high','mixed','narrow'))
        runs.append((anchor,op,model,ell,'cycle',2*n))
        if study=='standard':runs.append((anchor,op,model,ell,'cycle',4*n))
    return names,runs,n,anchor

def compare(rows,out,n,anchor):
    temporal=[];matched=[]
    for r in rows:
        if r['path']!='cycle':continue
        is_time=r['steps_per_leg']>n and r['case']==anchor
        if not is_time and (r['steps_per_leg']!=n or r['operator']=='legacy'):continue
        op=r['operator'] if is_time else 'legacy';nn=r['steps_per_leg']//2 if is_time else n
        b=next((b for b in rows if all(b[k]==r[k] for k in ('case','model','ell_mm','path')) and b['operator']==op and b['steps_per_leg']==nn),None)
        if b is None:continue
        with np.load(out/'trajectories'/b['trajectory']) as a,np.load(out/'trajectories'/r['trajectory']) as f:
            sl=slice(None,None,2 if is_time else 1);assert np.allclose(a['time'],f['time'][sl]);assert np.array_equal(a['coords'],f['coords']) and np.array_equal(a['mass'],f['mass']);m=a['mass'];d=f['D'][sl]-a['D'];row=dict(case=r['case'],operator=r['operator'],model=r['model'],ell_mm=r['ell_mm'],reference_steps_per_leg=nn,steps_per_leg=r['steps_per_leg'],max_abs=float(abs(d).max()),mass_rms=float(np.sqrt(np.mean(np.sum(d*d*m,axis=1)/m.sum()))),final_mass_rms=float(np.sqrt(m@(d[-1]**2)/m.sum())),both_passed=bool(b['passed'] and r['passed']))
            (temporal if is_time else matched).append(row)
    return temporal,matched

def plots(out,rows,anchor,n,temporal):
    fig,ax=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for r in rows:
        if r['case']!=anchor or r['path']!='cycle' or r['steps_per_leg']!=n or r['operator']!=('legacy' if r['model']=='M0' else 'CA'):continue
        with np.load(out/'trajectories'/r['trajectory']) as a:
            ax[0].plot(a['time'],a['D'].max(axis=1),label=f"{r['model']} {r['ell_mm']:g}");ax[1].plot(a['time'],a['D']@a['mass']/a['mass'].sum())
    ax[0].legend(ncol=3,fontsize=8);ax[0].set_ylabel('Maximum damage');ax[1].set(xlabel='Normalized path time',ylabel='Area-weighted damage');fig.tight_layout();fig.savefig(out/'plots/01_cyclic_damage.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].semilogy([max(r['max_kkt'],1e-18) for r in rows],'o',ms=3);ax[0].axhline(KTOL,ls='--');ax[0].set(xlabel='Case',ylabel='Maximum scaled KKT residual');ax[1].semilogy([max(r['max_subpeak_increment'],1e-18) for r in rows],'o',ms=3);ax[1].axhline(ACTIVE,ls='--');ax[1].set(xlabel='Case',ylabel='Maximum subpeak increment');fig.tight_layout();fig.savefig(out/'plots/02_solver_and_unloading.png',dpi=150);plt.close(fig)
    rr=[r for r in rows if r['case']==anchor and r['path']=='narrow' and r['model'] in ('M0','M2')]
    if rr:
        fig,ax=plt.subplots(1,len(rr),figsize=(4*len(rr),4),squeeze=False)
        for a,r in zip(ax.ravel(),rr):
            with np.load(out/'trajectories'/r['trajectory']) as q:
                im=a.scatter(*q['coords'].T,c=q['D'][-1],s=8,vmin=0,vmax=1,cmap='viridis');a.set_title(f"{r['model']} ell={r['ell_mm']:g}");a.set_aspect('equal');a.set(xlabel='x (mm)',ylabel='z (mm)')
        fig.colorbar(im,ax=ax.ravel().tolist(),label='Damage');fig.savefig(out/'plots/03_localized_damage.png',dpi=150,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));rr=[r for r in rows if r['case']==anchor and r['path']=='cycle' and r['model']=='M2' and r['steps_per_leg']==n]
    for op in OPS:
        q=sorted([r for r in rr if r['operator']==op],key=lambda a:a['ell_mm']);ax.semilogx([r['ell_mm'] for r in q],[r['damage_max'] for r in q],'o-',label=op)
    ax.set(xlabel='Length scale (mm)',ylabel='Peak damage');ax.legend();fig.tight_layout();fig.savefig(out/'plots/04_length_scale_damage.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(range(len(temporal)),[r['mass_rms'] for r in temporal]);ax.set_xticks(range(len(temporal)),[f"{r['model']} {r['ell_mm']:g}\n{r['reference_steps_per_leg']}->{r['steps_per_leg']}" for r in temporal],rotation=45,ha='right');ax.set_ylabel('Common-time mass RMS difference');fig.tight_layout();fig.savefig(out/'plots/05_temporal_refinement.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    for a in ('previous','ec02a1','ec01cc','ec01a','ec01ca','ec01cb','out'):p.add_argument('--'+a,type=Path,required=True)
    p.add_argument('--study',choices=('check','pilot','standard'),required=True);a=p.parse_args()
    prev=Source(a.previous,'EC02A2_summary.json');prior=Source(a.ec02a1,'EC02A1_summary.json');srcs={k:Source(getattr(a,k.lower()),k+'_summary.json') for k in ('EC01CC','EC01A','EC01CA','EC01CB')}
    if prev.summary['study']!='standard' or not prev.summary['EC02A2_pass'] or prior.summary['study']!='standard' or not prior.summary['EC02A1_pass']:raise ValueError('Require passed standard A1 and A2 archives')
    lock=json.loads(prev.read('source_hashes.json'));here=Path(__file__);hashes=dict(EC02A1=prior.hash,energy_module=sha(here.with_name('ec_fracture_energy.py').read_bytes()),audit_script=sha(here.with_name('EC02A1_variational_audit.py').read_bytes()),EC02A2_script=sha(here.with_name('EC02A2_continuum_energy.py').read_bytes()),**{k:s.hash for k,s in srcs.items()})
    for k,v in hashes.items():
        if lock[k]!=v:raise ValueError('Source hash mismatch: '+k)
    names,runs,n,anchor=plans(a.study);ops,provenance=load_ops(prior,srcs,names);out=a.out
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);(out/'trajectories').mkdir();table(out/'operator_sources.csv',provenance);dump(out/'source_hashes.json',dict(previous=prev.hash,EC02A3_script=sha(here.read_bytes()),**hashes));dump(out/'experiment_plan.json',dict(cap=CAP,kkt_tol=KTOL,active_increment_threshold=ACTIVE,paths=PATHS,runs=runs))
    steps=[];rows=[];errors=[]
    for name,op,model,ell,path,nleg in runs:
        try:
            st,r=run_case(name,op,ops[name][op],model,ell,path,nleg,out);steps.extend(st);rows.append(r);print(name,op,model,ell,path,nleg,'pass',r['passed'],'KKT',r['max_kkt'],flush=True)
        except Exception as exc:errors.append(dict(case=name,operator=op,model=model,ell_mm=ell,path=path,steps_per_leg=nleg,error=repr(exc)));print('ERROR',errors[-1],flush=True)
        if rows:table(out/'case_metrics.csv',rows)
    dump(out/'errors.json',errors)
    if not rows:raise RuntimeError('No completed cases; see errors.json')
    table(out/'step_metrics.csv',steps);temporal,matched=compare(rows,out,n,anchor)
    if temporal:table(out/'temporal_refinement.csv',temporal)
    if matched:table(out/'matched_operator_comparison.csv',matched)
    plots(out,rows,anchor,n,temporal)
    m0=[r for r in steps if r['model']=='M0'];s=dict(stage='EC02A3',study=a.study,geometries=len(names),expected_cases=len(runs),completed_cases=len(rows),passed_cases=sum(r['passed'] for r in rows),steps=len(steps),passed_steps=sum(r['solver_pass'] for r in steps),M0_crosschecks=len(m0),M0_crosschecks_passed=sum(r['M0_crosscheck_pass'] for r in m0),max_M0_crosscheck_error=max(r['M0_numerical_error'] for r in m0),max_kkt=max(r['max_kkt'] for r in rows),max_potential_increase_Nmm=max(r['max_potential_increase_Nmm'] for r in rows),min_increment=min(r['min_increment'] for r in rows),max_subpeak_increment=max(r['max_subpeak_increment'] for r in rows),stationary_activation_failures=sum(r['stationary_activation_failures'] for r in rows),cap_nodes_max=max(r['cap_nodes_max'] for r in rows),temporal_records=len(temporal),matched_operator_records=len(matched),errors=len(errors),EC02A3_numerical_pass=bool(len(rows)==len(runs) and all(r['passed'] for r in rows) and not errors),physical_validation=False,coupled_FE_solved=False,global_M1_optimality_certified=False,scope='Prescribed separation, one sample per point, frozen mode per increment. M0 analytic; M2 convex; M1_D local stationary solve. Subpeak diagnostic not universal failure. Numerical cap below D=1. No calibration or full thermodynamic energy balance.')
    dump(out/'EC02A3_summary.json',s)
    with zipfile.ZipFile(out/'EC02A3_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(s,indent=2),flush=True);return 0 if s['EC02A3_numerical_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
