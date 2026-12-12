#!/usr/bin/env python3
"""Safeguarded M0 coupled fixed-point acceleration on original B3B1 fixtures."""
import argparse,csv,io,json,time,traceback,zipfile
from pathlib import Path
import numpy as np
import EC02B3B1_propagation as P
A=P.A; B=P.B; F=P.F; R=P.R; CAP=P.CAP

def csvrows(src,name):return list(csv.DictReader(io.StringIO(src.read(name).decode('utf-8-sig'))))

def m0_update(p):
    # Algebraically identical to B.update's 55 bisections; M0 gradient has no graph term.
    lo=p.old.copy();hi=np.full_like(lo,CAP)
    for _ in range(55):
        mid=(lo+hi)/2;g=np.sum(p.area*(p.y/(1-p.c*mid[:,None])**2-p.Y),axis=1)
        lo=np.where(g<0,mid,lo);hi=np.where(g>=0,mid,hi)
    D=(lo+hi)/2;D=np.where(D-p.old<1e-14,p.old,D)
    if A.residual(p,D,CAP)>A.KTOL or p.evaluate(D,False)[0]>1e-12:raise RuntimeError('M0 subproblem failed')
    return D

def solve_step(m,L,mode,kappa,load,old,u,beta,method,maxit,trace=False):
    bc=F.fixture(m,mode);calls=accepted=rejected=0;xs=[];rs=[];history=[];start=time.perf_counter()
    def ev(x,warm):
        nonlocal calls
        calls+=1
        uu,f,n,s,stored,eq,H=A.mech(m,bc,load,x,kappa,warm)
        p,bn=A.potential(m['hi'],L,n,s,old,'M0',0.,kappa,beta,True)
        new=m0_update(p);r=new-x;val,_,_,reg=p.evaluate(x,False)
        di=float(np.sum(p.area*p.y*(x-old)[:,None]/((1-p.c*x[:,None])*p.den0)))
        return dict(x=x,u=uu,f=f,n=n,s=s,stored=stored,eq=eq,beta=bn,r=r,chg=A.mx(r),kkt=A.residual(p,x,CAP),val=float(val),reg=float(reg),di=di)
    def valid(q):
        return (q['eq']<1e-5 and q['chg']<A.FP and q['kkt']<A.KTOL and q['val']<=1e-12 and q['di']>=-1e-10 and np.min(q['x']-old)>=-1e-10 and np.max(q['x'])<=CAP+1e-12)
    q=ev(old.copy(),u)
    for it in range(maxit):
        x=q['x'];r=q['r'];norm=q['chg'];xs.append(x.copy());rs.append(r.copy())
        if trace:history.append(dict(iteration=it+1,map_evaluations=calls,change=norm,kkt=q['kkt'],equilibrium=q['eq']))
        if valid(q) or it+1==maxit:break
        cand=None
        if method!='ordinary' and len(xs)>=6 and A.FP<norm<1e-5 and all(A.mx(rs[i])<A.mx(rs[i-1]) for i in range(len(rs)-4,len(rs))):
            dx=xs[-1]-xs[-2];dr=rs[-1]-rs[-2];den=float(dr@dr)
            if method=='aitken' and den>1e-30:
                alpha=float(np.clip(-(dx@dr)/den,.65,50.));cand=x+alpha*r
            elif method=='anderson':
                k=min(5,len(xs)-1);X=np.diff(np.array(xs[-k-1:]),axis=0).T;Y=np.diff(np.array(rs[-k-1:]),axis=0).T
                try:cand=x+.65*r-(X+.65*Y)@np.linalg.lstsq(Y,r,rcond=1e-8)[0]
                except np.linalg.LinAlgError:pass
        if cand is not None and np.isfinite(cand).all():
            d=cand-x;d*=min(1.,50.*norm/max(A.mx(d),1e-30),.1/max(A.mx(d),1e-30));cand=np.clip(x+d,old,CAP)
            try:
                trial=ev(cand,q['u'])
                if trial['chg']<.8*norm and trial['eq']<1e-5 and trial['kkt']<=max(q['kkt'],A.KTOL) and trial['val']<=1e-12:
                    accepted+=1;q=trial;continue
            except (RuntimeError,ValueError,FloatingPointError):pass
            rejected+=1;xs.clear();rs.clear()
        q=ev(np.clip(x+(1. if norm<A.FP else .65)*r,old,CAP),q['u'])
    ok=valid(q)
    return q,dict(converged=bool(ok),iterations=it+1,map_evaluations=calls,acceleration_accepted=accepted,acceleration_rejected=rejected,change=q['chg'],kkt=q['kkt'],equilibrium_N=q['eq'],runtime_s=time.perf_counter()-start,error='' if ok else 'joint iteration limit'),history

def local_spectrum(m,L,mode,kappa,load,old,beta,q):
    x=q['x'];free=np.flatnonzero((x>old+1e-7)&(x<CAP-1e-7));bc=F.fixture(m,mode)
    if not len(free):return dict(free_variables=0,restricted_spectral_radius=None,relaxed_spectral_radius=None)
    def T(z):
        uu,f,n,s,*_=A.mech(m,bc,load,z,kappa,q['u']);p,_=A.potential(m['hi'],L,n,s,old,'M0',0.,kappa,beta,True);return m0_update(p)
    J=np.empty((len(free),len(free)))
    for j,i in enumerate(free):
        eps=min(1e-7,.2*(x[i]-old[i]),.2*(CAP-x[i]));z=x.copy();z[i]+=eps;w=x.copy();w[i]-=eps;J[:,j]=(T(z)[free]-T(w)[free])/(2*eps)
    eig=np.linalg.eigvals(J);return dict(free_variables=len(free),restricted_spectral_radius=float(np.max(abs(eig))),relaxed_spectral_radius=float(np.max(abs(.35+.65*eig))))

def coupled(m,L,mode,kappa,loads,method,maxit,split):
    old=np.zeros(m['n']);u=None;beta=np.zeros((m['n'],2));prev_load=np.zeros(2);prev_f=np.zeros(2);work=diss=0.;rows=[];saved=[];rejected=[];failure=None
    def attempt(load,depth):
        nonlocal old,u,beta,prev_load,prev_f,work,diss
        stats={}
        try:
            q,stats,_=solve_step(m,L,mode,kappa,load,old,u,beta,method,min(maxit,240) if method!='ordinary' else maxit)
            stats['ordinary_fallback']=False
            if not stats['converged'] and method!='ordinary':
                first=stats; q,stats,_=solve_step(m,L,mode,kappa,load,old,u,beta,'ordinary',maxit)
                for key in ('iterations','map_evaluations','acceleration_accepted','acceleration_rejected','runtime_s'):stats[key]+=first[key]
                stats['ordinary_fallback']=True
            if not stats['converged']:raise RuntimeError(f"joint iteration limit: change={stats['change']:g}, KKT={stats['kkt']:g}")
        except Exception as ex:
            rejected.append(dict(opening_mm=float(load[0]),bending_mm=float(load[1]),depth=depth,exception=repr(ex),**stats))
            if depth<split and A.mx(load-prev_load)>1e-12:
                mid=(prev_load+load)/2;attempt(mid,depth+1);attempt(load,depth+1);return
            raise
        D=q['x'];f=q['f'];inc=D-old;work+=float(.5*(f+prev_f)@(load-prev_load));diss+=q['di'];old=D.copy();u=q['u'].copy();beta=q['beta'].copy();prev_load=load.copy();prev_f=f.copy()
        rows.append(dict(step=len(rows),opening_mm=float(load[0]),bending_mm=float(load[1]),opening_force_N=float(f[0]),bending_force_N=float(f[1]),max_D=float(old.max()),area_D_ge_05_mm2=float(m['hi'][old>=.5].sum()),area_D_ge_099_mm2=float(m['hi'][old>=.99].sum()),cap_nodes=int(np.count_nonzero(old>=CAP-1e-9)),work_Nmm=work,stored_Nmm=q['stored'],gradient_Nmm=q['reg'],dissipation_Nmm=diss,balance_Nmm=work-q['stored']-q['reg']-diss,equilibrium_N=q['eq'],kkt=q['kkt'],fixed_point=q['chg'],potential_change_Nmm=q['val'],min_increment=float(inc.min()),max_increment=float(inc.max()),depth=depth,**{k:v for k,v in stats.items() if k not in ('converged','change','kkt','equilibrium_N','error')}));saved.append((load.copy(),f.copy(),old.copy(),u.copy(),q['n'].copy(),q['s'].copy(),beta.copy()))
    for load in loads:
        try:attempt(load,0)
        except Exception as ex:failure=repr(ex);break
    ar={k:np.array([v[i] for v in saved]) for i,k in enumerate(('loads','forces','D','u','normal','shear','beta'))};ar.update(x=m['xi'],mass=m['hi'],mesh_x=m['x'],mesh_y=m['y'])
    scale=max(max((abs(r['work_Nmm']) for r in rows),default=0),1e-30);balance=max((abs(r['balance_Nmm']) for r in rows),default=0)/scale
    res=dict(requested_states=len(loads),accepted_states=len(rows),completed=failure is None,failure=failure or '',rejected_attempts=len(rejected),max_D=float(old.max()),cap_nodes=int(np.count_nonzero(old>=CAP-1e-9)),max_equilibrium_N=max((r['equilibrium_N'] for r in rows),default=0),max_kkt=max((r['kkt'] for r in rows),default=0),max_balance_fraction=balance,balance_pass=bool(failure is None and balance<.01),final_dissipation_Nmm=diss,final_reg_Nmm=rows[-1]['gradient_Nmm'] if rows else 0.,area_D_ge_05_mm2=float(m['hi'][old>=.5].sum()),area_D_ge_099_mm2=float(m['hi'][old>=.99].sum()))
    return res,rows,ar,rejected

def plot(out,bench,trace,cases,curves):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for r in bench:
        q=[v for v in trace if v['case']==r['case'] and v['method']==r['method']];ax[0].semilogy([v['map_evaluations'] for v in q],[max(v['change'],1e-17) for v in q],label=r['case']+' '+r['method'])
    ax[0].axhline(A.FP,ls='--');ax[0].set_xlabel('Map evaluations');ax[0].set_ylabel('Fixed-point change');ax[0].legend(fontsize=5)
    for i,r in enumerate(bench):ax[1].bar(i,r['map_evaluations'])
    ax[1].set_xticks(range(len(bench)),[r['method']+'\n'+r['case'].split('_')[0] for r in bench],rotation=90,fontsize=6);ax[1].set_ylabel('Map evaluations');fig.tight_layout();fig.savefig(out/'plots/01_restart_convergence.png',dpi=140);plt.close(fig)
    for mode in sorted({r['mode'] for r in cases}):
        fig,ax=plt.subplots(2,2,figsize=(11,7))
        for r in cases:
            if r['mode']!=mode:continue
            q,ar=curves[r['case']];a=[v['amplitude_mm'] for v in q];label=r['case'];ax[0,0].plot(a,[v['force_along_ray_N'] for v in q],label=label);ax[0,1].plot(a,[v['max_D'] for v in q],label=label);ax[1,0].plot(a,[v['front_D0p99_mm'] for v in q],label=label);ax[1,1].plot(ar['x'],ar['D'][-1],label=label)
        for z,t in zip(ax.flat,('Reaction (N)','Peak damage','Connected D ≥ .99 front (mm)','Final damage field')):z.set_title(t);z.grid(alpha=.2);z.legend(fontsize=6)
        fig.tight_layout();fig.savefig(out/'plots'/f'02_{mode}_recovery.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--b1',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--max-iterations',type=int,default=1200);p.add_argument('--ordinary-budget',type=int,default=1200);p.add_argument('--max-bisections',type=int,default=3);p.add_argument('--method',choices=['ordinary','aitken','anderson'],default='anderson');a=p.parse_args()
    A.require(a.max_iterations>0 and a.ordinary_budget>0 and 0<=a.max_bisections<=8,'Invalid solver limits')
    src=B.Source(a.previous);orig=B.Source(a.b1);su=src.json('EC02B3B1_summary.json');lock=src.json('source_hashes.json');A.require(su['study']=='standard' and su['EC02B3B1_screen_recorded'],'Need recorded B3B1 standard');A.require(lock['script']==B.sha(Path(P.__file__).read_bytes()) and lock['b3a_script']==B.sha(Path(A.__file__).read_bytes()) and lock['b1_summary']==B.sha(orig.read('EC02B1_summary.json')),'Inherited source mismatch')
    source_lock=orig.json('source_hashes.json')
    for k,path in [('script',Path(B.__file__)),('energy_module',Path(A.__file__).with_name('ec_fracture_energy.py')),('E3B_mechanical_script',Path(F.__file__))]:A.require(source_lock[k]==B.sha(path.read_bytes()),'Source mismatch '+k)
    out=a.out;A.require(not out.exists() or not any(out.iterdir()),'Protected nonempty output');(out/'plots').mkdir(parents=True);(out/'trajectories').mkdir()
    raw=csvrows(src,'case_metrics.csv');lookup={r['case']:r for r in raw};fail=[r['case'] for r in raw if r['completed']=='False'];A.require(len(fail)==8,'Expected eight incomplete cases')
    check=['DCB_H0.0625_k0_N60','ENF_H0.0625_k0_N60'];pilot=check+['MIX_H0.0625_k0_N60'];names=check if a.study=='check' else pilot if a.study=='pilot' else fail+['MIX_H0.0625_k0_N60','MIX_H0.0625_k0_N120']
    B.dump(out/'experiment_plan.json',dict(cases=names,method=a.method,cap=CAP,model='M0',operator='FV',max_iterations=a.max_iterations,ordinary_restart_budget=a.ordinary_budget,max_bisections=a.max_bisections,FP=A.FP,KTOL=A.KTOL,scope='Check is restart-only; pilot and standard replay accepted archived knots from zero, then remaining original loading and unloading knots; retain branch discrepancies. Restart benchmark is isolated from full rerun. Acceleration is residual safeguarded, not a global energy or stability certificate.'))
    B.dump(out/'source_hashes.json',dict(previous_summary=B.sha(src.read('EC02B3B1_summary.json')),previous_source_hashes=B.sha(src.read('source_hashes.json')),b1_summary=lock['b1_summary'],b3b1_script=lock['script'],b3a_script=lock['b3a_script'],script=B.sha(Path(__file__).read_bytes())))
    oldsteps=csvrows(src,'step_metrics.csv');rejs=csvrows(src,'rejected_attempts.csv');vrows=csvrows(src,'virtual_release.csv');bench=[];traces=[];spectra=[];comparisons=[];cases=[];steps=[];rejected=[];errors=[];curves={};hashes={};metrics=[]
    for name in names:
        print('Starting',name,flush=True);t=time.perf_counter();r=lookup[name];mode=r['mode'];h=float(r['h_tip_mm']);k=float(r['kappa']);N=int(r['steps_per_leg']);peak=float(r['peak_requested_mm']);m=F.mesh(h);L,metric=R.load_metric(orig,m,h,'FV');metrics.append(metric);file='trajectories/'+name+'.npz';ar=R.arrays(src,file);hashes[name]=B.sha(src.read(file));A.require(np.array_equal(ar['x'],m['xi']) and np.array_equal(ar['mesh_x'],m['x']) and np.array_equal(ar['mesh_y'],m['y']) and np.array_equal(ar['mass'],m['hi']),'Archived mesh mismatch')
        oldq=[{z:float(v[z]) for z in ('amplitude_mm','front_D0p99_mm')} for v in oldsteps if v['case']==name];A.require(len(oldq)==len(ar['loads']),'Archive step count mismatch')
        end=peak*F.fixture(m,mode)[-1];requested=np.vstack((np.linspace(np.zeros(2),end,N+1),np.linspace(end,np.zeros(2),N+1)[1:]));loads=ar['loads'].copy()
        try:
            if name in fail:
                last=[v for v in rejs if v['case']==name][-1];target=np.array([float(last['opening_mm']),float(last['bending_mm'])]);old=ar['D'][-1];u=ar['u'][-1];beta=ar['beta'][-1];solutions={}
                pp,_=A.potential(m['hi'],L,ar['normal'][-1],ar['shear'][-1],old,'M0',0.,k,beta,True);A.require(np.array_equal(m0_update(pp),A.update(pp,old,'M0',CAP)[0]),'Fast local map mismatch')
                for method in ('ordinary','aitken','anderson'):
                    q,st,hh=solve_step(m,L,mode,k,target,old,u,beta,method,a.ordinary_budget if method=='ordinary' else min(240,a.max_iterations),True);solutions[method]=q['x'];np.savez_compressed(out/'trajectories'/f'restart_{name}_{method}.npz',D=q['x'],u=q['u'],forces=q['f'],normal=q['n'],shear=q['s'],beta=q['beta'],old_D=old,load=target,x=m['xi'],mass=m['hi']);bench.append(dict(case=name,method=method,opening_mm=float(target[0]),bending_mm=float(target[1]),**st));traces.extend(dict(case=name,method=method,**v) for v in hh);print(' restart',method,st['converged'],st['map_evaluations'],flush=True)
                    if method=='ordinary' and st['converged']:spectra.append(dict(case=name,**local_spectrum(m,L,mode,k,target,old,beta,q)))
                for rec in bench[-3:]:rec['damage_diff_from_ordinary']=A.mx(solutions[rec['method']]-solutions['ordinary']) if bench[-3]['converged'] and rec['converged'] else None
                lastamp=oldq[-1]['amplitude_mm'];ray=F.fixture(m,mode)[-1];amps=requested[:N+1]@ray/(ray@ray);loads=np.vstack((loads,requested[:N+1][amps>lastamp+1e-12],requested[N+1:]))
            for fname,data in [('restart_benchmark',bench),('restart_iterations',traces),('local_spectrum',spectra)]:B.table(out/(fname+'.csv'),data)
            if a.study=='check':
                B.dump(out/'source_trajectories.json',hashes);B.table(out/'operator_sources.csv',metrics);continue
            res,rr,new,rej=coupled(m,L,mode,k,loads,a.method,a.max_iterations,a.max_bisections);A.require(len(rr)>0,'No accepted states');vg=next(float(v['G_over_amplitude_squared']) for v in vrows if v['mode']==mode and float(v['h_tip_mm'])==h and float(v['kappa'])==k and float(v['seeded_advance_mm'])==0.);q=P.enrich(m,mode,k,rr,new,vg)
            cmp=P.compare(oldq,q,ar,new,'archive_replay');A.require(cmp is not None,'No common archive knots');coverage=cmp['common_accepted_knots']==len(oldq);regression=bool(coverage and cmp['max_damage_difference']<1e-6 and (cmp['force_relative_L2'] or 0)<1e-6);comparisons.append(dict(case=name,archive_states=len(oldq),all_archive_knots_reproduced=coverage,regression_pass=regression,**cmp))
            f99=max(v['front_D0p99_mm'] for v in q);fres=max(v['front_high_resistance_mm'] for v in q);last=q[-1];row=dict(case=name,role='target' if name in fail else 'control',mode=mode,h_tip_mm=h,kappa=k,steps_per_leg=N,peak_requested_mm=peak,peak_accepted_mm=max(v['amplitude_mm'] for v in q),**res,regression_pass=regression,front_D099_mm=f99,front_high_resistance_mm=fres,propagation_milestone=bool(f99>=.5-1e-10),high_resistance_milestone=bool(fres>=.5-1e-10),small_strain_warning=bool(any(v['gradient_warning'] or v['strain_warning'] for v in q)),max_bulk_gradient=max(v['max_bulk_gradient_fro'] for v in q),max_bulk_strain=max(v['max_bulk_strain_fro'] for v in q),max_iterations_used=max(v['iterations'] for v in q),total_accepted_map_evaluations=sum(v['map_evaluations'] for v in q),acceleration_accepted=sum(v['acceleration_accepted'] for v in q),acceleration_rejected=sum(v['acceleration_rejected'] for v in q),final_fracture_balance_fraction=abs(last['balance_Nmm'])/last['dissipation_Nmm'] if res['completed'] and last['dissipation_Nmm']>1e-15 else None,runtime_s=time.perf_counter()-t);cases.append(row);steps.extend(dict(case=name,**v) for v in q);rejected.extend(dict(case=name,**v) for v in rej);curves[name]=(q,new);np.savez_compressed(out/'trajectories'/f'{name}.npz',**new);print(' replay',res['completed'],'regression',regression,'D',res['max_D'],'peak',row['peak_accepted_mm'],flush=True)
        except Exception as ex:errors.append(dict(case=name,error=repr(ex),traceback=traceback.format_exc()));print('ERROR',repr(ex),flush=True)
        for fname,data in [('case_metrics',cases),('step_metrics',steps),('rejected_attempts',rejected),('archive_comparison',comparisons),('restart_benchmark',bench),('restart_iterations',traces),('local_spectrum',spectra),('operator_sources',metrics)]:B.table(out/(fname+'.csv'),data)
        B.dump(out/'source_trajectories.json',hashes);B.dump(out/'errors.json',errors)
    try:plot(out,bench,traces,cases,curves)
    except Exception as ex:errors.append(dict(case='plots',error=repr(ex),traceback=traceback.format_exc()));B.dump(out/'errors.json',errors)
    summary=dict(stage='EC02B3B1R',study=a.study,expected_cases=len(names),recorded_cases=len(cases),completed_cases=sum(r['completed'] for r in cases),target_cases=sum(n in fail for n in names),recovered_targets=sum(r['completed'] and r['regression_pass'] and r['balance_pass'] for r in cases if r['role']=='target'),regression_passes=sum(r['regression_pass'] for r in cases),balance_passes=sum(r['balance_pass'] for r in cases),accepted_states=sum(r['accepted_states'] for r in cases),restart_tests=len(bench),restart_converged=sum(r['converged'] for r in bench),rejected_attempts=len(rejected),milestone_cases=sum(r['propagation_milestone'] for r in cases),high_resistance_milestone_cases=sum(r['high_resistance_milestone'] for r in cases),small_strain_warning_cases=sum(r['small_strain_warning'] for r in cases),errors=len(errors),EC02B3B1R_recorded=bool(len(cases)==len(names) and not errors),EC02B3B1R_numerical_pass=bool(len(cases)==len(names) and not errors and all(r['completed'] and r['regression_pass'] and r['balance_pass'] for r in cases)),physical_validation=False,crack_propagation_certified=False,mixed_mode_thermodynamics_certified=False)
    if a.study=='check':
        ok=bool(len(bench)==3*len(names) and not errors and all(r['converged'] for r in bench if r['method']=='ordinary') and all(any(v['case']==n and v['converged'] and v['method']!='ordinary' and v['damage_diff_from_ordinary'] is not None and v['damage_diff_from_ordinary']<1e-6 for v in bench) for n in names))
        summary.update(expected_cases=0,expected_restart_cases=len(names),target_cases=0,restart_only=True,EC02B3B1R_recorded=bool(len(bench)==3*len(names) and not errors),EC02B3B1R_numerical_pass=False,EC02B3B1R_restart_check_pass=ok)
    B.dump(out/'errors.json',errors)
    B.dump(out/'EC02B3B1R_summary.json',summary)
    with zipfile.ZipFile(out/'EC02B3B1R_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if summary['EC02B3B1R_recorded'] else 1
if __name__=='__main__':raise SystemExit(main())
