#!/usr/bin/env python3
"""EC02B3A: cap / residual stiffness / guarded beta. No calibration or propagation certification.
Uses archived axial metrics and Q4 mesh. Does not modify previous modules on disk.
"""
import argparse, json, time, traceback, zipfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve, splu, LinearOperator, onenormest
from scipy.integrate import quad
import EC02B1_coupled_fracture as B
import EC02B1R_convergence_recovery as R
import EC02B2_energy_audit as E
from ec_fracture_energy import Potential, cal, phase, phase_derivatives, K0
F=B.F
KTOL=B.KTOL; FP=B.FP
CAPS=(.999,.9999,.99999,.999999)
KAPPAS=(0.,1e-8,1e-6,1e-4)
BETA_TOL=np.sqrt(2*cal(1.)[0]/K0)*1e-6

def mx(x):return float(np.max(np.abs(x),initial=0.))
def require(v,msg):
    if not v:raise RuntimeError(msg)
@contextmanager
def cap_context(cap):
    # B.update and B.residual refer to B.CAP; restore even on failure.
    saved=B.CAP;B.CAP=cap
    try:yield
    finally:B.CAP=saved

def potential(m,L,n,s,old,model,ell,kappa,last_beta=None,guard=False):
    delta=np.stack((n,s),axis=-1).reshape(len(old),-1,2)
    p=Potential(m,L,old,delta,'M1_D' if model=='M1' else model,ell)
    a=np.maximum(delta[...,0],0.);b=delta[...,1];amp=np.hypot(a,b)
    beta=np.divide(b*b,amp*amp,out=np.zeros_like(amp),where=amp>0)
    if guard:
        if last_beta is None:last_beta=np.zeros_like(beta)
        beta=np.where(amp>BETA_TOL,beta,last_beta)
    p.y,_,p.c=cal(np.clip(beta,0,1));p.den0=1-p.c*old[:,None];p.Y*=(1-kappa)
    return p,beta

def update(p,guess,model,cap):
    with cap_context(cap):return B.update(p,guess,model)
def residual(p,D,cap):
    with cap_context(cap):return B.residual(p,D)

def local_sweep():
    rows=[];hist=[];mass=np.ones(1);L=sp.csr_matrix((1,1))
    for beta in (0.,.5,1.):
      y,G,c=cal(beta)
      for cap in CAPS:
       for kappa in KAPPAS:
        d0=np.sqrt(2*y/(K0*(1-kappa)));acap=d0/(1-c*cap);direction=np.sqrt([1-beta,beta]);old=np.zeros(1);diss=0.;err=0.;maxr=0.
        amps=np.r_[0.,np.geomspace(d0,acap,81),1.05*acap,0.]
        def exact(a):return float(np.clip((1-d0/max(a,1e-300))/c,0,cap))
        def traction(a):return K0*(1-(1-kappa)*exact(a))*a
        # Independent quadrature of analytical loading traction; unloading at fixed cap.
        end=amps[-2];loadwork=quad(traction,0,d0,epsabs=1e-12)[0]+quad(traction,d0,acap,epsabs=1e-12)[0]+quad(traction,acap,end,epsabs=1e-12)[0]
        network=loadwork-.5*K0*(1-(1-kappa)*cap)*end**2
        for j,a in enumerate(amps):
            delta=a*direction;p,_=potential(mass,L,np.array([delta[0]]),np.array([delta[1]]),old,'M0',0,kappa)
            D,r=update(p,old,'M0',cap);err=max(err,abs(D[0]-max(old[0],exact(a))));maxr=max(maxr,r)
            di=float(np.sum(p.area*p.y*(D-old)[:,None]/((1-p.c*D[:,None])*p.den0)));diss+=di;old=D
            hist.append(dict(beta=beta,cap=cap,kappa=kappa,step=j,separation_mm=float(a),D=float(D[0]),traction_MPa=float(K0*(1-(1-kappa)*D[0])*a),dissipation_N_per_mm=diss))
        target=y*cap/(1-c*cap);ok=err<1e-10 and abs(diss-target)<1e-9 and abs(network-target)<1e-9 and maxr<KTOL
        rows.append(dict(beta=beta,cap=cap,kappa=kappa,G_N_per_mm=float(G),dissipation_N_per_mm=diss,fraction=float(diss/G),onset_mm=float(d0),cap_separation_mm=float(acap),remaining_stiffness_N_per_mm3=float(K0*(1-(1-kappa)*cap)),traction_at_cap_MPa=float(traction(acap)),analytical_error=err,work_error_N_per_mm=float(abs(network-diss)),max_kkt=maxr,passed=bool(ok)))
    return rows,hist

def mode_guard_tests():
    rows=[];mass=np.ones(1);L=sp.csr_matrix((1,1));old=np.array([.9]);last=np.array([[.75]])
    for a in (0.,BETA_TOL*.01,BETA_TOL*.99,BETA_TOL*1.01,BETA_TOL*100):
      for beta in (0.,.5,1.):
        n=np.array([a*np.sqrt(1-beta)]);s=np.array([a*np.sqrt(beta)]);p,raw=potential(mass,L,n,s,old,'M0',0,0,last,False);q,guard=potential(mass,L,n,s,old,'M0',0,0,last,True);D,k=update(q,old,'M0',.999999)
        expected=.75 if a<=BETA_TOL else beta
        rawR=float((p.y*old[:,None]/p.den0)[0,0]);guardR=float((q.y*old[:,None]/q.den0)[0,0]);rows.append(dict(amplitude_mm=float(a),input_beta=beta,raw_beta=float(raw[0,0]),guarded_beta=float(guard[0,0]),raw_primitive=rawR,guarded_primitive=guardR,damage_change=float(D[0]-old[0]),passed=bool(abs(guard[0,0]-expected)<1e-12 and mx(D-old)<1e-12)))
    return rows

def high_damage_tests():
    # Manufacture a stationary state using Y=r(D)+gradient/mass, fixed beta.
    # The manufactured drive is positive and uses the actual variational Hessian.
    rows=[];m=np.array([.25,.125,.125,.25]);L=sp.diags([[-4.,-8.,-4.],[4.,12.,12.,4.],[-4.,-8.,-4.]],[-1,0,1],format='csr');beta=.5;y,G,c=cal(beta)
    for cap in CAPS:
      for model,ell in [('M1',1.),('M2',.0025),('M2',.05)]:
        target=cap-(1-cap)*np.array([2.,2.0001,2.0002,2.]);old=target-(1-cap)*.2;z=np.zeros(len(m));p,_=potential(m,L,z,z,old,model,ell,0.)
        p.y=np.full((len(m),1),y);p.c=np.full((len(m),1),c);p.den0=1-p.c*old[:,None]
        drive=p.evaluate(target)[1]/m;require(np.min(drive)>0,'Manufactured negative drive');a=np.sqrt(2*drive/K0);p,_=potential(m,L,a*np.sqrt(1-beta),a*np.sqrt(beta),old,model,ell,0.)
        f,g,H,_=p.evaluate(target);v=np.array([.5,-.5,.5,-.5]);eps=(1-cap)*1e-4;fp,gp,*_=p.evaluate(target+eps*v,False);fm,gm,*_=p.evaluate(target-eps*v,False)
        grad_err=abs((fp-fm)/(2*eps)-g@v)/max(float(np.max(drive*m)),1e-30);hess_err=mx((gp-gm)/(2*eps)-H@v)/max(mx(H@v),1e-30)
        D,r=update(p,old,model,cap);err=mx(D-target);rows.append(dict(cap=cap,model=model,ell_mm=ell,max_D=float(D.max()),target_error=err,target_kkt=residual(p,target,cap),optimizer_kkt=r,gradient_scaled_error=float(grad_err),hessian_rel_error=hess_err,minimum_hessian_eigenvalue=float(np.linalg.eigvalsh(H.toarray())[0]),passed=bool(err<1e-8 and r<KTOL and grad_err<1e-5 and hess_err<1e-4)))
    return rows

def mech(m,bc,load,D,kappa,u=None):
    # Exact same Q4 mechanical residual and contact as E3B, new g(D).
    V,fixed,free,_=bc;u=np.zeros(m['nr']) if u is None else u.copy();u[fixed]=(V@load)[fixed];kb=m['kb'];Bn=m['Bn'];Bs=m['Bs'];Bc=m['Bc'];g=1-(1-kappa)*np.repeat(D,2);sh=m['w']*K0*g
    def evaluate(v):
        n=Bn@v;s=Bs@v;c=Bc@v;nc=m['w']*K0*np.where(n>=0,g,1.);cc=m['cw']*K0*(c<0);r=kb@v+Bn.T@(nc*n)+Bs.T@(sh*s)+Bc.T@(cc*c);stored=.5*(v@(kb@v)+np.sum(nc*n*n)+np.sum(sh*s*s)+np.sum(cc*c*c));return r,n,s,nc,cc,float(stored)
    def tangent(nc,cc):return (kb+Bn.T@Bn.multiply(nc[:,None])+Bs.T@Bs.multiply(sh[:,None])+Bc.T@Bc.multiply(cc[:,None]))[free][:,free].tocsc()
    for it in range(80):
        r,n,s,nc,cc,stored=evaluate(u);eq=mx(r[free]);tol=2e-8+1e-9*mx(r)
        if eq<=tol:return u,V.T@r,n,s,stored,eq,tangent(nc,cc)
        H=tangent(nc,cc);du=spsolve(H,-r[free]);require(np.isfinite(du).all(),'Nonfinite mechanical step');slope=r[free]@du
        for j in range(30):
            trial=u.copy();trial[free]+=2.**(-j)*du;new=evaluate(trial)
            if new[-1]<=stored+1e-4*2.**(-j)*slope+1e-12 or mx(new[0][free])<=tol:u=trial;break
        else:raise RuntimeError('Mechanical line search failed')
    raise RuntimeError('Mechanical equilibrium failed')

def condition(H):
    lu=splu(H);inv=LinearOperator(H.shape,matvec=lu.solve,rmatvec=lambda x:lu.solve(x,'T'),dtype=float);return float(np.max(np.asarray(abs(H).sum(axis=0)))*onenormest(inv))

def seed_tests(meshes,study):
    rows=[]
    for h in ((.125,) if study=='check' else (.125,.0625)):
      m=meshes[h]
      for mode in (('DCB',) if study=='check' else ('DCB','ENF','MIX')):
        bc=F.fixture(m,mode);onset,*_=F.screen(m,mode);load=1.12*onset*bc[-1]
        for cap in CAPS:
          for kappa in ((0.,1e-6) if study!='standard' else KAPPAS):
            for length in ((1.,) if study!='standard' else (1.,4.)):
                D=np.where(m['xi']<4+length,cap,0.);u,f,n,s,stored,eq,H=mech(m,bc,load,D,kappa);cond=condition(H);u0,f0,*_=mech(m,bc,np.zeros(2),D,kappa,u);rows.append(dict(h_tip_mm=h,mode=mode,cap=cap,kappa=kappa,seeded_length_mm=length,condition_1norm_estimate=cond,equilibrium_N=eq,force_norm_N=float(np.linalg.norm(f)),stored_Nmm=stored,unloaded_force_N=mx(f0),unloaded_u_mm=mx(u0),passed=bool(eq<1e-5 and np.isfinite(cond) and mx(f0)<1e-6 and mx(u0)<1e-7)))
    return rows

# A load-step state is committed only after all joint acceptance checks pass.
def coupled(m,L,mode,model,ell,loads,cap,kappa,guard,split=0,maxit=300):
    bc=F.fixture(m,mode);old=np.zeros(m['n']);u=None;beta=np.zeros((m['n'],2));prev_load=np.zeros(2);prev_f=np.zeros(2);work=diss=0.;rows=[];saved=[];rejected=[];failure=None
    def attempt(load,depth):
        nonlocal old,u,beta,prev_load,prev_f,work,diss
        guess=old.copy();trial_u=u;started=time.perf_counter()
        try:
            for it in range(maxit):
                trial_u,f,n,s,stored,eq,H=mech(m,bc,load,guess,kappa,trial_u);p,bn=potential(m['hi'],L,n,s,old,model,ell,kappa,beta,guard);new,_=update(p,guess,model,cap);chg=mx(new-guess);kkt=residual(p,guess,cap);val,_,_,reg=p.evaluate(guess,False);di=float(np.sum(p.area*p.y*(guess-old)[:,None]/((1-p.c*guess[:,None])*p.den0)))
                if eq<1e-5 and chg<FP and kkt<KTOL and val<=1e-12 and di>=-1e-10 and np.min(guess-old)>=-1e-10 and np.max(guess)<=cap+1e-12:break
                guess=np.clip(new if chg<FP else .65*new+.35*guess,old,cap)
            else:raise RuntimeError(f'joint iteration limit: change={chg:g}, KKT={kkt:g}')
        except Exception as ex:
            rejected.append(dict(opening_mm=float(load[0]),bending_mm=float(load[1]),depth=depth,error=repr(ex)))
            if depth<split and mx(load-prev_load)>1e-12:
                mid=(prev_load+load)/2;attempt(mid,depth+1);attempt(load,depth+1);return
            raise
        inc=guess-old;work+=float(.5*(f+prev_f)@(load-prev_load));diss+=di;old=guess.copy();u=trial_u.copy();beta=bn.copy();prev_load=load.copy();prev_f=f.copy()
        rows.append(dict(step=len(rows),opening_mm=float(load[0]),bending_mm=float(load[1]),opening_force_N=float(f[0]),bending_force_N=float(f[1]),max_D=float(old.max()),area_D_ge_05_mm2=float(m['hi'][old>=.5].sum()),area_D_ge_099_mm2=float(m['hi'][old>=.99].sum()),cap_nodes=int(np.count_nonzero(old>=cap-1e-9)),work_Nmm=work,stored_Nmm=stored,gradient_Nmm=reg,dissipation_Nmm=diss,balance_Nmm=work-stored-reg-diss,equilibrium_N=eq,kkt=kkt,fixed_point=chg,potential_change_Nmm=val,min_increment=float(inc.min()),max_increment=float(inc.max()),iterations=it+1,depth=depth,runtime_s=time.perf_counter()-started));saved.append((load.copy(),f.copy(),old.copy(),u.copy(),n.copy(),s.copy(),beta.copy()))
    for load in loads:
        try:attempt(load,0)
        except Exception as ex:failure=repr(ex);break
    ar={k:np.array([v[i] for v in saved]) for i,k in enumerate(('loads','forces','D','u','normal','shear','beta'))};ar.update(x=m['xi'],mass=m['hi'],mesh_x=m['x'],mesh_y=m['y'])
    scale=max(max((abs(r['work_Nmm']) for r in rows),default=0),1e-30);balance=max((abs(r['balance_Nmm']) for r in rows),default=0)/scale
    res=dict(requested_states=len(loads),accepted_states=len(rows),completed=failure is None,failure=failure or '',rejected_attempts=len(rejected),max_D=float(old.max()),cap_nodes=int(np.count_nonzero(old>=cap-1e-9)),max_equilibrium_N=max((r['equilibrium_N'] for r in rows),default=0),max_kkt=max((r['kkt'] for r in rows),default=0),max_balance_fraction=balance,balance_pass=bool(failure is None and balance<.01),final_dissipation_Nmm=diss,final_reg_Nmm=rows[-1]['gradient_Nmm'] if rows else 0.,area_D_ge_05_mm2=float(m['hi'][old>=.5].sum()),area_D_ge_099_mm2=float(m['hi'][old>=.99].sum()))
    return res,rows,ar,rejected

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--previous',required=True);ap.add_argument('--b1',required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--study',choices=['check','pilot','standard'],required=True);a=ap.parse_args();src=B.Source(a.previous);orig=B.Source(a.b1);su=src.json('EC02B2_summary.json');lock=src.json('source_hashes.json');require(su['study']=='standard' and su['EC02B2_audit_pass'] and su['archive_cases']==66,'Need accepted EC02B2 standard results');require(lock['original_summary']==B.sha(orig.read('EC02B1_summary.json')),'Original summary mismatch')
    for k,p in [('script',Path(B.__file__)),('energy_module',Path(__file__).with_name('ec_fracture_energy.py')),('E3B_mechanical_script',Path(F.__file__))]:require(lock['prior_hashes'][k]==B.sha(p.read_bytes()),'Source mismatch '+k)
    require(lock['repair_hashes']['script']==B.sha(Path(R.__file__).read_bytes()) and lock['script']==B.sha(Path(E.__file__).read_bytes()),'Repair or audit script mismatch')
    out=a.out;require(not out.exists() or not any(out.iterdir()),'Protected nonempty output');(out/'plots').mkdir(parents=True,exist_ok=True);(out/'trajectories').mkdir()
    B.dump(out/'source_hashes.json',dict(previous_summary=B.sha(src.read('EC02B2_summary.json')),b1_summary=B.sha(orig.read('EC02B1_summary.json')),prior_hashes=lock,script=B.sha(Path(__file__).read_bytes())))
    trials=[('DCB',.125,'M0',0.,'FV',.999999,0.,.05)]
    if a.study!='check':trials += [('DCB',.125,'M0',0.,'FV',.999,0.,.05),('DCB',.125,'M0',0.,'FV',.999999,1e-6,.05),('DCB',.125,'M2',.0005,'CA',.999999,1e-6,.05),('ENF',.125,'M0',0.,'FV',.999999,1e-6,.009),('MIX',.125,'M0',0.,'FV',.999999,1e-6,.020)]
    if a.study=='standard':trials += [('DCB',.125,'M1',.25,'CA',.999999,1e-6,.05),('DCB',.125,'M2',.0005,'FV',.999999,1e-6,.05),('DCB',.125,'M0',0.,'FV',.99999,1e-8,.05),('DCB',.125,'M0',0.,'FV',.999999,1e-4,.05),('DCB',.0625,'M0',0.,'FV',.999999,1e-6,.05),('ENF',.0625,'M0',0.,'FV',.999999,1e-6,.009),('MIX',.0625,'M0',0.,'FV',.999999,1e-6,.020)]
    controls=[('DCB_M0_N20','DCB',.125,'M0',0.,'FV')]
    if a.study!='check':controls += [('ENF_M2_N20','ENF',.0625,'M2',.0025,'CA'),('MIX_M1_N20','MIX',.125,'M1',1.,'CA')]
    if a.study=='standard':controls += [('ENF_M2_strong_N20','ENF',.0625,'M2',.05,'CA')]
    B.dump(out/'experiment_plan.json',dict(caps=CAPS,kappas=KAPPAS,beta_threshold_mm=BETA_TOL,controls=controls,trials=trials,trial_steps_per_leg=20,trial_max_iterations=120,trial_max_bisections=2,scope='Resistance unchanged; driving energy scaled by 1-kappa; seeded damage is prescribed, not evolved; no failed state committed.'))
    local,lh=local_sweep();guard=mode_guard_tests();hd=high_damage_tests();B.table(out/'local_cap_sweep.csv',local);B.table(out/'local_histories.csv',lh);B.table(out/'mode_guard.csv',guard);B.table(out/'high_damage_tests.csv',hd);print('Local tests',sum(v['passed'] for v in local),len(local),'mode',sum(v['passed'] for v in guard),len(guard),'high',sum(v['passed'] for v in hd),len(hd),flush=True)
    meshes={h:F.mesh(h) for h in (.125,.0625)};ops={(h,op):R.load_metric(orig,m,h,op)[0] for h,m in meshes.items() for op in ('FV','CA')};seed=seed_tests(meshes,a.study);B.table(out/'seeded_conditioning.csv',seed);print('Seeded checks',sum(v['passed'] for v in seed),len(seed),flush=True)
    reg=[];trialrows=[];steps=[];rejected=[];errors=[];hashes={}
    for name,mode,h,model,ell,op in controls:
        print('Regression',name,flush=True)
        try:
            file='new_trajectories/'+name+'.npz';ar=R.arrays(src,file);hashes[name]=B.sha(src.read(file));m=meshes[h];require(np.array_equal(ar['x'],m['xi']) and np.array_equal(ar['mesh_x'],m['x']) and np.array_equal(ar['mesh_y'],m['y']),'Regression mesh mismatch');res,rr,new,rej=coupled(m,ops[h,op],mode,model,ell,ar['loads'],.999,0.,False);dd=mx(new['D']-ar['D']) if res['completed'] else None;ff=float(np.linalg.norm(new['forces']-ar['forces'])/max(np.linalg.norm(ar['forces']),1e-30)) if res['completed'] else None;reg.append(dict(case=name,**res,damage_max_abs=dd,force_rel_l2=ff,passed=bool(res['completed'] and dd<1e-7 and ff<1e-7)));np.savez_compressed(out/'trajectories'/f'regression_{name}.npz',**new);steps.extend(dict(case='regression_'+name,**r) for r in rr);rejected.extend(dict(case='regression_'+name,**r) for r in rej)
        except Exception as ex:errors.append(dict(case=name,error=repr(ex),traceback=traceback.format_exc()))
    for mode,h,model,ell,op,cap,kappa,amp in trials:
        name=f'{mode}_H{h:g}_{model}_L{ell:g}_{op}_cap{cap:.6f}_k{kappa:g}';print('Screen',name,flush=True)
        try:
            m=meshes[h];end=amp*F.fixture(m,mode)[-1];loads=np.vstack((np.linspace(np.zeros(2),end,21),np.linspace(end,np.zeros(2),21)[1:]));res,rr,ar,rej=coupled(m,ops[h,op],mode,model,ell,loads,cap,kappa,True,split=2,maxit=120);trialrows.append(dict(case=name,mode=mode,h_tip_mm=h,model=model,ell_mm=ell,operator=op,cap=cap,kappa=kappa,peak_amplitude_mm=amp,**res));np.savez_compressed(out/'trajectories'/f'{name}.npz',**ar);steps.extend(dict(case=name,**r) for r in rr);rejected.extend(dict(case=name,**r) for r in rej);print('  ',res['completed'],res['max_D'],res['max_balance_fraction'],flush=True)
        except Exception as ex:errors.append(dict(case=name,error=repr(ex),traceback=traceback.format_exc()))
        B.table(out/'screening_cases.csv',trialrows);B.table(out/'step_metrics.csv',steps);B.table(out/'rejected_attempts.csv',rejected)
    B.table(out/'regression.csv',reg);B.dump(out/'source_trajectories.json',hashes);B.dump(out/'errors.json',errors)
    plots(out,local,guard,hd,seed,trialrows,steps)
    ok=bool(all(r['passed'] for r in local+guard+hd+seed+reg) and len(reg)==len(controls) and len(trialrows)==len(trials) and not errors)
    summary=dict(stage='EC02B3A',study=a.study,local_tests=len(local),local_passes=sum(r['passed'] for r in local),mode_guard_tests=len(guard),mode_guard_passes=sum(r['passed'] for r in guard),high_damage_tests=len(hd),high_damage_passes=sum(r['passed'] for r in hd),seeded_conditioning_tests=len(seed),seeded_conditioning_passes=sum(r['passed'] for r in seed),regression_cases=len(reg),regression_passes=sum(r['passed'] for r in reg),screening_cases=len(trialrows),screening_completed=sum(r['completed'] for r in trialrows),screening_balance_passes=sum(r['balance_pass'] for r in trialrows),screening_cap_reached=sum(r['cap_nodes']>0 for r in trialrows),screening_max_D=max((r['max_D'] for r in trialrows),default=0.),errors=len(errors),EC02B3A_verification_pass=ok,all_screening_completed=bool(len(trialrows)==len(trials) and all(r['completed'] for r in trialrows)),physical_validation=False,crack_propagation_certified=False,mixed_mode_thermodynamics_certified=False)
    B.dump(out/'EC02B3A_summary.json',summary)
    with zipfile.ZipFile(out/'EC02B3A_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if ok else 1

def plots(out,local,guard,hd,seed,trialrows,steps):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for beta in (0.,.5,1.):
        q=[r for r in local if r['beta']==beta and r['kappa']==0];ax[0].semilogx([1-r['cap'] for r in q],[100*r['fraction'] for r in q],'o-',label=f'beta={beta:g}')
    for k in KAPPAS:
        q=[r for r in local if r['beta']==1 and r['kappa']==k];ax[1].loglog([1-r['cap'] for r in q],[r['remaining_stiffness_N_per_mm3'] for r in q],'o-',label=f'kappa={k:g}')
    ax[0].set_ylabel('Nominal dissipation (%)');ax[1].set_ylabel('Remaining stiffness (N/mm³)')
    for z in ax:z.set_xlabel('1 - cap');z.invert_xaxis();z.legend();z.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/01_cap_stiffness.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for mode in sorted(set(r['mode'] for r in seed)):
        for k in sorted(set(r['kappa'] for r in seed)):
            q=[r for r in seed if r['mode']==mode and r['kappa']==k and r['h_tip_mm']==.125 and r['seeded_length_mm']==1.];ax[0].loglog([1-r['cap'] for r in q],[r['condition_1norm_estimate'] for r in q],'o-',label=f'{mode} k={k:g}')
    ax[0].set_xlabel('1 - cap');ax[0].set_ylabel('Tangent condition estimate');ax[0].legend(fontsize=6)
    for model in ('M1','M2'):
        q=[r for r in hd if r['model']==model];ax[1].semilogy([max(r['hessian_rel_error'],1e-18) for r in q],'o-',label=model)
    ax[1].set_ylabel('Directional Hessian relative error');ax[1].legend();fig.tight_layout();fig.savefig(out/'plots/02_condition_derivatives.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for r in trialrows:
        q=[v for v in steps if v['case']==r['case']];ax[0].plot([v['step'] for v in q],[v['max_D'] for v in q],label=r['case']);ax[1].plot([v['step'] for v in q],[v['balance_Nmm'] for v in q],label=r['case'])
    ax[0].set_ylabel('Peak damage');ax[1].set_ylabel('Work balance residual (N mm)');ax[0].legend(fontsize=5);fig.tight_layout();fig.savefig(out/'plots/03_coupled_screen.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));q=[r for r in guard if r['input_beta']==1.];ax.plot(range(len(q)),[r['raw_beta'] for r in q],'o-',label='raw');ax.plot(range(len(q)),[r['guarded_beta'] for r in q],'o-',label='guarded');ax.set_xticks(range(len(q)),[f"{r['amplitude_mm']:.1e}" for r in q]);ax.set_xlabel('Separation (mm)');ax.set_ylabel('Mode fraction');ax.legend();fig.tight_layout();fig.savefig(out/'plots/04_mode_guard.png',dpi=150);plt.close(fig)
if __name__=='__main__':raise SystemExit(main())
