#!/usr/bin/env python3
"""Targeted EC02B1 repair: verify same-state KKT before committing a load step.
No change to constitutive model, metrics, physical loading, or acceptance thresholds.
"""
import argparse,csv,io,json,time,traceback,zipfile
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize
import EC02B1_coupled_fracture as B
F=B.F
CAP=B.CAP; FP=B.FP; KTOL=B.KTOL
TARGETS=[f'{mode}_H0.0625_M2_L0.05_{op}' for mode in ('ENF','MIX') for op in ('FV','CA')]
CONTROLS=['DCB_H0.0625_M2_L0.05_FV','DCB_H0.0625_M2_L0.05_CA','ENF_H0.0625_M0_L0_FV','MIX_H0.0625_M1_L1_CA','ENF_H0.0625_M2_L0.0025_CA','MIX_H0.0625_M2_L0.0025_FV']

def records(src,name):return list(csv.DictReader(src.read(name).decode().splitlines()))
def yes(x):return x=='True'
def arrays(src,name):
    with np.load(io.BytesIO(src.read(name)),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def load_metric(src,m,h,op):
    name=f'operators/H{h:g}_{op}.npz';a=arrays(src,name);e=a['edges'];w=a['weights'];n=m['n']
    if not np.array_equal(a['x'],m['xi']) or not np.array_equal(a['mass'],B.WIDTH*m['hi']):raise ValueError('Archived operator geometry mismatch')
    if e.ndim!=2 or e.shape[1]!=2 or len(e)!=len(w) or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]>=e[:,1]) or len(np.unique(e,axis=0))!=len(e) or not np.isfinite(w).all() or np.any(w<0):raise ValueError('Invalid archived weights')
    I=sp.coo_matrix((np.tile([-1.,1.],len(e)),(np.repeat(np.arange(len(e)),2),e.ravel())),shape=(len(e),n)).tocsr();L=(I.T@sp.diags(w)@I).tocsr();L.eliminate_zeros()
    eig=np.linalg.eigvalsh(L.toarray()/np.sqrt(a['mass'][:,None]*a['mass'][None,:]));interior=(a['x']>=4+.25-1e-10)&(a['x']<=12-.25+1e-10);dx=(a['x'][e[:,1]]-a['x'][e[:,0]])/.25
    first=np.zeros(n);second=np.zeros(n);np.add.at(first,e[:,0],w*dx);np.add.at(first,e[:,1],-w*dx);np.add.at(second,e[:,0],w*dx**2);np.add.at(second,e[:,1],w*dx**2);rhs=2*a['mass']/.25**2;moment=float(max(np.max(abs(first[interior])/rhs[interior]),np.max(abs(second[interior]-rhs[interior])/rhs[interior])))
    if eig[1]<=1e-10 or eig[0]<-1e-8 or (op=='CA' and moment>=B.MOMTOL):raise ValueError('Archived metric verification failed')
    if op=='FV' and np.max(abs((L-B.WIDTH*m['L']).toarray()))>1e-10:raise ValueError('FV mismatch')
    return L,dict(h_tip_mm=h,operator=op,moment_residual=moment,min_weight=float(w.min()),spectral_gap=float(eig[1]),source_sha256=B.sha(src.read(name)),metric_pass=True)

def independent(p,new):
    # Independent SLSQP in scaled incremental coordinates; Newton is used only
    # to set a characteristic scale, never as the SLSQP initial state.
    h=max(float(np.max(new-p.old)),1e-8);norm=max(float(np.max(B.scale(p)))*h,1e-30)
    def fun(v):
        f,g,_,_=p.evaluate(p.old+h*v,False);return f/norm,g*h/norm
    s=minimize(fun,np.zeros_like(new),jac=True,method='SLSQP',bounds=list(zip(np.zeros_like(new),(CAP-p.old)/h)),options={'ftol':1e-14,'maxiter':1000})
    x=np.clip(p.old+h*s.x,p.old,CAP);return x,s

def audit(m,L,case,ar,oldrows):
    out=[]
    for r in oldrows:
        if yes(r['step_pass']):continue
        j=int(r['step']);old=ar['D'][j-1] if j else np.zeros(m['n']);guess=ar['D'][j];p=B.potential(m,L,ar['normal'][j],ar['shear'][j],old,'M2',.05)
        before=B.residual(p,guess);new,res=B.update(p,guess,'M2');x,s=independent(p,new);ir=B.residual(p,x);diff=float(np.max(abs(x-new)));chg=float(np.max(abs(new-guess)));f0=p.evaluate(guess,False)[0];f1=p.evaluate(new,False)[0];f2=p.evaluate(x,False)[0]
        # Exact archived residual reproduction; small floating point variation allowed.
        match=abs(before-float(r['damage_projected_residual']))<=1e-10
        ok=bool(match and before>=KTOL and chg<FP and res<KTOL and ir<KTOL and s.success and diff<1e-8 and f1<=1e-12 and f2<=1e-12)
        out.append(dict(case=case,step=j,archived_residual=float(r['damage_projected_residual']),recomputed_residual=before,old_stop_triggered=chg<FP,required_damage_correction=chg,newton_residual=res,slsqp_residual=ir,slsqp_success=bool(s.success),slsqp_iterations=int(s.nit),optimizer_max_abs_diff=diff,archived_potential_Nmm=f0,newton_potential_Nmm=f1,slsqp_potential_Nmm=f2,audit_pass=ok))
    return out

def solve(m,L,mode,model,ell,loads):
    bc=F.fixture(m,mode);old=np.zeros(m['n']);u=None;prev_f=np.zeros(2);prev_l=np.zeros(2);work=diss=0.;rows=[];ds=[];us=[];ns=[];ss=[];t=time.perf_counter();failure=None
    for j,load in enumerate(loads):
        guess=old.copy();retries=0;first_rejected_kkt=0.
        try:
            for it in range(300):
                u,f,n,s,E,eq=F.mech(m,bc,load,guess,u);p=B.potential(m,L,n,s,old,model,ell);new,rr=B.update(p,guess,model);chg=float(np.max(abs(new-guess)))
                val,_,_,reg=p.evaluate(guess,False);kkt=B.residual(p,guess);den=1-p.c*guess[:,None];di=float(np.sum(p.area*p.y*(guess-old)[:,None]/(den*p.den0)));inc=guess-old
                good=bool(eq<1e-5 and chg<FP and kkt<KTOL and val<=1e-12 and inc.min()>=-1e-10 and di>=-1e-10 and guess.max()<=CAP+1e-12 and np.isfinite([eq,chg,kkt,val,di]).all())
                if good:D=guess.copy();break
                if chg<FP:
                    retries+=1
                    if retries==1:first_rejected_kkt=kkt
                    # Re-equilibrate at the optimized state, not the old guess.
                    guess=np.clip(new,old,CAP)
                else:guess=np.clip(.65*new+.35*guess,old,CAP)
            else:raise RuntimeError(f'No jointly admissible state after 300 iterations: step={j}, change={chg:g}, KKT={kkt:g}')
        except Exception as ex:
            failure=dict(step=j,error=repr(ex),traceback=traceback.format_exc(),accepted_prefix=len(rows));break
        diss+=di;work+=float(.5*(f+prev_f)@(load-prev_l));prev_f=f.copy();prev_l=load.copy()
        rows.append(dict(step=j,opening_mm=float(load[0]),bending_mm=float(load[1]),opening_force_N=float(f[0]),bending_force_N=float(f[1]),max_D=float(D.max()),mean_D=float(m['hi']@D/m['hi'].sum()),area_D_ge_01_mm2=float(B.WIDTH*m['hi'][D>=.1].sum()),area_D_ge_05_mm2=float(B.WIDTH*m['hi'][D>=.5].sum()),dissipation_Nmm=diss,gradient_Nmm=reg,stored_Nmm=E,work_Nmm=work,energy_error_Nmm=work-E-diss-reg,equilibrium_N=eq,damage_fixed_point=chg,damage_projected_residual=kkt,potential_change_Nmm=val,min_D_increment=float(inc.min()),max_D_increment=float(inc.max()),diss_increment_Nmm=di,iterations=it+1,extra_joint_checks=retries,first_rejected_kkt=first_rejected_kkt,step_pass=True));ds.append(D);us.append(u.copy());ns.append(n.copy());ss.append(s.copy());old=D.copy()
    nleg=(len(loads)-1)//2;workscale=max(max((abs(r['work_Nmm']) for r in rows),default=0.),1e-30);err=max((abs(r['energy_error_Nmm']) for r in rows),default=0.)/workscale
    res=dict(steps=len(rows),expected_steps=len(loads),passed_steps=len(rows),numerical_pass=bool(failure is None and len(rows)==len(loads)),max_D=max((r['max_D'] for r in rows),default=0.),max_equilibrium_N=max((r['equilibrium_N'] for r in rows),default=0.),max_damage_projected_residual=max((r['damage_projected_residual'] for r in rows),default=0.),max_damage_fixed_point=max((r['damage_fixed_point'] for r in rows),default=0.),max_energy_error_fraction=err,energy_balance_pass=bool(failure is None and err<.01),max_unloading_increment=max((r['max_D_increment'] for r in rows[nleg+1:]),default=0.),min_D_increment=min((r['min_D_increment'] for r in rows),default=0.),max_potential_increase=max((max(r['potential_change_Nmm'],0.) for r in rows),default=0.),extra_joint_checks=sum(r['extra_joint_checks'] for r in rows),corrected_acceptance_steps=sum(r['extra_joint_checks']>0 for r in rows),max_iterations=max((r['iterations'] for r in rows),default=0),runtime_s=time.perf_counter()-t)
    ar=dict(x=m['xi'],mass=B.WIDTH*m['hi'],D=np.array(ds),u=np.array(us),normal=np.array(ns),shear=np.array(ss),loads=loads[:len(rows)],forces=np.array([[r['opening_force_N'],r['bending_force_N']] for r in rows]).reshape(-1,2),mesh_x=m['x'],mesh_y=m['y'])
    return res,rows,ar,failure

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--previous',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--study',choices=['check','pilot','standard'],required=True);a=ap.parse_args();src=B.Source(a.previous);s=src.json('EC02B1_summary.json');lock=src.json('source_hashes.json');plan=src.json('experiment_plan.json');here=Path(__file__)
    if s['stage']!='EC02B1' or s['study']!='standard' or s['completed_cases']!=66 or s['passed_cases']!=62 or s['errors']!=0 or s['passed_steps']!=5326:raise ValueError('Expected the original EC02B1 standard archive (62/66)')
    for key,path in [('script',Path(B.__file__)),('energy_module',here.with_name('ec_fracture_energy.py')),('E3B_mechanical_script',Path(F.__file__))]:
        if B.sha(path.read_bytes())!=lock[key]:raise ValueError(f'Previous source hash mismatch: {key}')
    if plan['damage_cap']!=CAP or plan['kkt_projected_tolerance']!=KTOL or plan['fixed_point_tolerance']!=FP:raise ValueError('Acceptance settings mismatch')
    cases={r['case']:r for r in records(src,'case_metrics.csv')};oldsteps=records(src,'step_metrics.csv');bad={r['case'] for r in cases.values() if not yes(r['numerical_pass'])}
    if bad!=set(TARGETS):raise ValueError('Unexpected failed-case set')
    n={'check':1,'pilot':2,'standard':4}[a.study];c={'check':1,'pilot':2,'standard':6}[a.study];names=TARGETS[:n]+CONTROLS[:c];out=a.out
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    for d in ('trajectories','plots'):(out/d).mkdir(parents=True,exist_ok=True)
    B.dump(out/'experiment_plan.json',dict(cases=names,targets=TARGETS[:n],controls=CONTROLS[:c],original_steps_per_leg=40,kkt_tolerance=KTOL,fp_tolerance=FP,cap=CAP,control_max_abs_damage_tolerance=1e-7,control_force_rel_tolerance=1e-7,scope='same archived loads, metrics and constitutive model; reject failed state before history commit'))
    B.dump(out/'source_hashes.json',dict(previous_summary=B.sha(src.read('EC02B1_summary.json')),previous_case_metrics=B.sha(src.read('case_metrics.csv')),previous_step_metrics=B.sha(src.read('step_metrics.csv')),original_source_hashes=lock,script=B.sha(here.read_bytes())))
    results=[];steps=[];audits=[];comparisons=[];errors=[];metrics=[];trajectory_hashes={};ops={};mesh=F.mesh(.0625);saved={}
    for name in names:
        r=cases[name];h=float(r['h_tip_mm']);op=r['operator'];mode=r['mode'];model=r['model'];ell=float(r['ell_mm']);role='target' if name in TARGETS else 'control';print(name,flush=True)
        try:
            if h!=.0625:raise ValueError('Unexpected spacing')
            if op not in ops:L,met=load_metric(src,mesh,h,op);ops[op]=L;metrics.append(met)
            L=ops[op];file='trajectories/'+name+'.npz';ar=arrays(src,file);trajectory_hashes[name]=B.sha(src.read(file));prior=[r0 for r0 in oldsteps if r0['case']==name];loads=ar['loads']
            if len(prior)!=81 or loads.shape!=(81,2) or not np.array_equal(ar['x'],mesh['xi']) or not np.array_equal(ar['mass'],B.WIDTH*mesh['hi']) or not np.array_equal(ar['mesh_x'],mesh['x']) or not np.array_equal(ar['mesh_y'],mesh['y']):raise ValueError('Archived case grid or count mismatch')
            if not np.allclose(loads,[[float(v['opening_mm']),float(v['bending_mm'])] for v in prior],rtol=0,atol=1e-14):raise ValueError('Archived load mismatch')
            if role=='target':audits.extend(audit(mesh,L,name,ar,prior))
            res,st,new,fail=solve(mesh,L,mode,model,ell,loads);results.append(dict(case=name,role=role,mode=mode,model=model,operator=op,ell_mm=ell,h_tip_mm=h,old_passed_steps=int(r['passed_steps']),old_max_projected_residual=float(r['max_damage_projected_residual']),**res));steps.extend(dict(case=name,**v) for v in st);np.savez_compressed(out/file,**new);saved[name]=(ar,new)
            if fail:errors.append(dict(case=name,**fail))
            if res['numerical_pass']:
                dd=float(np.max(abs(new['D']-ar['D'])));ff=float(np.linalg.norm(new['forces']-ar['forces'])/max(np.linalg.norm(ar['forces']),1e-30));comparisons.append(dict(case=name,role=role,damage_max_abs=dd,force_rel_l2=ff,old_max_D=float(ar['D'].max()),new_max_D=float(new['D'].max()),control_pass=(dd<1e-7 and ff<1e-7) if role=='control' else 'not_applicable'))
            print('  ',res['numerical_pass'],res['max_damage_projected_residual'],res['extra_joint_checks'],flush=True)
        except Exception as ex:errors.append(dict(case=name,error=repr(ex),traceback=traceback.format_exc()));print('FAILED',errors[-1],flush=True)
        B.table(out/'case_metrics.csv',results);B.table(out/'step_metrics.csv',steps);B.table(out/'failed_state_audit.csv',audits);B.table(out/'trajectory_comparison.csv',comparisons);B.dump(out/'errors.json',errors)
    B.table(out/'metric_metrics.csv',metrics);B.dump(out/'source_trajectories.json',trajectory_hashes)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    if audits:
        for key,label in [('recomputed_residual','Archived guess'),('newton_residual','Optimized'),('slsqp_residual','Independent SLSQP')]:ax[0].semilogy(np.maximum([v[key] for v in audits],1e-18),'o-',label=label)
        ax[0].legend();ax[1].semilogy([v['required_damage_correction'] for v in audits],'o');ax[1].axhline(FP,ls='--')
    ax[0].axhline(KTOL,ls='--');ax[0].set_ylabel('Projected residual');ax[1].set_ylabel('Required damage correction');fig.tight_layout();fig.savefig(out/'plots/01_failed_state_audit.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for name,(old,new) in saved.items():
        if name not in TARGETS:continue
        lab=name.split('_')[0]+' '+name.split('_')[-1];ax[0,0].plot(old['D'].max(axis=1),'--',label=lab+' old');ax[0,0].plot(new['D'].max(axis=1),label=lab+' repaired');ax[0,1].plot(np.linalg.norm(new['forces'],axis=1),label=lab);rr=[v for v in steps if v['case']==name];ax[1,0].semilogy(np.maximum([v['damage_projected_residual'] for v in rr],1e-18),label=lab);ax[1,1].plot([v['extra_joint_checks'] for v in rr],label=lab)
    for z,title in zip(ax.flat,['Peak damage','Reaction norm (N)','Same-state KKT','Extra joint checks']):z.set_title(title);z.grid(alpha=.2);z.set_xlabel('Load increment');
    ax[1,0].axhline(KTOL,ls='--');
    if ax[0,0].lines:ax[0,0].legend(fontsize=7);ax[1,0].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'plots/02_coupled_recovery.png',dpi=150);plt.close(fig)
    passed=sum(r['numerical_pass'] for r in results);targetpassed=sum(r['numerical_pass'] for r in results if r['role']=='target');controls=sum(v['control_pass'] is True for v in comparisons);ok=bool(len(results)==len(names) and passed==len(names) and len(audits)==5*n and all(v['audit_pass'] for v in audits) and controls==c and not errors and all(r['energy_balance_pass'] for r in results));summary=dict(stage='EC02B1R',study=a.study,expected_cases=len(names),completed_cases=len(results),passed_cases=passed,target_cases=n,recovered_targets=targetpassed,control_cases=c,controls_passed=controls,expected_steps=81*len(names),passed_steps=len(steps),archived_failed_states=len(audits),failed_state_audits_passed=sum(v['audit_pass'] for v in audits),max_independent_optimizer_difference=max((v['optimizer_max_abs_diff'] for v in audits),default=None),max_damage_projected_residual=max((r['max_damage_projected_residual'] for r in results),default=None),max_equilibrium_N=max((r['max_equilibrium_N'] for r in results),default=None),max_energy_error_fraction=max((r['max_energy_error_fraction'] for r in results),default=None),extra_joint_checks=sum(r['extra_joint_checks'] for r in results),corrected_acceptance_steps=sum(r['corrected_acceptance_steps'] for r in results),errors=len(errors),EC02B1R_numerical_pass=ok,all_four_targets_recovered=bool(n==4 and targetpassed==4 and ok),combined_original_and_repaired_passed_cases=62+targetpassed,physical_validation=False,crack_propagation_certified=False,mixed_mode_thermodynamics_certified=False)
    B.dump(out/'EC02B1R_summary.json',summary)
    with zipfile.ZipFile(out/'EC02B1R_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if ok else 1
if __name__=='__main__':raise SystemExit(main())
