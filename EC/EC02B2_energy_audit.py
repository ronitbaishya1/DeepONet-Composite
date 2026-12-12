#!/usr/bin/env python3
"""Independent reconstruction and energy-path diagnostics for EC02B1/B1R."""
import argparse,json,traceback,zipfile
from pathlib import Path
import numpy as np
from scipy import sparse as sp
import EC02B1_coupled_fracture as B
import EC02B1R_convergence_recovery as R
from ec_fracture_energy import cal,phase,GR,K0
F=B.F

def mx(a):return float(np.max(np.abs(a),initial=0.))
def need(ok,msg):
    if not ok:raise ValueError(msg)
def inc(v):return np.diff(v,prepend=0.)
def cum(v):return np.cumsum(v)

def normal_integrals(a,b,ga,gb):
    # Exact Gauss integration on each side of a possible contact crossing.
    cut=np.where(a*b<0,np.divide(-a,b-a,out=np.zeros_like(a),where=b!=a),1.)
    tr=np.zeros_like(a);sq=np.zeros_like(a)
    for lo,hi in [(np.zeros_like(cut),cut),(cut,np.ones_like(cut))]:
        for t0 in (-1/np.sqrt(3),1/np.sqrt(3)):
            t=(lo+hi)/2+(hi-lo)*t0/2;v=a+(b-a)*t;g=ga+(gb-ga)*t
            tr+=(hi-lo)/2*(g*np.maximum(v,0)+np.minimum(v,0));sq+=(hi-lo)/2*np.maximum(v,0)**2
    return K0*tr,sq

def audit(m,L,mode,model,ell,ar,rows,case,source):
    u=ar['u'];D=ar['D'];loads=ar['loads'];nt=len(D);V,fixed,free,_=F.fixture(m,mode)
    need(nt==len(rows) and nt>1 and all(str(v['step_pass'])=='True' for v in rows),'Unaccepted history')
    for key,value in [('x',m['xi']),('mass',m['hi']),('mesh_x',m['x']),('mesh_y',m['y'])]:need(np.array_equal(ar[key],value),'Grid mismatch '+key)
    need(all(np.isfinite(v).all() for v in ar.values()),'Nonfinite trajectory');need(mx(u[0])+mx(D[0])+mx(loads[0])<1e-10,'Expected virgin initial state')
    n=(m['Bn']@u.T).T;s=(m['Bs']@u.T).T;c=(m['Bc']@u.T).T;g=1-np.repeat(D,2,axis=1);w=m['w'];cw=m['cw']
    tn=K0*(g*np.maximum(n,0)+np.minimum(n,0));ts=K0*g*s;tc=K0*np.minimum(c,0)
    internal=(m['kb']@u.T+m['Bn'].T@(w*tn).T+m['Bs'].T@(w*ts).T+m['Bc'].T@(cw*tc).T).T
    force=internal@V;eq=np.max(abs(internal[:,free]),axis=1);bcerr=mx(u[:,fixed]-(loads@V.T)[:,fixed]);ferr=mx(force-ar['forces']);sep=max(mx(n-ar['normal']),mx(s-ar['shear']))
    bulk=.5*np.sum(u*(m['kb']@u.T).T,axis=1);normal=.5*K0*np.sum(w*g*np.maximum(n,0)**2,axis=1);shear=.5*K0*np.sum(w*g*s*s,axis=1);bonded=.5*K0*np.sum(w*np.minimum(n,0)**2,axis=1);starter=.5*K0*np.sum(cw*np.minimum(c,0)**2,axis=1);stored=bulk+normal+shear+bonded+starter
    field=phase(D) if model=='M1' else D;coef=0. if model=='M0' else GR*ell**2;reg=coef*np.sum(field*(L@field.T).T,axis=1)
    old=np.vstack((D[0],D[:-1]));dd=D-old;ddq=np.repeat(dd,2,axis=1);Y=.5*K0*(np.maximum(n,0)**2+s*s);beta=np.divide(.5*K0*s*s,Y,out=np.zeros_like(Y),where=Y>0);y,G,cc=cal(beta);den=1-cc*np.repeat(D,2,axis=1);den0=1-cc*np.repeat(old,2,axis=1)
    di=np.sum(w*y*ddq/(den*den0),axis=1);diss=cum(di);release=np.sum(w*Y*ddq,axis=1);pot=di-release+inc(reg)
    primitive=np.sum(w*y*np.repeat(D,2,axis=1)/den,axis=1);reval=np.sum(w*y*np.repeat(old,2,axis=1)/den0,axis=1)-np.r_[0.,primitive[:-1]]
    dl=np.diff(loads,axis=0);work=cum(np.r_[0.,np.sum(.5*(force[1:]+force[:-1])*dl,axis=1)]);saved_work=cum(np.r_[0.,np.sum(.5*(ar['forces'][1:]+ar['forces'][:-1])*dl,axis=1)])
    # Exact integrals along linear interpolation of saved (u,D), not an equilibrium path.
    ni,nsq=normal_integrals(n[:-1],n[1:],g[:-1],g[1:]);ci,_=normal_integrals(c[:-1],c[1:],np.zeros_like(c[:-1]),np.zeros_like(c[1:]));ds=np.diff(s,axis=0);dg=np.diff(g,axis=0);si=K0*(g[:-1]*s[:-1]+.5*(g[:-1]*ds+dg*s[:-1])+dg*ds/3)
    yn=.5*K0*(nsq+(s[:-1]**2+s[:-1]*s[1:]+s[1:]**2)/3);pathrel=np.r_[0.,np.sum(w*yn*ddq[1:],axis=1)];pathwork=np.r_[0.,np.diff(bulk)+np.sum(w*ni*np.diff(n,axis=0)+w*si*ds,axis=1)+np.sum(cw*ci*np.diff(c,axis=0),axis=1)]
    identity=pathwork-pathrel-inc(stored);balance=work-stored-diss-reg;workdef=inc(work)-pathwork;damagegap=pathrel-di-inc(reg);decomp=balance-cum(workdef+damagegap)
    differences={k:mx(v-np.array([float(r[k]) for r in rows])) for k,v in [('stored_Nmm',stored),('gradient_Nmm',reg),('dissipation_Nmm',diss),('work_Nmm',saved_work),('energy_error_Nmm',saved_work-stored-diss-reg),('potential_change_Nmm',pot)]}
    scale=max(mx(work),1e-12);ok=bool(max(differences.values())<1e-9 and sep<1e-11 and ferr<1e-6 and bcerr<1e-11 and mx(eq)<1e-5 and dd.min()>=-1e-10 and D.max()<=B.CAP+1e-12 and di.min()>=-1e-10 and mx(identity)<1e-9 and mx(decomp)<1e-9 and mx(primitive-diss-cum(reval))<1e-9)
    v=dict(case=case,source=source,mode=mode,model=model,ell_mm=ell,steps=nt,audit_pass=ok,balance_pass=mx(balance)/scale<.01,max_balance_fraction=mx(balance)/scale,max_balance_Nmm=mx(balance),max_bulk_Nmm=mx(bulk),max_cohesive_Nmm=mx(normal+shear),max_bonded_contact_Nmm=mx(bonded),max_starter_contact_Nmm=mx(starter),final_dissipation_Nmm=float(diss[-1]),max_gradient_Nmm=mx(reg),max_path_work_defect_Nmm=mx(cum(workdef)),max_path_damage_gap_Nmm=mx(cum(damagegap)),max_path_identity_Nmm=mx(identity),max_balance_decomposition_Nmm=mx(decomp),mode_revaluation_signed_Nmm=float(reval.sum()),mode_revaluation_abs_sum_Nmm=float(abs(reval).sum()),max_primitive_identity_Nmm=mx(primitive-diss-cum(reval)),max_force_reconstruction_N=ferr,max_equilibrium_N=mx(eq),max_separation_error_mm=sep,max_boundary_error_mm=bcerr,max_D=float(D.max()),**{'archive_error_'+k:v for k,v in differences.items()})
    fields=dict(bulk_Nmm=bulk,cohesive_normal_Nmm=normal,cohesive_shear_Nmm=shear,bonded_contact_Nmm=bonded,starter_contact_Nmm=starter,gradient_Nmm=reg,dissipation_Nmm=diss,work_Nmm=work,balance_Nmm=balance,mode_revaluation_Nmm=reval,resistance_primitive_Nmm=primitive,path_release_increment_Nmm=pathrel,endpoint_release_increment_Nmm=release,path_work_increment_Nmm=pathwork,work_defect_increment_Nmm=workdef,damage_gap_increment_Nmm=damagegap,path_identity_Nmm=identity,max_D=D.max(axis=1))
    detail=[dict(case=case,source=source,step=j,opening_mm=float(loads[j,0]),bending_mm=float(loads[j,1]),**{k:float(x[j]) for k,x in fields.items()}) for j in range(nt)]
    return v,detail

def local_tests():
    rows=[];hist=[]
    for beta in (0.,.5,1.):
        y,G,c=cal(beta);d0=np.sqrt(2*y/K0);df=d0/(1-c);old=0.;diss=work=err=0.;last=np.zeros(2);lastt=np.zeros(2);tag=f'proportional_beta_{beta:g}'
        # Fine sampling around onset plus post-cap unloading; retain cap exactly.
        acap=d0/(1-c*B.CAP);amps=np.r_[np.linspace(0,d0,21),np.geomspace(d0,acap,101)[1:],np.linspace(acap,0,41)[1:]]
        for j,a in enumerate(amps):
            delta=a*np.sqrt([1-beta,beta]);p=B.potential(dict(hi=np.ones(1)),sp.csr_matrix((1,1)),np.full(2,delta[0]),np.full(2,delta[1]),np.array([old]),'M0',0.);D=float(B.update(p,np.array([old]),'M0')[0][0]);exact=max(old,float(np.clip((1-d0/max(a,1e-30))/c,0,B.CAP)));err=max(err,abs(D-exact));diss+=y*(D-old)/((1-c*D)*(1-c*old));tr=K0*(1-D)*delta;work+=.5*(tr+lastt)@(delta-last);last=delta;lastt=tr;old=D
            hist.append(dict(test=tag,step=j,beta=beta,D=D,dissipation_Nmm=diss,work_Nmm=float(work)))
        exactcap=y*B.CAP/(1-c*B.CAP);rows.append(dict(test=tag,analytic_G_N_per_mm=float(G),analytic_cap_diss_Nmm=float(exactcap),computed_diss_Nmm=float(diss),cap_fraction=float(exactcap/G),max_damage_error=err,work_balance_fraction=float(abs(work-diss)/max(abs(work),1e-30)),test_pass=bool(err<1e-10 and abs(diss-exactcap)<1e-10)))
    for D in (0.,.4,.9):
        n=-.001;s=.0002;p=B.Potential(np.ones(1),sp.csr_matrix((1,1)),np.array([D]),np.array([[[n,s],[n,s]]]),'M0',0.);rows.append(dict(test=f'contact_D_{D:g}',compression_traction_MPa=K0*n,compression_energy_Nmm=.5*K0*n*n,shear_traction_MPa=K0*(1-D)*s,driving_energy_N_per_mm=float(p.Y[0,0]),test_pass=bool(abs(p.Y[0,0]-.5*K0*s*s)<1e-12)))
    for D in (0.,.9):
        p=B.potential(dict(hi=np.ones(1)),sp.csr_matrix((1,1)),np.full(2,-.001),np.zeros(2),np.array([D]),'M0',0.);new,_=B.update(p,np.array([D]),'M0');rows.append(dict(test=f'pure_compression_D{D:g}',damage_increment=float(new[0]-D),test_pass=bool(abs(new[0]-D)<1e-12 and mx(p.Y)<1e-12)))
    # Analytical cap sensitivity, independent of the coupled solver's fixed cap.
    for beta in (0.,.5,1.):
        y,G,c=cal(beta)
        for cap in (.999,.9999,.99999,.999999):
            q=y*cap/(1-c*cap);rows.append(dict(test=f'cap_beta{beta:g}_{cap:g}',analytic_G_N_per_mm=float(G),analytic_cap_diss_Nmm=float(q),cap_fraction=float(q/G),test_pass=bool(0<q<=G)))
    for D in (.2,.5,.9):
        y0,_,c0=cal(0.);y1,_,c1=cal(1.);q0=y0*D/(1-c0*D);q1=y1*D/(1-c1*D);rows.append(dict(test=f'fixed_D_mode_switch_{D:g}',R_mode_I_Nmm=float(q0),R_mode_II_Nmm=float(q1),revaluation_Nmm=float(q1-q0),damage_dissipation_Nmm=0.,test_pass=bool(np.isfinite(q1-q0))))
    for nleg in (40,80,160):
        old=diss=work=modegrowth=maxpot=0.;last=np.zeros(2);lastt=np.zeros(2);theta=np.r_[np.zeros(nleg+1),np.linspace(0,np.pi/2,nleg+1)[1:],np.full(nleg,np.pi/2)];amps=np.r_[np.linspace(0,.0006,nleg+1),np.full(nleg,.0006),np.linspace(.0006,0,nleg+1)[1:]]
        for j,(a,t) in enumerate(zip(amps,theta)):
            delta=a*np.array([np.cos(t),np.sin(t)]);p=B.potential(dict(hi=np.ones(1)),sp.csr_matrix((1,1)),np.full(2,delta[0]),np.full(2,delta[1]),np.array([old]),'M0',0.);z,_=B.update(p,np.array([old]),'M0');D=float(z[0]);need(D>=old-1e-12,'Local healing');maxpot=max(maxpot,p.evaluate(z,False)[0]);diss+=float(np.sum(p.area*p.y*(D-old)/((1-p.c*D)*p.den0)));tr=K0*(1-D)*delta;work+=.5*(tr+lastt)@(delta-last);last=delta;lastt=tr
            if nleg<j<=2*nleg:modegrowth+=D-old
            hist.append(dict(test=f'nonproportional_local_N{nleg}',step=j,beta=float(np.sin(t)**2),D=D,dissipation_Nmm=diss,work_Nmm=float(work)));old=D
        rows.append(dict(test=f'nonproportional_local_N{nleg}',mode_rotation_damage_growth=modegrowth,final_D=old,dissipation_Nmm=diss,work_balance_fraction=float(abs(work-diss)/max(abs(work),1e-30)),max_potential_Nmm=maxpot,test_pass=bool(maxpot<=1e-12 and diss>=0)))
    for r in rows:
        if 'work_balance_fraction' in r:r['local_balance_pass']=bool(r['work_balance_fraction']<.01)
    return rows,hist

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--previous',required=True);ap.add_argument('--repair',required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--study',choices=['check','pilot','standard'],required=True);a=ap.parse_args();src=B.Source(a.previous);rep=B.Source(a.repair);ss=src.json('EC02B1_summary.json');rr=rep.json('EC02B1R_summary.json');lock=src.json('source_hashes.json');rl=rep.json('source_hashes.json')
    need(ss['study']=='standard' and ss['completed_cases']==66 and ss['passed_cases']==62 and rr['study']=='standard' and rr['EC02B1R_numerical_pass'] and rr['all_four_targets_recovered'],'Need original and repaired standard studies')
    for k,name in [('previous_summary','EC02B1_summary.json'),('previous_case_metrics','case_metrics.csv'),('previous_step_metrics','step_metrics.csv')]:need(rl[k]==B.sha(src.read(name)),'Repair source mismatch '+k)
    for k,p in [('script',Path(B.__file__)),('energy_module',Path(__file__).with_name('ec_fracture_energy.py')),('E3B_mechanical_script',Path(F.__file__))]:need(lock[k]==B.sha(p.read_bytes()),'Source mismatch '+k)
    need(rl['script']==B.sha(Path(R.__file__).read_bytes()),'Repair script mismatch')
    out=a.out;need(not out.exists() or not any(out.iterdir()),'Protected nonempty output');(out/'plots').mkdir(parents=True,exist_ok=True);(out/'new_trajectories').mkdir(exist_ok=True)
    cases={r['case']:r for r in R.records(src,'case_metrics.csv')};rep_cases={r['case']:r for r in R.records(rep,'case_metrics.csv')};bad={k for k,r in cases.items() if not R.yes(r['numerical_pass'])};need(bad==set(R.TARGETS) and all(R.yes(rep_cases[k]['numerical_pass']) for k in bad),'Repair selection mismatch')
    allsteps={}
    for source,tag in [(src,'original'),(rep,'repair')]:
        for r in R.records(source,'step_metrics.csv'):allsteps.setdefault((tag,r['case']),[]).append(r)
    meshes={h:F.mesh(h) for h in (.125,.0625)};ops={(h,op):R.load_metric(src,m,h,op)[0] for h,m in meshes.items() for op in ('FV','CA')}
    base=['DCB_H0.125_M0_L0_FV','ENF_H0.0625_M2_L0.05_CA','MIX_H0.0625_M1_L1_CA'];names=base if a.study=='check' else ([k for k in cases if float(cases[k]['h_tip_mm'])==.0625] if a.study=='pilot' else list(cases))
    plans=[('elastic_DCB','DCB',.125,'M0',0.,'FV',.7,'proportional'),('DCB_M0','DCB',.125,'M0',0.,'FV',1.12,'proportional')]
    if a.study!='check':plans += [('ENF_M2','ENF',.0625,'M2',.0025,'CA',1.12,'proportional'),('MIX_M1','MIX',.125,'M1',1.,'CA',1.12,'proportional'),('MIX_rotate','MIX',.125,'M0',0.,'FV',1.06,'rotate')]
    if a.study=='standard':plans += [('MIX_rotate_CA','MIX',.125,'M2',.0025,'CA',1.06,'rotate'),('MIX_rotate_FV','MIX',.125,'M2',.0025,'FV',1.06,'rotate'),('ENF_M2_strong','ENF',.0625,'M2',.05,'CA',1.12,'proportional')]
    levels={'check':[10,20],'pilot':[10,20,40],'standard':[20,40,80]}[a.study]
    B.dump(out/'experiment_plan.json',dict(archive_cases=names,new_plans=plans,levels=levels,archive_reconstruction_abs_tol_Nmm=1e-9,balance_diagnostic_tolerance=.01,scope='Frozen-mode resistance; interpolated path diagnostics are not equilibrium-path integrals; cap remains 0.999; mode revaluation not added to physical dissipation.'))
    B.dump(out/'source_hashes.json',dict(original_summary=B.sha(src.read('EC02B1_summary.json')),repair_summary=B.sha(rep.read('EC02B1R_summary.json')),prior_hashes=lock,repair_hashes=rl,script=B.sha(Path(__file__).read_bytes())))
    results=[];details=[];newresults=[];newdetails=[];temporal=[];errors=[];sources={}
    for k in names:
        try:
            r=cases[k];h=float(r['h_tip_mm']);tag='repair' if k in bad else 'original';s=rep if tag=='repair' else src;name='trajectories/'+k+'.npz';ar=R.arrays(s,name);sources[k]={'source':tag,'sha256':B.sha(s.read(name))};v,d=audit(meshes[h],ops[h,r['operator']],r['mode'],r['model'],float(r['ell_mm']),ar,allsteps[tag,k],k,tag);results.append(v);details.extend(d)
        except Exception as e:errors.append(dict(case=k,error=repr(e),traceback=traceback.format_exc()))
    B.table(out/'archive_case_energy.csv',results);B.table(out/'archive_step_energy.csv',details);B.dump(out/'source_trajectories.json',sources)
    local,lh=local_tests();B.table(out/'local_tests.csv',local);B.table(out/'local_histories.csv',lh)
    for label,mode,h,model,ell,op,factor,path in plans:
        m=meshes[h];L=ops[h,op];onset,*_=F.screen(m,mode);end=onset*factor*F.fixture(m,mode)[-1];last=None
        knots=np.array([[0.,0.],end,[.75*end[0],1.35*end[1]],[.4*end[0],.4*end[1]],[0.,0.]]) if path=='rotate' else np.array([[0.,0.],end,[0.,0.]])
        for nleg in levels:
            k=f'{label}_N{nleg}';print(k,flush=True)
            try:
                loads=np.vstack([np.linspace(x,y,nleg+1)[:-1] for x,y in zip(knots[:-1],knots[1:])]+[knots[-1:]])
                res,st,ar,fail=R.solve(m,L,mode,model,ell,loads);np.savez_compressed(out/'new_trajectories'/f'{k}.npz',**ar);need(res['numerical_pass'],str(fail));v,d=audit(m,L,mode,model,ell,ar,st,k,'new');v.update(label=label,steps_per_segment=nleg,h_tip_mm=h,operator=op,path=path,solver_pass=res['numerical_pass']);
                if label=='elastic_DCB':v['audit_pass']=bool(v['audit_pass'] and v['max_D']<1e-12 and v['final_dissipation_Nmm']<1e-12)
                newresults.append(v);newdetails.extend(d)
                if last:
                    prev,pa=last;ratio=nleg//prev['steps_per_segment'];ix=np.arange(0,len(ar['D']),ratio);need(len(ix)==len(pa['D']) and np.allclose(ar['loads'][ix],pa['loads'],atol=1e-14,rtol=0),'Common knot mismatch');temporal.append(dict(label=label,coarse_steps=prev['steps_per_segment'],fine_steps=nleg,coarse_balance_fraction=prev['max_balance_fraction'],fine_balance_fraction=v['max_balance_fraction'],damage_common_max=mx(ar['D'][ix]-pa['D']),force_common_rel_l2=float(np.linalg.norm(ar['forces'][ix]-pa['forces'])/max(np.linalg.norm(pa['forces']),1e-30)),fine_balance_pass=v['balance_pass']))
                last=(v,ar)
            except Exception as e:errors.append(dict(case=k,error=repr(e),traceback=traceback.format_exc()));print(errors[-1]['error'],flush=True)
        B.table(out/'new_case_energy.csv',newresults);B.table(out/'new_step_energy.csv',newdetails);B.table(out/'temporal_refinement.csv',temporal)
    B.dump(out/'errors.json',errors)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for k in base:
        ds=[v for v in details if v['case']==k]
        if not ds:continue
        t=[r['step'] for r in ds];ax[0,0].plot(t,[r['work_Nmm'] for r in ds],label=k);ax[0,1].plot(t,[r['balance_Nmm'] for r in ds],label=k);ax[1,0].plot(t,[r['gradient_Nmm'] for r in ds],label=k);ax[1,1].plot(t,np.cumsum([r['mode_revaluation_Nmm'] for r in ds]),label=k)
    for z,title in zip(ax.flat,['External work','Balance residual','Regularization energy','Resistance revaluation (not dissipation)']):z.set_title(title);z.set_ylabel('N mm');z.grid(alpha=.2);z.legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/'plots/01_archive_energy.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for label,*_ in plans:
        q=[v for v in newresults if v['label']==label];ax[0].loglog([v['steps_per_segment'] for v in q],[max(v['max_balance_fraction'],1e-18) for v in q],'o-',label=label);ax[1].loglog([v['steps_per_segment'] for v in q],[max(v['max_path_damage_gap_Nmm'],1e-18) for v in q],'o-',label=label)
    ax[0].set_ylabel('Relative work balance residual');ax[1].set_ylabel('Path damage gap (N mm)')
    for z in ax:z.set_xlabel('Increments per segment');z.legend(fontsize=6);z.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/02_temporal_refinement.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for test in sorted(set(v['test'] for v in lh)):
        q=[v for v in lh if v['test']==test];ax[0].plot([v['step'] for v in q],[v['D'] for v in q],label=test);ax[1].plot([v['step'] for v in q],[v['dissipation_Nmm'] for v in q],label=test)
    ax[0].set_ylabel('D');ax[1].set_ylabel('Cumulative dissipation (N mm)')
    for z in ax:z.legend(fontsize=7);z.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/03_local_mode_tests.png',dpi=150);plt.close(fig)
    ok=bool(len(results)==len(names) and all(v['audit_pass'] for v in results) and len(newresults)==len(plans)*len(levels) and all(v['audit_pass'] for v in newresults) and all(v['test_pass'] for v in local) and not errors)
    summary=dict(stage='EC02B2',study=a.study,archive_cases=len(results),expected_archive_cases=len(names),archive_states=len(details),archive_audit_passes=sum(v['audit_pass'] for v in results),repaired_cases_used=sum(v['source']=='repair' for v in results),archive_balance_passes=sum(v['balance_pass'] for v in results),new_cases=len(newresults),expected_new_cases=len(plans)*len(levels),new_states=len(newdetails),new_audit_passes=sum(v['audit_pass'] for v in newresults),new_balance_passes=sum(v['balance_pass'] for v in newresults),local_tests=len(local),local_passes=sum(v['test_pass'] for v in local),local_balance_tests=sum('local_balance_pass' in v for v in local),local_balance_passes=sum(v.get('local_balance_pass',False) for v in local),temporal_pairs=len(temporal),max_archive_balance_fraction=max((v['max_balance_fraction'] for v in results),default=None),max_new_balance_fraction=max((v['max_balance_fraction'] for v in newresults),default=None),max_archive_path_identity_Nmm=max((v['max_path_identity_Nmm'] for v in results),default=None),errors=len(errors),EC02B2_audit_pass=ok,all_balance_diagnostics_pass=bool(results and newresults and all(v['balance_pass'] for v in results+newresults)),mixed_mode_thermodynamics_certified=False,physical_validation=False,crack_propagation_certified=False)
    B.dump(out/'EC02B2_summary.json',summary)
    with zipfile.ZipFile(out/'EC02B2_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if ok else 1
if __name__=='__main__':raise SystemExit(main())
