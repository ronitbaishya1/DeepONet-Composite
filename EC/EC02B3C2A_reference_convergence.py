#!/usr/bin/env python3
"""C2A: M0 reference refinement with locked C1 fixtures; archived baselines reused."""
import argparse,csv,json,time,traceback,zipfile,io
from pathlib import Path
import numpy as np
import EC02B3C1_fixture_reference as C
E,A,B,F,P=C.E,C.A,C.B,C.F,C.P
mesh,fixture,solve,reactions,diagnostics,name=C.mesh,C.fixture,C.solve,C.reactions,C.diagnostics,C.name
BASE=(.03125,.0625); AX=(.015625,.0625); TR=(.03125,.03125); BOTH=(.015625,.03125)
def job(m,h,hy,N,peak=None):
    k,w=('point',0.) if m=='DCB' else ('mean_both',.5)
    return m,h,hy,k,w,E.PEAK[m] if peak is None else peak,N
def jobs(study):
    if study=='check':return [job('DCB',*h,4,.08) for h in [(.125,.125),(.0625,.125)]]+[job('ENF',*h,4,.025) for h in [(.125,.125),(.125,.0625)]]
    if study=='pilot':return [job('DCB',*AX,60),job('ENF',*TR,60)]
    return [job(m,*h,60) for m in E.PEAK for h in (AX,TR,BOTH)]+[job(m,*AX,120) for m in E.PEAK]
def parse(v):
    if v in ('True','False'):return v=='True'
    if v=='':return None
    try:return float(v)
    except ValueError:return v
def records(raw):return [{k:parse(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(raw.decode()))]
def slim(ar):
    return {**{k:ar[k] for k in ('D','loads','forces','normal','shear','mass','x','mesh_x')},'trace':ar['u'].reshape(len(ar['D']),2,len(ar['mesh_y']),len(ar['mesh_x']),2)[:,:,0].copy()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);args=p.parse_args();src=B.Source(args.previous);su=src.json('EC02B3C1_summary.json');c1lock=src.json('source_hashes.json');A.require(su['study']=='standard' and su['EC02B3C1_numerical_pass'],'Need accepted C1 standard');A.require(c1lock['script']==B.sha(Path(C.__file__).read_bytes()),'C1 source mismatch');lock=c1lock['previous_hashes'];A.require(lock['script']==B.sha(Path(E.__file__).read_bytes()),'B3B2 source mismatch')
    for key,mod in [('script',B),('E3B_mechanical_script',F)]:A.require(lock['inherited'][key]==B.sha(Path(mod.__file__).read_bytes()),key+' hash mismatch')
    for key,mod in [('script',E.R),('b3b1_script',P),('b3a_script',A)]:A.require(lock['previous_hashes'][key]==B.sha(Path(mod.__file__).read_bytes()),key+' upstream hash mismatch')
    A.require(lock['inherited']['energy_module']==B.sha(Path(A.__file__).with_name('ec_fracture_energy.py').read_bytes()),'Energy hash mismatch')
    o=args.out;A.require(not o.exists() or not any(o.iterdir()),'Protected nonempty output');(o/'plots').mkdir(parents=True);(o/'trajectories').mkdir();js=jobs(args.study);B.dump(o/'experiment_plan.json',dict(jobs=js,model='M0',scope='Mean displacement constraint with uniform physical traction patch; rigid strip alternative; mean_both uses 0.25-mm inward distributed support patches (effective span 11.75 mm); other fixtures retain original supports; small-strain model; reference not experimental.',thresholds=dict(damage=.02,force=.01,traction=.05,separation=.05,interface_displacement=.02,front_mm=.0625)))
    B.dump(o/'source_hashes.json',dict(script=B.sha(Path(__file__).read_bytes()),previous_summary=B.sha(src.read('EC02B3C1_summary.json')),previous_hashes=c1lock));cases=[];steps=[];rej=[];errs=[];curves={};aud=[];cache={};base=[];alljobs=list(js)
    if args.study!='check':
        cs=records(src.read('case_metrics.csv'));ss=records(src.read('step_metrics.csv'))
        for mode in sorted({j[0] for j in js}):
            j=job(mode,*BASE,60);key=name(j);r=next(r for r in cs if r['case']==key);rows=[r for r in ss if r['case']==key]
            assert r['completed'] and r['balance_pass'] and not r['small_strain_warning'] and len(rows)==121
            with np.load(io.BytesIO(src.read('trajectories/'+key+'.npz'))) as z:ar=slim({k:z[k] for k in ('D','loads','forces','normal','shear','mass','x','mesh_x','mesh_y','u')})
            assert np.isfinite(ar['D']).all() and np.min(np.diff(ar['D'],axis=0))>=-1e-10
            curves[key]=(rows,ar);base.append(r);alljobs.append(j)
    B.table(o/'archived_baselines.csv',base)
    for j in js:
        mode,h,hy,k,w,peak,N=j;c=name(j);print(c,flush=True);t=time.perf_counter()
        try:
            m=mesh(h,hy);mt,T,bc,patch,weights=fixture(m,mode,k,w);end=peak*bc[-1];loads=np.vstack([np.linspace(np.zeros(2),end,N+1),np.linspace(end,np.zeros(2),N+1)[1:]])
            res,rows,ar,rj=solve(mt,bc,mode,loads);A.require(len(rows)>0,'No accepted states');ar['u']=np.asarray((T@ar['u'].T).T);rows=P.enrich(m,mode,0.,rows,ar,0.)
            for r in rows:r.pop('initial_crack_G_surrogate_N_per_mm',None)
            i=int(np.argmax([r['amplitude_mm'] for r in rows]));patch_err=mean_err=support_err=support_reaction_err=work_err=0.
            for j0,uu in enumerate(ar['u']):
                rr=reactions(m,uu,ar['D'][j0]);work_err=max(work_err,abs(float(uu@rr-ar['loads'][j0]@ar['forces'][j0])))
                if len(patch):
                    mean_err=max(mean_err,abs(float(weights@uu[patch]+ar['loads'][j0,1])))
                    if k in ('mean','mean_both'):patch_err=max(patch_err,float(np.max(abs(rr[patch]+weights*ar['forces'][j0,1]))))
                for d,ww in mt.get('support_constraints',[]):
                    support_err=max(support_err,abs(float(ww@uu[d])));support_reaction_err=max(support_reaction_err,float(np.max(abs(rr[d]-ww*rr[d].sum()))))
            u=ar['u'][i];r=reactions(m,u,ar['D'][i]);aud.append(dict(case=c,patch_nodes=len(patch),support_mean_error_mm=support_err,support_distribution_error_N=support_reaction_err,mean_constraint_error_mm=mean_err,mean_reaction_distribution_error_N=patch_err,virtual_work_error_Nmm=work_err,passed=bool(mean_err<1e-10 and patch_err<1e-5 and work_err<1e-5 and support_err<1e-10 and support_reaction_err<1e-5)))
            ar['patch_dofs']=patch;ar['patch_weights']=weights;ar['peak_physical_reactions']=r;np.savez_compressed(o/'trajectories'/f'{c}.npz',**ar)
            row=dict(case=c,mode=mode,hx=h,hy=hy,fixture=k,width_mm=w,peak_requested_mm=peak,steps_per_leg=N,dofs=m['nr'],runtime_s=time.perf_counter()-t,**E.summarize(res,rows),**diagnostics(m,u));cases.append(row);curves[c]=(rows,slim(ar));steps.extend(dict(case=c,**r) for r in rows);rej.extend(dict(case=c,**r) for r in rj);print('  completed',row['completed'],'strain',row['max_bulk_strain'],'D',row['peak_D'],flush=True);del ar,m,mt,T
        except Exception as ex:errs.append(dict(case=c,error=repr(ex),traceback=traceback.format_exc()));print(repr(ex),flush=True)
        for f,rs in [('case_metrics',cases),('step_metrics',steps),('rejected_attempts',rej),('fixture_audit',aud)]:B.table(o/(f+'.csv'),rs)
        B.dump(o/'errors.json',errs)
    comparisons=[];by={r['case']:r for r in cases+base}
    for a in alljobs:
        for b in alljobs:
            if a[0]!=b[0] or a[3:6]!=b[3:6]:continue
            changed=[i for i in (1,2,6) if a[i]!=b[i]]
            if len(changed)!=1:continue
            k=changed[0]
            if (k!=6 and a[k]<=b[k]) or (k==6 and a[k]>=b[k]):continue
            ca,cb=name(a),name(b)
            if ca not in curves or cb not in curves:continue
            aa,ab=curves[ca];ba,bb=curves[cb];N=min(a[6],b[6]);kind={1:'axial',2:'transverse',6:'temporal'}[k]
            q=E.comparison(aa,ba,ab,bb,kind,a[5],N)
            if q is None:continue
            xx=np.unique(np.r_[ab['mesh_x'],bb['mesh_x']]);dx=np.diff(xx);xq=((xx[1:]+xx[:-1])[:,None]/2+dx[:,None]/2*np.array([-1,1])/np.sqrt(3)).ravel();wt=np.repeat(dx/2,2)
            def trace(rows,ar):
                v=ar['trace'][np.argmax([r['amplitude_mm'] for r in rows])];return np.stack([np.interp(xq,ar['mesh_x'],v[j,:,c]) for j in range(2) for c in range(2)],1)
            ta,tb=trace(aa,ab),trace(ba,bb);q['peak_interface_displacement_relative_L2']=float(np.sqrt(np.sum(wt[:,None]*(ta-tb)**2)/max(np.sum(wt[:,None]*tb**2),1e-30)))
            i=np.argmax([r['amplitude_mm'] for r in aa]);j=np.argmax([r['amplitude_mm'] for r in ba]);ea=np.r_[4,4+np.cumsum(ab['mass'])];eb=np.r_[4,4+np.cumsum(bb['mass'])];ee=np.unique(np.r_[ea,eb]);x=(ee[1:]+ee[:-1])/2;w=np.diff(ee);da=ab['D'][i,np.searchsorted(ea,x,side='right')-1];db=bb['D'][j,np.searchsorted(eb,x,side='right')-1];q['peak_damage_relative_L1']=float(w@abs(da-db)/max(w@abs(db),1e-30));q['peak_integrated_damage_relative']=float(abs(ab['mass']@ab['D'][i]-bb['mass']@bb['D'][j])/max(bb['mass']@bb['D'][j],1e-30));q['peak_dissipation_relative']=float(abs(aa[i]['dissipation_Nmm']-ba[j]['dissipation_Nmm'])/max(abs(ba[j]['dissipation_Nmm']),1e-30))
            eligible=bool(by[ca]['completed'] and by[cb]['completed'] and by[ca]['balance_pass'] and by[cb]['balance_pass'] and q['both_unflagged'] and q['common_accepted_knots']==2*N+1 and q['equal_peak'] and q['damage_relative_L2'] is not None and q['force_relative_L2'] is not None)
            gate=bool(eligible and q['damage_relative_L2']<.02 and q['force_relative_L2']<.01 and q['peak_traction_relative_L2']<.05 and q['peak_separation_relative_L2']<.05 and q['peak_interface_displacement_relative_L2']<.02 and q['max_front_D099_difference_mm']<=.0625+1e-12)
            comparisons.append(dict(candidate=ca,reference=cb,mode=a[0],comparison=kind,eligible=eligible,proposed_pair_gate=gate,**q))
    B.table(o/'matched_comparisons.csv',comparisons)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for mode in sorted({r['mode'] for r in cases}):
        fig,ax=plt.subplots(2,2,figsize=(12,8))
        for r in cases+base:
            if r['mode']!=mode:continue
            q,ar=curves[r['case']];x=[v['amplitude_mm'] for v in q];label=f"{r['hx']:g}/{r['hy']:g} N{r['steps_per_leg']:g}";ax[0,0].plot(x,[v['force_along_ray_N'] for v in q],label=label);ax[0,1].plot(x,[v['max_bulk_strain_fro'] for v in q]);ax[1,0].plot(ar['x'],ar['D'][np.argmax(x)]);ax[1,1].plot(x,[v['front_D0p99_mm'] for v in q])
        for z,title in zip(ax.flat,['Reaction (N)','Max bulk strain','Peak damage','Connected D>=.99 front (mm)']):z.set_title(title);z.grid(alpha=.2)
        ax[0,1].axhline(.02,ls='--');ax[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(o/'plots'/f'{mode}_refinement.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));q=[r for r in comparisons if r['damage_relative_L2'] is not None];ax.bar(range(len(q)),[100*r['damage_relative_L2'] for r in q]);ax.axhline(2,ls='--');ax.set_xticks(range(len(q)),[r['mode']+' '+r['comparison'] for r in q],rotation=60,ha='right');ax.set_ylabel('Damage history discrepancy (%)');fig.tight_layout();fig.savefig(o/'plots'/'04_pair_gates.png',dpi=130);plt.close(fig)
    summary=dict(stage='EC02B3C2A',study=args.study,expected_new_cases=len(js),archived_baselines=len(base),recorded_cases=len(cases),completed_cases=sum(r['completed'] for r in cases),balance_passes=sum(r['balance_pass'] for r in cases),accepted_states=len(steps),rejected_attempts=len(rej),fixture_audits_passed=sum(r['passed'] for r in aud),warning_cases=sum(r['small_strain_warning'] for r in cases),eligible_pairs=sum(r['eligible'] for r in comparisons),pair_gates_passed=sum(r['proposed_pair_gate'] for r in comparisons),errors=len(errs),EC02B3C2A_numerical_pass=bool(len(cases)==len(js) and not errs and all(r['completed'] and r['balance_pass'] for r in cases) and len(aud)==len(js) and all(r['passed'] for r in aud)),all_tested_pairs_pass=bool(comparisons and all(r['proposed_pair_gate'] for r in comparisons)),reference_convergence_certified=False,physical_validation=False)
    B.dump(o/'EC02B3C2A_summary.json',summary)
    with zipfile.ZipFile(o/'EC02B3C2A_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in o.rglob('*'):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
