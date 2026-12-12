#!/usr/bin/env python3
"""EC02B3B1: M0 propagation screen, common displacement histories.
Virtual crack-extension estimates and small-strain warnings are diagnostics,
not physical validation or calibrated fracture criteria. Uses original Q4 mesh.
"""
import argparse, json, time, traceback, zipfile
from pathlib import Path
import numpy as np
import EC02B3A_decohesion as A
from ec_fracture_energy import cal, K0
B=A.B; F=A.F; R=A.R
CAP=.999999
PEAK={'DCB':.30,'ENF':.22,'MIX':.36}
THRESH=(.1,.5,.9,.99,.9999)

def front(D,m,threshold):
    # Contiguous region from starter crack, not maximum x of isolated islands.
    yes=D>=threshold; n=int(np.flatnonzero(~yes)[0]) if np.any(~yes) else len(yes)
    return float(np.sum(m['hi'][:n])),float(np.sum(m['hi'][yes])),n

def bulk_gradient(m,u):
    # Evaluate all four Gauss points per Q4 element, both arms.
    nx=len(m['x']);ny=len(m['y']);v=u.reshape(2,ny,nx,2)
    dx=np.diff(m['x'])[None,None,:,None];dy=np.diff(m['y'])[None,:,None,None]*np.array([1.,-1.])[:,None,None,None]
    v00=v[:,:-1,:-1];v10=v[:,:-1,1:];v11=v[:,1:,1:];v01=v[:,1:,:-1]
    mg=ms=mr=0.
    for xi in F.GAUSS:
      for eta in F.GAUSS:
        gx=((1-eta)*(v10-v00)+(1+eta)*(v11-v01))/(2*dx)
        gy=((1-xi)*(v01-v00)+(1+xi)*(v11-v10))/(2*dy)
        mg=max(mg,float(np.max(np.sqrt(np.sum(gx*gx+gy*gy,axis=-1)))))
        ex=gx[...,0];ey=gy[...,1];es=.5*(gx[...,1]+gy[...,0]);rot=.5*(gx[...,1]-gy[...,0])
        ms=max(ms,float(np.max(np.sqrt(ex*ex+ey*ey+2*es*es))));mr=max(mr,A.mx(rot))
    return mg,ms,mr

def virtual(m,h,mode,kappa):
    bc=F.fixture(m,mode);amp=.01;load=amp*bc[-1];rows=[]
    for length in (0.,.5,1.,2.):
        d=np.where(m['xi']<4+length,CAP,0.);j=int(np.flatnonzero(d==0)[0]);actual=float(np.sum(m['hi'][:j]));u,f,n,s,e,eq,H=A.mech(m,bc,load,d,kappa)
        d[j]=CAP;u2,f2,n2,s2,e2,eq2,H2=A.mech(m,bc,load,d,kappa,u)
        g=(e-e2)/m['hi'][j];mg,ms,mr=bulk_gradient(m,u)
        if not (np.isfinite(g) and g>0 and max(eq,eq2)<1e-5):raise RuntimeError('Virtual release diagnostic failed')
        rows.append(dict(mode=mode,h_tip_mm=h,kappa=kappa,seeded_advance_mm=actual,extension_mm=float(m['hi'][j]),reference_amplitude_mm=amp,energy_before_Nmm=e,energy_after_Nmm=e2,G_virtual_N_per_mm=g,G_over_amplitude_squared=g/amp**2,amplitude_at_GIc_mm=float(amp*np.sqrt(F.GI/g)),amplitude_at_GIIc_mm=float(amp*np.sqrt(F.GII/g)),G_virtual_at_planned_peak=g*(PEAK[mode]/amp)**2,equilibrium_N=max(eq,eq2),max_bulk_gradient=mg,max_bulk_strain=ms,passed=True))
    return rows

def enrich(m,mode,kappa,rows,ar,vg):
    ray=F.fixture(m,mode)[-1];old=np.zeros(m['n']);local_diss=np.zeros(m['n']);enriched=[];mmax=0.;gmax=0.;smax=0.;rmax=0.
    for i,r in enumerate(rows):
        D=ar['D'][i];beta=ar['beta'][i];n=ar['normal'][i].reshape(-1,2);s=ar['shear'][i].reshape(-1,2);amp=np.hypot(np.maximum(n,0),s);y,G,c=cal(beta);g=1-(1-kappa)*D[:,None]
        d0=np.sqrt(2*y/(K0*(1-kappa)));dc=d0/(1-c*CAP);resist=y*D[:,None]/(1-c*D[:,None]);frac=resist/G
        local_diss+=np.mean(y*(D-old)[:,None]/((1-c*D[:,None])*(1-c*old[:,None])),axis=1);old=D.copy()
        # local dissipation in N/mm; volume-weighted sum must match solver.
        total=float(m['hi']@local_diss);assert abs(total-r['dissipation_Nmm'])<1e-9*max(1.,abs(total))
        mg,ms,mr=bulk_gradient(m,ar['u'][i]);gmax=max(gmax,mg);smax=max(smax,ms);rmax=max(rmax,mr)
        a=float(ar['loads'][i]@ray/(ray@ray));v=vg*a*a
        q=dict(r,amplitude_mm=a,force_along_ray_N=float(ar['forces'][i]@ray),max_effective_separation_mm=float(amp.max()),max_separation_to_local_cap=float(np.max(amp/dc)),max_degraded_traction_MPa=float(np.max(K0*g*amp)),max_bulk_gradient_fro=mg,max_bulk_strain_fro=ms,max_small_rotation=mr,gradient_warning=bool(mg>.1),strain_warning=bool(ms>.02),initial_crack_G_surrogate_N_per_mm=v,max_instantaneous_resistance_fraction=float(frac.max()),local_diss_reconstructed_Nmm=total)
        for t in THRESH:
            f,area,count=front(D,m,t);tag=str(t).replace('.','p');q.update({f'front_D{tag}_mm':f,f'area_D{tag}_mm2':area,f'connected_cells_D{tag}':count})
        # Conservative combined diagnostic: high D AND at least 99% instantaneous
        # resistance integral at both Gauss samples. Not pathwise dissipation proof.
        qualified=(D>=.99)&(np.min(frac,axis=1)>=.99);q['front_high_resistance_mm']=front(qualified.astype(float),m,.5)[0]
        if np.any(D>=.99):q['max_traction_high_D_MPa']=float(np.max((K0*g*amp)[D>=.99]))
        else:q['max_traction_high_D_MPa']=None
        enriched.append(q)
    ar['local_dissipation_final_N_per_mm']=local_diss
    return enriched

def compare(a,b,ar,br,kind):
    # Only common accepted physical loading knots; loading and unloading separated.
    def keyed(r):
        p=int(np.argmax([q['amplitude_mm'] for q in r]));return {(i>p,round(q['amplitude_mm'],12)):i for i,q in enumerate(r)}
    ka=keyed(a);kb=keyed(b);keys=sorted(set(ka)&set(kb));res=[]
    if not keys:return None
    # Common piecewise-constant interface quadrature by union of cell boundaries.
    ea=np.r_[4,4+np.cumsum(ar['mass'])];eb=np.r_[4,4+np.cumsum(br['mass'])];e=np.unique(np.round(np.r_[ea,eb],12));x=(e[1:]+e[:-1])/2;w=np.diff(e);ia=np.clip(np.searchsorted(ea,x,side='right')-1,0,len(ea)-2);ib=np.clip(np.searchsorted(eb,x,side='right')-1,0,len(eb)-2)
    num=den=fn=fd=0.;maxdiff=maxfront=0.
    for key in keys:
        i=ka[key];j=kb[key];d=ar['D'][i,ia]-br['D'][j,ib];num+=float(w@(d*d));den+=float(w@(br['D'][j,ib]**2));f=ar['forces'][i]-br['forces'][j];fn+=float(f@f);fd+=float(br['forces'][j]@br['forces'][j]);maxdiff=max(maxdiff,A.mx(d));maxfront=max(maxfront,abs(a[i]['front_D0p99_mm']-b[j]['front_D0p99_mm']))
    return dict(kind=kind,common_accepted_knots=len(keys),max_common_amplitude_mm=max(k[1] for k in keys),damage_relative_L2=float(np.sqrt(num/den)) if den>1e-30 else None,force_relative_L2=float(np.sqrt(fn/fd)) if fd>1e-30 else None,max_damage_difference=maxdiff,max_front_D099_difference_mm=maxfront)

def plot(out,rows,curves,vrows):
    import matplotlib.pyplot as plt
    for mode in sorted({r['mode'] for r in rows}):
        fig,ax=plt.subplots(2,2,figsize=(11,7))
        for r in rows:
            if r['mode']!=mode:continue
            q,ar=curves[r['case']];a=[v['amplitude_mm'] for v in q];lab=f"h={r['h_tip_mm']:g} k={r['kappa']:g} N={r['steps_per_leg']}"
            ax[0,0].plot(a,[v['force_along_ray_N'] for v in q],label=lab);ax[0,1].plot(a,[v['max_D'] for v in q],label=lab);ax[1,0].plot(a,[v['front_D0p99_mm'] for v in q],label=lab);ax[1,1].plot(ar['x'],ar['D'][-1],label=lab)
        for z,title in zip(ax.flat,('Generalized reaction (N)','Maximum damage','Connected D ≥ .99 advance (mm)','Final damage field')):z.set_title(title);z.grid(alpha=.25);z.legend(fontsize=7)
        for z in ax.flat[:3]:z.set_xlabel('Prescribed amplitude (mm)')
        ax[1,1].set_xlabel('Interface x (mm)');fig.tight_layout();fig.savefig(out/'plots'/f'01_{mode}_propagation.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for mode,h in sorted({(v['mode'],v['h_tip_mm']) for v in vrows}):
        q=[v for v in vrows if v['mode']==mode and v['h_tip_mm']==h and v['kappa']==0];lab=f'{mode} h={h:g}';ax[0].plot([v['seeded_advance_mm'] for v in q],[v['amplitude_at_GIc_mm'] for v in q],'o-',label=lab);ax[1].plot([v['seeded_advance_mm'] for v in q],[v['amplitude_at_GIIc_mm'] for v in q],'o-',label=lab)
    for z,title in zip(ax,('Amplitude at GIc','Amplitude at GIIc')):z.set_title(title);z.set_xlabel('Prescribed crack advance (mm)');z.set_ylabel('Amplitude (mm)');z.grid(alpha=.2);z.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'plots/02_virtual_release.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for r in rows:
        q,_=curves[r['case']];a=[v['amplitude_mm'] for v in q];ax[0].plot(a,[v['balance_Nmm'] for v in q],label=r['case']);ax[1].plot(a,[v['max_bulk_gradient_fro'] for v in q],label=r['case'])
    ax[0].set_ylabel('Energy residual (N mm)');ax[1].set_ylabel('Max displacement-gradient Frobenius norm');ax[1].axhline(.1,ls='--',color='black');
    for z in ax:z.set_xlabel('Amplitude (mm)');z.grid(alpha=.2);z.legend(fontsize=5)
    fig.tight_layout();fig.savefig(out/'plots/03_energy_validity.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--b1',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--max-iterations',type=int,default=240);p.add_argument('--max-bisections',type=int,default=3);a=p.parse_args()
    A.require(a.max_iterations>0 and 0<=a.max_bisections<=8,'Invalid iteration or bisection limits')
    src=B.Source(a.previous);b1=B.Source(a.b1);su=src.json('EC02B3A_summary.json');lock=src.json('source_hashes.json');A.require(su['study']=='standard' and su['EC02B3A_verification_pass'] and su['all_screening_completed'],'Need accepted EC02B3A standard');A.require(lock['script']==B.sha(Path(A.__file__).read_bytes()),'EC02B3A source mismatch');A.require(lock['b1_summary']==B.sha(b1.read('EC02B1_summary.json')),'B1 source mismatch')
    # Verify unchanged mechanical and energy modules against B3A provenance.
    prior=lock['prior_hashes']['prior_hashes'];A.require(prior['script']==B.sha(Path(B.__file__).read_bytes()) and prior['energy_module']==B.sha(Path(A.__file__).with_name('ec_fracture_energy.py').read_bytes()) and prior['E3B_mechanical_script']==B.sha(Path(F.__file__).read_bytes()),'Inherited source hash mismatch')
    out=a.out;A.require(not out.exists() or not any(out.iterdir()),'Protected nonempty output');(out/'plots').mkdir(parents=True);(out/'trajectories').mkdir()
    hs=(.125,) if a.study!='standard' else (.125,.0625);modes=('DCB',) if a.study=='check' else ('DCB','ENF','MIX');N={'check':20,'pilot':40,'standard':60}[a.study]
    # Check is a modest continuation smoke test. Pilot and standard use identical peaks.
    trials=[(mode,h,0.,N,.08 if a.study=='check' else PEAK[mode]) for mode in modes for h in hs]
    if a.study=='standard':trials += [(mode,.0625,1e-6,N,PEAK[mode]) for mode in modes]+[(mode,.0625,0.,2*N,PEAK[mode]) for mode in modes]
    B.dump(out/'experiment_plan.json',dict(trials=trials,cap=CAP,model='M0',operator='FV',max_iterations=a.max_iterations,max_bisections=a.max_bisections,front_thresholds=THRESH,gradient_warning=.1,strain_warning=.02,scope='Fixed E3B geometry; refinement only from 3.5 to 4.5 mm; virtual extension uses prescribed high damage, no J-integral; small-strain screening, not physical certification.'))
    B.dump(out/'source_hashes.json',dict(previous_summary=B.sha(src.read('EC02B3A_summary.json')),previous_source_hashes=B.sha(src.read('source_hashes.json')),b1_summary=B.sha(b1.read('EC02B1_summary.json')),b3a_script=lock['script'],script=B.sha(Path(__file__).read_bytes())))
    meshes={h:F.mesh(h) for h in hs};verified={h:R.load_metric(b1,m,h,'FV') for h,m in meshes.items()};ops={h:v[0] for h,v in verified.items()};B.table(out/'operator_sources.csv',[v[1] for v in verified.values()]);vrows=[];rows=[];steps=[];reject=[];errors=[];curves={}
    for mode in modes:
        for h,m in meshes.items():
            for k in sorted({t[2] for t in trials if t[0]==mode and t[1]==h}):vrows+=virtual(m,h,mode,k)
    B.table(out/'virtual_release.csv',vrows)
    for mode,h,k,N,peak in trials:
        name=f'{mode}_H{h:g}_k{k:g}_N{N}';m=meshes[h];print('Starting',name,'peak',peak,flush=True);t=time.perf_counter()
        try:
            end=peak*F.fixture(m,mode)[-1];loads=np.vstack((np.linspace(np.zeros(2),end,N+1),np.linspace(end,np.zeros(2),N+1)[1:]));result,rr,ar,rej=A.coupled(m,ops[h],mode,'M0',0.,loads,CAP,k,True,split=a.max_bisections,maxit=a.max_iterations)
            A.require(len(rr)>0,'No accepted states');vg=next(v['G_over_amplitude_squared'] for v in vrows if v['mode']==mode and v['h_tip_mm']==h and v['kappa']==k and v['seeded_advance_mm']==0.)
            q=enrich(m,mode,k,rr,ar,vg);i=int(np.argmax([v['amplitude_mm'] for v in q]));last=q[-1];maxamp=q[i]['amplitude_mm'];f99=max(v['front_D0p99_mm'] for v in q);f9999=max(v['front_D0p9999_mm'] for v in q);fres=max(v['front_high_resistance_mm'] for v in q)
            row=dict(case=name,mode=mode,h_tip_mm=h,kappa=k,steps_per_leg=N,peak_requested_mm=peak,peak_accepted_mm=maxamp,**result,front_D05_mm=max(v['front_D0p5_mm'] for v in q),front_D099_mm=f99,front_D09999_mm=f9999,front_high_resistance_mm=fres,propagation_milestone=bool(f99>=.5-1e-10),high_resistance_milestone=bool(fres>=.5-1e-10),max_bulk_gradient=max(v['max_bulk_gradient_fro'] for v in q),max_bulk_strain=max(v['max_bulk_strain_fro'] for v in q),small_strain_warning=bool(any(v['gradient_warning'] or v['strain_warning'] for v in q)),max_iterations_used=max(v['iterations'] for v in q),final_fracture_balance_fraction=abs(last['balance_Nmm'])/max(last['dissipation_Nmm'],1e-30) if result['completed'] and last['dissipation_Nmm']>1e-15 else None,runtime_s=time.perf_counter()-t)
            rows.append(row);steps.extend(dict(case=name,**v) for v in q);reject.extend(dict(case=name,**v) for v in rej);curves[name]=(q,ar);np.savez_compressed(out/'trajectories'/f'{name}.npz',**ar);print('Result',name,result['completed'],'D',result['max_D'],'front .99',f99,'balance',result['max_balance_fraction'],flush=True)
        except Exception as ex:errors.append(dict(case=name,error=repr(ex),traceback=traceback.format_exc()));print('Error',repr(ex),flush=True)
        B.table(out/'case_metrics.csv',rows);B.table(out/'step_metrics.csv',steps);B.table(out/'rejected_attempts.csv',reject);B.dump(out/'errors.json',errors)
    comp=[]
    for i,x in enumerate(rows):
      for y in rows[i+1:]:
        if x['mode']!=y['mode'] or x['peak_requested_mm']!=y['peak_requested_mm']:continue
        dif=[k for k in ('h_tip_mm','kappa','steps_per_leg') if x[k]!=y[k]]
        if len(dif)!=1:continue
        v=compare(*[curves[x['case']][0],curves[y['case']][0],curves[x['case']][1],curves[y['case']][1],dif[0]])
        if v:comp.append(dict(case_a=x['case'],case_b=y['case'],both_completed=bool(x['completed'] and y['completed']),**v))
    B.table(out/'matched_comparisons.csv',comp)
    try:plot(out,rows,curves,vrows)
    except Exception as ex:errors.append(dict(case='plots',error=repr(ex),traceback=traceback.format_exc()));B.dump(out/'errors.json',errors)
    summary=dict(stage='EC02B3B1',study=a.study,expected_cases=len(trials),recorded_cases=len(rows),completed_cases=sum(r['completed'] for r in rows),balance_passes=sum(r['balance_pass'] for r in rows),accepted_states=sum(r['accepted_states'] for r in rows),rejected_attempts=len(reject),virtual_release_tests=len(vrows),matched_comparisons=len(comp),max_D=max((r['max_D'] for r in rows),default=0.),max_front_D099_mm=max((r['front_D099_mm'] for r in rows),default=0.),max_front_high_resistance_mm=max((r['front_high_resistance_mm'] for r in rows),default=0.),milestone_cases=sum(r['propagation_milestone'] for r in rows),high_resistance_milestone_cases=sum(r['high_resistance_milestone'] for r in rows),small_strain_warning_cases=sum(r['small_strain_warning'] for r in rows),errors=len(errors),EC02B3B1_screen_recorded=bool(len(rows)==len(trials) and not errors),all_coupled_completed=bool(len(rows)==len(trials) and all(r['completed'] for r in rows)),all_balance_passed=bool(len(rows)==len(trials) and all(r['balance_pass'] for r in rows)),physical_validation=False,crack_propagation_certified=False,mixed_mode_thermodynamics_certified=False)
    B.dump(out/'EC02B3B1_summary.json',summary)
    with zipfile.ZipFile(out/'EC02B3B1_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if summary['EC02B3B1_screen_recorded'] else 1
if __name__=='__main__':raise SystemExit(main())
