#!/usr/bin/env python3
"""Distributed displacement fixture, exact mean constraint, M0, inherited solver."""
import argparse,json,time,traceback,zipfile,types,io
from pathlib import Path
import numpy as np
from scipy import sparse as sp
import EC02B3B2_extended_propagation as E
A,B,F,P=E.A,E.B,E.F,E.P

def mesh(h,hy):
    return E.assemble_mesh(np.r_[np.linspace(0,3.5,15)[:-1],np.linspace(3.5,12,round(8.5/h)+1)],np.linspace(0,1,round(1/hy)+1))

def patch_weights(m,a,b,side):
    x=m['x'];w=np.zeros(len(x))
    for i in range(len(x)-1):
        l,r=max(a,x[i]),min(b,x[i+1]);dx=x[i+1]-x[i]
        if r>l:w[i]+=(r-l)*(x[i+1]-(l+r)/2)/dx;w[i+1]+=(r-l)*((l+r)/2-x[i])/dx
    ix=np.flatnonzero(w>1e-14);d=side*m['nd']+2*m['ids'][-1,ix]+1;weights=w[ix]/(b-a)
    assert abs(weights.sum()-1)<1e-12 and abs(weights@x[ix]-(a+b)/2)<1e-12
    return d,weights

def fixture(m,mode,kind,width):
    V,fixed,free,ray=F.fixture(m,mode);nr=m['nr'];T=sp.eye(nr,format='lil');x=m['x'];patch=np.array([],int);weights=np.array([])
    if mode=='DCB' or kind=='point':return m,T.tocsr(),(V,fixed,free,ray),patch,weights
    a,b=6-width/2,6+width/2;patch,weights=patch_weights(m,a,b,0);old=int(np.flatnonzero(V[:,1])[0]);fixed=set(fixed)-{old};V[old]=0;support=[]
    def mean_constraint(dofs,w,values):
        p=int(np.argmax(w));pivot=int(dofs[p]);T[pivot,pivot]=1/w[p]
        for j,d in enumerate(dofs):
            if j!=p:T[pivot,int(d)]=-w[j]/w[p]
        fixed.add(pivot);V[pivot]=values
    if kind=='strip':
        assert np.min(abs(x-a))<1e-12 and np.min(abs(x-b))<1e-12
        fixed.update(patch.tolist());V[patch,1]=-1
    elif kind in ('mean','mean_both'):
        mean_constraint(patch,weights,[0,-1])
        if kind=='mean_both':
            # 0.25-mm inward support patches: effective span 11.75 mm.
            for oldidx,interval in [(0,(0,.25)),(-1,(11.75,12))]:
                fixed.remove(m['nd']+2*m['ids'][-1,oldidx]+1);d,w=patch_weights(m,*interval,1);mean_constraint(d,w,[0,0]);support.append((d,w))
    else:raise ValueError(kind)
    T=T.tocsr();fixed=np.array(sorted(fixed));free=np.setdiff1d(np.arange(nr),fixed);mt=dict(m);mt['kb']=(T.T@m['kb']@T).tocsr();mt['support_constraints']=support
    for key in ('Bn','Bs','Bc'):mt[key]=(m[key]@T).tocsr()
    return mt,T,(V,fixed,free,ray),patch,weights

def clone(fun,**kw):return types.FunctionType(fun.__code__,dict(fun.__globals__,**kw),fun.__name__,fun.__defaults__,fun.__closure__)
def solve(mt,bc,mode,loads):
    step=clone(E.solve_step,F=types.SimpleNamespace(fixture=lambda m,mode:bc))
    return clone(E.coupled,solve_step=step)(mt,mt['L'],mode,'M0',0.,0.,loads,'anderson',1200,3)

def reactions(m,u,D):
    n=m['Bn']@u;s=m['Bs']@u;c=m['Bc']@u;g=1-np.repeat(D,2)
    return m['kb']@u+m['Bn'].T@(m['w']*F.K*np.where(n>=0,g,1)*n)+m['Bs'].T@(m['w']*F.K*g*s)+m['Bc'].T@(m['cw']*F.K*np.minimum(c,0))

def diagnostics(m,u):
    x=(m['x'][1:]+m['x'][:-1])/2;y=(m['y'][1:]+m['y'][:-1])/2
    v=u.reshape(2,len(m['y']),len(m['x']),2);dx=np.diff(m['x'])[None,None,:,None];dy=np.diff(m['y'])[None,:,None,None]*np.array([1.,-1.])[:,None,None,None];peak=np.zeros((2,len(y),len(x)))
    for xi in F.GAUSS:
        for eta in F.GAUSS:
            gx=((1-eta)*(v[:,:-1,1:]-v[:,:-1,:-1])+(1+eta)*(v[:,1:,1:]-v[:,1:,:-1]))/(2*dx)
            gy=((1-xi)*(v[:,1:,:-1]-v[:,:-1,:-1])+(1+xi)*(v[:,1:,1:]-v[:,:-1,1:]))/(2*dy)
            peak=np.maximum(peak,np.sqrt(gx[...,0]**2+gy[...,1]**2+.5*(gx[...,1]+gy[...,0])**2))
    i,j,k=np.unravel_index(peak.argmax(),peak.shape);mask=np.ones_like(peak,dtype=bool);mask[0]&=~((y[:,None]>=.5)&(abs(x[None,:]-6)<=.5))
    return dict(peak_strain_side=int(i),peak_strain_x_mm=float(x[k]),peak_strain_abs_y_mm=float(y[j]),max_strain_outside_loading_neighborhood=float(peak[mask].max()),max_strain_interface_band=float(peak[:,y<=.25,:].max()))

def jobs(study):
    if study=='check':return [('ENF',.125,.125,k,w,.025,4) for k,w in [('point',0),('mean',.5),('strip',.5),('mean_both',.5)]]
    if study=='pilot':return [(m,h,.125,k,w,E.PEAK[m],30) for m in ('ENF','MIX') for h in (.125,.0625) for k,w in [('point',0),('mean',.5),('mean_both',.5)]]
    j=[]
    for m in ('DCB','ENF','MIX'):
        k,w=('point',0) if m=='DCB' else ('mean_both',.5)
        j += [(m,h,hy,k,w,E.PEAK[m],60) for h,hy in [(.125,.125),(.0625,.125),(.03125,.125),(.0625,.0625),(.03125,.0625)]]
        if m!='DCB':j += [(m,h,.125,k,w,E.PEAK[m],60) for h in (.125,.0625) for k,w in [('point',0),('mean',.25),('mean',.5),('strip',.5)]]
    return j

def name(j):m,h,hy,k,w,_,n=j;return f'{m}_X{h:g}_Y{hy:g}_{k}_W{w:g}_N{n}'
def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);args=p.parse_args();src=B.Source(args.previous);su=src.json('EC02B3B2_summary.json');lock=src.json('source_hashes.json');A.require(su['study']=='standard' and su['EC02B3B2_numerical_pass'],'Need accepted B3B2 standard');A.require(lock['script']==B.sha(Path(E.__file__).read_bytes()),'B3B2 source mismatch')
    for key,mod in [('script',B),('E3B_mechanical_script',F)]:A.require(lock['inherited'][key]==B.sha(Path(mod.__file__).read_bytes()),key+' hash mismatch')
    for key,mod in [('script',E.R),('b3b1_script',P),('b3a_script',A)]:A.require(lock['previous_hashes'][key]==B.sha(Path(mod.__file__).read_bytes()),key+' upstream hash mismatch')
    A.require(lock['inherited']['energy_module']==B.sha(Path(A.__file__).with_name('ec_fracture_energy.py').read_bytes()),'Energy hash mismatch')
    o=args.out;A.require(not o.exists() or not any(o.iterdir()),'Protected nonempty output');(o/'plots').mkdir(parents=True);(o/'trajectories').mkdir();js=jobs(args.study);B.dump(o/'experiment_plan.json',dict(jobs=js,model='M0',scope='Mean displacement constraint with uniform physical traction patch; rigid strip alternative; mean_both uses 0.25-mm inward distributed support patches (effective span 11.75 mm); other fixtures retain original supports; small-strain model; reference not experimental.',thresholds=dict(damage=.02,force=.01,traction=.05,separation=.05,interface_displacement=.02,front_mm=.0625)))
    B.dump(o/'source_hashes.json',dict(script=B.sha(Path(__file__).read_bytes()),previous_summary=B.sha(src.read('EC02B3B2_summary.json')),previous_hashes=lock));cases=[];steps=[];rej=[];errs=[];curves={};aud=[];cache={}
    seeded=[]
    for mode in ('ENF','MIX'):
        with np.load(io.BytesIO(src.read(f'trajectories/{mode}_R0625_M0_L0_FV.npz'))) as ar:
            m=E.assemble_mesh(ar['mesh_x'],ar['mesh_y']);i=int(np.argmax(np.linalg.norm(ar['loads'],axis=1)));D=ar['D'][i];load=ar['loads'][i]
            for k,w in [('point',0),('mean',.25),('mean',.5),('strip',.5),('mean_both',.5)]:
                mt,T,bc,patch,weights=fixture(m,mode,k,w);q,f,n,sh,en,eq,H=A.mech(mt,bc,load,D,0.);u=T@q;mg,ms,mr=P.bulk_gradient(m,u);err=A.mx(u-ar['u'][i]) if k=='point' else None
                seeded.append(dict(mode=mode,fixture=k,width_mm=w,frozen_damage_max=float(D.max()),max_gradient=mg,max_strain=ms,rotation=mr,force_N=float(f@bc[-1]),equilibrium_N=eq,archived_point_displacement_error_mm=err,passed=bool(eq<1e-5 and (err is None or err<1e-7)),**diagnostics(m,u)))
    B.table(o/'frozen_damage_fixture.csv',seeded)
    for j in js:
        mode,h,hy,k,w,peak,N=j;c=name(j);print(c,flush=True);t=time.perf_counter()
        try:
            if (h,hy) not in cache:cache[h,hy]=mesh(h,hy)
            m=cache[h,hy];mt,T,bc,patch,weights=fixture(m,mode,k,w);end=peak*bc[-1];loads=np.vstack([np.linspace(np.zeros(2),end,N+1),np.linspace(end,np.zeros(2),N+1)[1:]])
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
            row=dict(case=c,mode=mode,hx=h,hy=hy,fixture=k,width_mm=w,peak_requested_mm=peak,steps_per_leg=N,dofs=m['nr'],runtime_s=time.perf_counter()-t,**E.summarize(res,rows),**diagnostics(m,u));cases.append(row);curves[c]=(rows,ar);steps.extend(dict(case=c,**r) for r in rows);rej.extend(dict(case=c,**r) for r in rj);print('  completed',row['completed'],'strain',row['max_bulk_strain'],'D',row['peak_D'],flush=True)
        except Exception as ex:errs.append(dict(case=c,error=repr(ex),traceback=traceback.format_exc()));print(repr(ex),flush=True)
        for f,rs in [('case_metrics',cases),('step_metrics',steps),('rejected_attempts',rej),('fixture_audit',aud)]:B.table(o/(f+'.csv'),rs)
        B.dump(o/'errors.json',errs)
    comparisons=[];by={r['case']:r for r in cases}
    for i,a in enumerate(js):
        for b in js[i+1:]:
            if a[0]!=b[0] or a[5:]!=b[5:]:continue
            changed=[k for k in (1,2,3,4) if a[k]!=b[k]]
            if not changed or (len(changed)>1 and set(changed)!={3,4}):continue
            ca,cb=name(a),name(b)
            if ca not in curves or cb not in curves:continue
            q=E.comparison(curves[ca][0],curves[cb][0],curves[ca][1],curves[cb][1],'mesh' if changed[0] in (1,2) else 'fixture',a[5],a[6])
            if q is None:continue
            aa,ab=curves[ca];ba,bb=curves[cb];xx=np.unique(np.r_[ab['mesh_x'],bb['mesh_x']]);dx=np.diff(xx);xq=((xx[1:]+xx[:-1])[:,None]/2+dx[:,None]/2*np.array([-1,1])/np.sqrt(3)).ravel();wt=np.repeat(dx/2,2)
            def trace(rows,ar):
                i=max(range(len(rows)),key=lambda j:rows[j]['amplitude_mm']);v=ar['u'][i].reshape(2,len(ar['mesh_y']),len(ar['mesh_x']),2)[:,0];return np.stack([np.interp(xq,ar['mesh_x'],v[k,:,c]) for k in range(2) for c in range(2)],axis=1)
            ta,tb=trace(aa,ab),trace(ba,bb);q['peak_interface_displacement_relative_L2']=float(np.sqrt(np.sum(wt[:,None]*(ta-tb)**2)/max(np.sum(wt[:,None]*tb**2),1e-30)))
            kind='axial' if changed==[1] else 'transverse' if changed==[2] else 'fixture';eligible=bool(kind!='fixture' and by[ca]['completed'] and by[cb]['completed'] and by[ca]['balance_pass'] and by[cb]['balance_pass'] and q['both_unflagged'] and q['common_accepted_knots']>=2*a[6]+1 and q['equal_peak'] and q['damage_relative_L2'] is not None);gate=bool(eligible and q['damage_relative_L2']<.02 and q['force_relative_L2']<.01 and q['peak_traction_relative_L2']<.05 and q['peak_separation_relative_L2']<.05 and q['peak_interface_displacement_relative_L2']<.02 and abs(q['peak_front_delta_mm'])<=.0625+1e-12)
            comparisons.append(dict(candidate=ca,reference=cb,comparison=kind,eligible=eligible,proposed_pair_gate=gate,**q))
    B.table(o/'matched_comparisons.csv',comparisons)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for mode in sorted({r['mode'] for r in cases}):
        fig,ax=plt.subplots(2,2,figsize=(12,8))
        for r in cases:
            if r['mode']!=mode:continue
            q,ar=curves[r['case']];x=[v['amplitude_mm'] for v in q];label=f"{r['hx']:g}/{r['hy']:g} {r['fixture']} {r['width_mm']:g}";ax[0,0].plot(x,[v['force_along_ray_N'] for v in q],label=label);ax[0,1].plot(x,[v['max_bulk_strain_fro'] for v in q]);ax[1,0].plot(ar['x'],ar['D'][np.argmax(x)]);ax[1,1].plot(x,[v['front_D0p99_mm'] for v in q])
        for z,title in zip(ax.flat,['Reaction (N)','Max bulk strain','Peak damage','Connected D>=.99 front (mm)']):z.set_title(title);z.grid(alpha=.2)
        ax[0,1].axhline(.02,ls='--');ax[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(o/'plots'/f'{mode}_fixture.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for z,mode in zip(ax,['ENF','MIX']):
        r=[v for v in seeded if v['mode']==mode];z.bar(range(len(r)),[v['max_strain'] for v in r]);z.set_xticks(range(len(r)),[f"{v['fixture']} {v['width_mm']:g}" for v in r],rotation=30,ha='right');z.axhline(.02,ls='--');z.set_title(mode+' frozen-damage fixture check')
    fig.tight_layout();fig.savefig(o/'plots/04_frozen_damage_fixture.png',dpi=130);plt.close(fig)
    summary=dict(stage='EC02B3C1',study=args.study,expected_cases=len(js),recorded_cases=len(cases),completed_cases=sum(r['completed'] for r in cases),balance_passes=sum(r['balance_pass'] for r in cases),accepted_states=len(steps),rejected_attempts=len(rej),fixture_audits_passed=sum(r['passed'] for r in aud),frozen_damage_tests=len(seeded),frozen_damage_passes=sum(r['passed'] for r in seeded),warning_cases=sum(r['small_strain_warning'] for r in cases),comparisons=len(comparisons),eligible_mesh_pairs=sum(r['eligible'] for r in comparisons),mesh_pair_gates_passed=sum(r['proposed_pair_gate'] for r in comparisons),errors=len(errs),EC02B3C1_numerical_pass=bool(len(cases)==len(js) and not errs and all(r['completed'] and r['balance_pass'] for r in cases) and all(r['passed'] for r in aud+seeded)),reference_convergence_certified=False,physical_validation=False)
    B.dump(o/'EC02B3C1_summary.json',summary)
    with zipfile.ZipFile(o/'EC02B3C1_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in o.rglob('*'):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
