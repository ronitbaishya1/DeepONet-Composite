#!/usr/bin/env python3
"""Independent continuum energy and weak variation audit; no new damage solves."""
import argparse,csv,io,json,re,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import roots_legendre
from ec_fracture_energy import A,GR,K0,cal,phase,phase_derivatives,graph,rect,Potential
from EC02A1_variational_audit import Source,sha,dump,table,specs
OPS=('legacy','CA','guarded_full'); ELLS=(.001,.0025,.01,.05,.1,.25,.5,1.); FIELDS=('smooth','broad','narrow','high_damage','x_only','z_only'); LAWS=('M1','M2')
def profile(x,name):
    X,Z=x.T
    if name in ('smooth','x_only','z_only'):
        k=0. if name=='z_only' else np.pi/24; l=0. if name=='x_only' else np.pi/8; a=k*X;b=l*Z
        return .45+.3*np.cos(a)*np.cos(b),.3*np.c_[-k*np.sin(a)*np.cos(b),-l*np.cos(a)*np.sin(b)]
    sx,sz=(.65,.35) if name=='narrow' else (1.7,1.15);a=(X-9.3)/sx;b=(Z-5.1)/sz;u=np.exp(-.5*(a*a+b*b));base,amp=(.9,.095) if name=='high_damage' else (.03,.9)
    return base+amp*u,amp*np.c_[-a*u/sx,-b*u/sz]
def probes(x,name):
    X,Z=x.T;D,g=profile(x,name);yield 'profile_amplitude',D-.45,g
    k,l=2*np.pi/24,np.pi/8;a=k*X+.27;b=l*Z-.16
    yield 'oscillatory',np.cos(a)*np.cos(b),np.c_[-k*np.sin(a)*np.cos(b),-l*np.cos(a)*np.sin(b)]
    a=(X-9.7)/.85;b=(Z-4.8)/.55;u=np.exp(-.5*(a*a+b*b));yield 'shifted_local',u,np.c_[-a*u/.85,-b*u/.55]
def transform(D,law):return phase_derivatives(D) if law=='M1' else (D,np.ones_like(D),np.zeros_like(D))
def continuum(order,hole):
    p,w=roots_legendre(order//16)
    def composite(L,lo,hi):
        cuts=np.unique(np.r_[np.arange(0,L+.001,.5),np.arange(lo,hi+.001,.125)]);a=cuts[:-1];d=np.diff(cuts)/2
        return (a[:,None]+d[:,None]*(p+1)).ravel(),(d[:,None]*w).ravel()
    xs,wx=composite(24,7.5,11.);zs,wz=composite(8,3.5,6.5);X,Z=np.meshgrid(xs,zs);x=np.c_[X.ravel(),Z.ravel()];m=np.outer(wz,wx).ravel()
    if hole:
        p,w=roots_legendre(order);r=p+1;theta=(np.arange(2*order)+.5)*np.pi/order;R,T=np.meshgrid(r,theta)
        x=np.vstack((x,np.c_[12+R.ravel()*np.cos(T.ravel()),4+R.ravel()*np.sin(T.ravel())]));m=np.r_[m,-(np.tile(w*r,(len(theta),1))*np.pi/order).ravel()]
    out={}
    for f in FIELDS:
        D,g=profile(x,f);pr=list(probes(x,f))
        for law in LAWS:
            s,p,pp=transform(D,law);gs=p[:,None]*g;val=np.sum(m[:,None]*gs**2,axis=0)
            dv=[float(2*np.sum(m[:,None]*gs*(p[:,None]*gp+(pp*v)[:,None]*g))) for _,v,gp in pr];out[f,law]=np.r_[val,dv]
    return out
def reference(hole):
    low=continuum(128,hole);hi=continuum(256,hole);order=256
    def errors(a,b):return {k:max(float(abs(a[k][:2].sum()-b[k][:2].sum())/b[k][:2].sum()),float(np.linalg.norm(a[k][2:]-b[k][2:])/max(np.linalg.norm(b[k][2:]),1e-30))) for k in b}
    er=errors(low,hi)
    if max(er.values())>1e-7:low=hi;hi=continuum(512,hole);er=errors(low,hi);order=512
    rows=[]
    for (f,law),v in hi.items():
        ee=abs(low[f,law][:2].sum()-v[:2].sum())/v[:2].sum();ve=np.linalg.norm(low[f,law][2:]-v[2:])/max(np.linalg.norm(v[2:]),1e-30)
        rows.append(dict(domain='hole' if hole else 'rectangle',field=f,law=law,order=order,energy_x=float(v[0]),energy_z=float(v[1]),energy_total=float(v[:2].sum()),variation_amplitude=float(v[2]),variation_oscillatory=float(v[3]),variation_shifted_local=float(v[4]),quadrature_energy_rel=float(ee),quadrature_variation_rel=float(ve),passed=bool(max(ee,ve)<1e-6 and v[:2].sum()>0)))
    return hi,rows
def l2(a,m):return float(np.sqrt(np.sum(m*a*a)/m.sum()))
def load_ops(prior,srcs,names):
    index={(r['case'],r['operator']):r for r in csv.DictReader(io.StringIO(prior.read('operator_sources.csv').decode()))};out={};prov=[]
    for n in names:
        out[n]={}
        for op in OPS:
            r=index[n,op];src=srcs[{'legacy':'EC01A','CA':'EC01CA','guarded_full':'EC01CB'}[op]] if n.startswith('K11_') else srcs['EC01CC'];q,dig=src.npz(r['source'])
            if dig!=r['sha256']:raise ValueError('Operator hash mismatch '+r['source'])
            if op!='legacy' and not bool(q.get('candidate_pass',q.get('accepted',False))):raise ValueError('Unaccepted '+r['source'])
            x,m,e,w=(q[k] for k in ('coords','mass','edges','weights'));B,L=graph(x,m,e,w)
            if op!='legacy' and not all(np.array_equal(v,u) for v,u in zip((x,m),out[n]['legacy'][:2])):raise ValueError('Unmatched nodes/masses '+n)
            out[n][op]=(x,m,e,w,B,L);prov.append(dict(case=n,operator=op,sha256=dig,nodes=len(x),edges=len(e)))
    return out,prov
def audit_fields(ops,refs):
    rows=[];sweep=[];variations=[];equiv=[]
    for n,operators in ops.items():
        ref=refs['hole' in n]
        for op,(x,m,e,w,B,L) in operators.items():
            for field in FIELDS:
                D,g=profile(x,field);pro=list(probes(x,field));X,Z=x.T;amp=(.5+1.5*np.exp(-.5*((X-9.3)/2.)**2-.5*((Z-5.1)/1.5)**2))[:,None];beta=np.column_stack((np.full(len(x),.2),.5+.3*np.sin(X/24*np.pi)));y,_,_=cal(beta);mag=amp*np.sqrt(2*y/K0);delta=np.zeros((len(x),2,3));delta[...,0]=mag*np.sqrt(1-beta);delta[...,1]=mag*np.sqrt(beta)
                lr=Potential(m,L,.4*D,delta,'M0',0.).evaluate(D,False)[1]/m;local_rms=l2(lr,m);energies={}
                for law in LAWS:
                    s,p,pp=transform(D,law);exact=ref[field,law];Ks=L@s;raw=float(np.sum(w*(B@s)**2));matrix=float(s@Ks);refe=float(exact[:2].sum());grad=2*p*Ks;v=np.array([grad@v for _,v,_ in pro]);vref=exact[2:];vr=float(np.linalg.norm(v-vref)/max(np.linalg.norm(vref),1e-30));identity=abs(raw-matrix)/max(raw,1e-30);energies[law]=(raw,refe)
                    rows.append(dict(case=n,operator=op,field=field,law=law,energy_unit_ell_Nmm=GR*raw,continuum_unit_ell_Nmm=GR*refe,continuum_x_unit_ell_Nmm=GR*exact[0],continuum_z_unit_ell_Nmm=GR*exact[1],energy_ratio=raw/refe,energy_abs_rel=abs(raw/refe-1),weak_variation_rel=vr,identity_rel=identity,passed=bool(identity<1e-7 and raw>=0 and np.isfinite(vr))))
                    for (pn,_,_),val,rv in zip(pro,v,vref):variations.append(dict(case=n,operator=op,field=field,law=law,probe=pn,discrete_unit_ell_Nmm=GR*val,continuum_unit_ell_Nmm=GR*rv))
                    for ell in ELLS:
                        c=GR*ell**2;gd=c*grad/m;tol=1e-10*max(np.max(abs(lr)),np.max(abs(gd)),1e-30);total=lr+gd
                        sweep.append(dict(case=n,operator=op,field=field,law=law,ell_mm=ell,energy_Nmm=c*raw,continuum_Nmm=c*refe,regularization_gradient_density_rms_N_per_mm=l2(gd,m),local_gradient_density_rms_N_per_mm=local_rms,reg_to_local_rms=l2(gd,m)/max(local_rms,1e-30),negative_local_fraction=float(np.mean(lr<-tol)),negative_total_fraction=float(np.mean(total<-tol)),gradient_sign_flip_fraction=float(np.mean(((lr<-tol)&(total>tol))|((lr>tol)&(total<-tol))))))
                equiv.append(dict(case=n,operator=op,field=field,discrete_M2_to_M1=energies['M2'][0]/energies['M1'][0],continuum_M2_to_M1=energies['M2'][1]/energies['M1'][1],ell_M1_over_ell_M2_discrete=float(np.sqrt(energies['M2'][0]/energies['M1'][0])),ell_M1_over_ell_M2_continuum=float(np.sqrt(energies['M2'][1]/energies['M1'][1]))))
        print(n,'completed',flush=True)
    return rows,sweep,variations,equiv
def replay(e2,prior,ops):
    ar={r['case']:r for r in csv.DictReader(io.StringIO(prior.read('archive_energy.csv').decode()))};frames=[];summ=[]
    for n in sorted(e2.names):
        match=re.fullmatch(r'cases/(.+_(M[012])_ELL\d+_X(\d+)_Z(\d+))\.npz',n)
        if not match:continue
        name,model,nx,nz=match.groups();q,dig=e2.npz(n)
        if dig!=ar[name]['sha256']:raise ValueError('E2 case hash mismatch '+name)
        x,m,e,w=rect(int(nx),int(nz));D=q['D'];d=q['d'];ell=float(q['ell'])
        if not np.allclose(q['xy'],x,rtol=0,atol=1e-10) or not np.allclose(phase(D),d,rtol=0,atol=1e-10):raise ValueError('E2 replay mismatch '+name)
        candidates={'native':(e,w)};key=f'heldout_k11_z_{nx}x{nz}_s0'
        if key in ops:
            for op,(xx,mm,ee,ww,_,_) in ops[key].items():
                if not np.allclose(xx,x,rtol=0,atol=1e-10) or not np.allclose(mm,m,rtol=0,atol=1e-12):raise ValueError('Nonmatching replay grid '+key)
                candidates[op]=(ee,ww)
        for op,(ee,ww) in candidates.items():
            en={law:GR*np.sum(ww[None,:]*(f[:,ee[:,1]]-f[:,ee[:,0]])**2,axis=1) for law,f in [('M1',d),('M2',D)]};native_model=np.zeros(len(D)) if model=='M0' else ell**2*en[model];err=float(np.max(abs(native_model-q['grad']))) if op=='native' else None
            for i,t in enumerate(q['times']):frames.append(dict(case=name,operator=op,frame=i,time=float(t),original_model=model,original_ell_mm=ell,M1_unit_ell_Nmm=float(en['M1'][i]),M2_unit_ell_Nmm=float(en['M2'][i]),original_model_energy_Nmm=float(native_model[i]),archived_energy_Nmm=float(q['grad'][i]),max_D=float(D[i].max())))
            summ.append(dict(case=name,operator=op,frames=len(D),original_model=model,original_ell_mm=ell,native_reproduction_max_abs_Nmm=err if err is not None else '',native_pass=bool(err<1e-10) if err is not None else '',peak_M1_unit_ell_Nmm=float(en['M1'].max()),peak_M2_unit_ell_Nmm=float(en['M2'].max()),peak_original_model_energy_Nmm=float(native_model.max())))
    if len([r for r in summ if r['operator']=='native'])!=len(ar):raise ValueError('Incomplete E2 replay')
    return frames,summ
def convergence(rows):
    rr=[]
    for fam in ('k11_z','jitter','local','hole_quad'):
        for op in OPS:
            for f in FIELDS:
                for law in LAWS:
                    r=[v for v in rows if f'heldout_{fam}_' in v['case'] and v['operator']==op and v['field']==f and v['law']==law];axis=1 if fam=='k11_z' else 0;length=8 if axis else 24
                    def h(v):return length/int(re.search(r'_(\d+)x(\d+)_',v['case']).groups()[axis])
                    r.sort(key=h,reverse=True)
                    for b,c in zip(r,r[1:]):rr.append(dict(family=fam,operator=op,field=f,law=law,h_coarse=h(b),h_fine=h(c),energy_error_coarse=b['energy_abs_rel'],energy_error_fine=c['energy_abs_rel'],observed_energy_order=float(np.log(max(b['energy_abs_rel'],1e-30)/max(c['energy_abs_rel'],1e-30))/np.log(h(b)/h(c))),variation_error_coarse=b['weak_variation_rel'],variation_error_fine=c['weak_variation_rel']))
    return rr
def plots(out,rows,sweep,frames):
    names=list(dict.fromkeys(r['case'] for r in rows));fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,law in zip(axs,LAWS):
        for op in OPS:
            r=[v for v in rows if v['law']==law and v['operator']==op and v['field']=='narrow'];ax.plot(range(len(r)),[100*v['energy_abs_rel'] for v in r],'o-',label=op)
        ax.set_xticks(range(len(names)),[n.replace('heldout_','') for n in names],rotation=80,fontsize=7);ax.set(title=law+' narrow field',ylabel='Absolute continuum energy error (%)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/01_continuum_energy.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    for ax,(law,f) in zip(axs.ravel(),[(l,f) for l in LAWS for f in ('broad','narrow')]):
        for op in OPS:
            r=sorted([v for v in rows if 'heldout_k11_z_' in v['case'] and v['operator']==op and v['field']==f and v['law']==law],key=lambda v:int(re.search(r'x(\d+)_',v['case'])[1]));ax.loglog([8/int(re.search(r'x(\d+)_',v['case'])[1]) for v in r],[max(v['energy_abs_rel'],1e-15) for v in r],'o-',label=op)
        ax.set(title=law+' '+f,xlabel='Transverse spacing (mm)',ylabel='Absolute energy relative error');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'plots/02_directional_convergence.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4));n=next(n for n in names if n.startswith('heldout_k11_z'))
    for law in LAWS:
        r=[v for v in sweep if v['case']==n and v['operator']=='CA' and v['field']=='narrow' and v['law']==law];axs[0].loglog([v['ell_mm'] for v in r],[v['energy_Nmm'] for v in r],'o-',label=law);axs[1].loglog([v['ell_mm'] for v in r],[v['reg_to_local_rms'] for v in r],'o-',label=law)
    for ax,lab in zip(axs,['Energy (N mm)','Spatial/local gradient RMS ratio']):ax.set(xlabel='Length scale (mm)',ylabel=lab);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/03_length_scale.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for op in OPS:
        r=[v for v in rows if v['operator']==op];ax.scatter([100*v['energy_abs_rel'] for v in r],[100*v['weak_variation_rel'] for v in r],s=12,alpha=.6,label=op)
    ax.set(xlabel='Absolute energy error (%)',ylabel='Weak variation relative error (%)');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'plots/04_weak_variation.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4));n=next(v['case'] for v in frames if v['operator']=='native' and v['original_model']=='M2');r=[v for v in frames if v['case']==n and v['operator']=='native'];axs[0].plot([v['time'] for v in r],[v['M1_unit_ell_Nmm'] for v in r],label='M1');axs[1].plot([v['time'] for v in r],[v['M2_unit_ell_Nmm'] for v in r],label='M2')
    for ax in axs:ax.set(xlabel='Archived time',ylabel='Energy at ell=1 mm (N mm)',title=n);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/05_archive_replay.png',dpi=150);plt.close(fig)
def main():
    p=argparse.ArgumentParser()
    for k in ('previous','ec01cc','ec01a','ec01ca','ec01cb','e2','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--study',choices=['check','pilot','standard'],required=True);a=p.parse_args();prior=Source(a.previous,'EC02A1_summary.json')
    if prior.summary['study']!='standard' or not prior.summary['EC02A1_pass']:raise ValueError('Require successful EC02A1 standard')
    srcs={k:Source(getattr(a,k.lower()),k+'_summary.json') for k in ('EC01CC','EC01A','EC01CA','EC01CB')};e2=Source(a.e2,'E2_summary.json');lock=json.loads(prior.read('source_hashes.json'));sources={k:s.hash for k,s in srcs.items()};sources['E2']=e2.hash;sources['energy_module']=sha(Path(__file__).with_name('ec_fracture_energy.py').read_bytes());sources['audit_script']=sha(Path(__file__).with_name('EC02A1_variational_audit.py').read_bytes())
    if any(lock[k]!=v for k,v in sources.items()):raise ValueError('EC02A1 source hash mismatch')
    out=a.out
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);names,actual=specs(a.study);ops,prov=load_ops(prior,srcs,names+actual);refs={};qrows=[]
    for hole in sorted(set('hole' in n for n in ops)):
        refs[hole],q=reference(hole);qrows+=q
    table(out/'continuum_reference.csv',qrows)
    if not all(r['passed'] for r in qrows):raise ValueError('Continuum quadrature convergence gate failed')
    rows,sweep,variations,equiv=audit_fields(ops,refs);frames,rep=replay(e2,prior,ops);conv=convergence(rows)
    for fn,r in [('energy_metrics.csv',rows),('length_scale.csv',sweep),('weak_variations.csv',variations),('equivalent_length.csv',equiv),('replay_frames.csv',frames),('replay_summary.csv',rep),('operator_sources.csv',prov)]:table(out/fn,r)
    if conv:table(out/'convergence.csv',conv)
    plots(out,rows,sweep,frames);dump(out/'source_hashes.json',dict(sources,EC02A1=prior.hash,EC02A2_script=sha(Path(__file__).read_bytes())))
    native=[r for r in rep if r['operator']=='native'];summary=dict(stage='EC02A2',study=a.study,geometries=len(ops),operators=len(prov),energy_records=len(rows),energy_identity_pass_count=sum(r['passed'] for r in rows),quadrature_records=len(qrows),quadrature_pass_count=sum(r['passed'] for r in qrows),max_quadrature_rel=max(max(r['quadrature_energy_rel'],r['quadrature_variation_rel']) for r in qrows),length_scale_records=len(sweep),weak_variation_records=len(variations),native_replay_cases=len(native),native_replay_frames=sum(r['frames'] for r in native),native_replay_pass_count=sum(r['native_pass'] for r in native),matched_replay_cases=len(set(r['case'] for r in rep if r['operator']!='native')),matched_replay_operator_records=len(rep)-len(native),EC02A2_pass=bool(all(r['passed'] for r in rows+qrows) and all(r['native_pass'] for r in native)),physical_validation=False,fracture_energy_certified=False,damage_evolution_solved=False,notes=['High-order quadrature on exact rectangle minus circle; comparison against fixed fields only. Weak variations use physical damage perturbations and gradient integral; not pointwise Laplacians. Sign diagnostics use prescribed separation/frozen mode, not KKT activation. Equal-energy ell ratios depend on state; not a calibration. E2 histories never interpolated; alternate operators only on exactly matched grids.'])
    dump(out/'EC02A2_summary.json',summary)
    with zipfile.ZipFile(out/'EC02A2_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if summary['EC02A2_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
