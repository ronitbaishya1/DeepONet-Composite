#!/usr/bin/env python3
"""Controlled constitutive comparison; prescribed histories only, not coupled FE.
M0 local, M1 original phase gradient, M2 candidate physical-damage gradient.
N-mm-MPa. No changes to upstream inputs or kernel. No training or calibration.
"""
import argparse, csv, hashlib, importlib.util, io, json, time, zipfile
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K=162150.; ST=np.array([20.,8.,8.]); GI=.3; GII=.8; ETA=1.6

def cal(beta):
    y=.5/((1-beta)*K/ST[0]**2+beta*K/ST[1]**2)
    G=GI+(GII-GI)*beta**ETA
    return y,G,1-y/G
YR,GR,CR=cal(.5); A=GR/YR

def phase(D):
    q=D/(A-(A-1)*D)
    return q/(1+np.sqrt(np.maximum(0.,1-q)))

def mapping(v):
    d=v/A; q=d*(2-d); den=1+(A-1)*q
    return A*q/den, 2*(1-d)/den**2

def mesh(nx,nz):
    dx,dz=24/nx,8/nz; x=(np.arange(nx)+.5)*dx; z=(np.arange(nz)+.5)*dz
    xx,zz=np.meshgrid(x,z); ids=np.arange(nx*nz).reshape(nz,nx)
    ex=np.c_[ids[:,:-1].ravel(),ids[:,1:].ravel()]; ez=np.c_[ids[:-1].ravel(),ids[1:].ravel()]
    e=np.vstack((ex,ez)); w=np.r_[np.full(len(ex),dz/dx),np.full(len(ez),dx/dz)]
    B=sparse.coo_matrix((np.tile([-1.,1.],len(e)),(np.repeat(np.arange(len(e)),2),e.ravel())),shape=(len(e),nx*nz)).tocsr()
    return dict(nx=nx,nz=nz,x=x,z=z,xy=np.c_[xx.ravel(),zz.ravel()],area=dx*dz,B=B,w=w,L=(B.T@sparse.diags(w)@B).tocsr())

def kin(delta):
    b=K*delta.copy(); b[...,0]=np.maximum(b[...,0],0)
    Y=np.sum(b*b,axis=-1)/(2*K); Q=np.sum((b/ST)**2,axis=-1)
    beta=np.divide(np.sum(b[...,1:]**2,axis=-1),2*K*Y,out=np.zeros_like(Y),where=Y>0)
    return Q,Y,np.clip(beta,0,1),b

def rmse(x,y): return float(np.sqrt(np.mean((x-y)**2)))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def writecsv(p,rows):
    if not rows: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def read_archive(path):
    if path.is_dir():
        root=path if (path/'04C9E1B_summary.json').is_file() else path/'PF_CZM_04C9E1B'
        return lambda name:(root/name).read_bytes(),None
    z=zipfile.ZipFile(path)
    names=[s for s in z.namelist() if s.endswith('/04C9E1B_summary.json') and not s.startswith('__MACOSX/')]
    if '04C9E1B_summary.json' in z.namelist(): names.append('04C9E1B_summary.json')
    if len(names)!=1: raise ValueError('Cannot identify unique E1B summary')
    prefix=names[0].rsplit('/',1)[0]+'/' if '/' in names[0] else ''
    return lambda name:z.read(prefix+name),z

def archive_audit(path):
    read,z=read_archive(path)
    try:
        doc=json.loads(read('04C9E1B_summary.json')); rows=[]; cached={}
        if not doc['all_checks_pass'] or not np.isclose(doc['A'],A,rtol=1e-12): raise ValueError('E1B audit/scaling mismatch')
        for c in doc['cases']:
            name=c['case']; m=mesh(c['nx'],c['nz'])
            with np.load(io.BytesIO(read('cases/'+name+'.npz')),allow_pickle=False) as a:
                d=a['d']; D=a['D']; ell=float(a['ell']); assert d.shape==D.shape==(c['states'],c['nx']*c['nz'])
                recovered=mapping(A*d)[0]; inv=phase(D)
                # Discrete energy equality, exactly rather than continuum chain-rule approximation.
                e0=GR*ell**2*np.sum(m['w']*(m['B']@d.T).T**2,axis=1)
                e1=GR*ell**2*np.sum(m['w']*(m['B']@inv.T).T**2,axis=1)
                e2=GR*ell**2*np.sum(m['w']*(m['B']@D.T).T**2,axis=1)
                rows.append(dict(case=name,kind=c['kind'],ell_mm=ell,nx=c['nx'],nz=c['nz'],mapping_max_abs=float(np.max(abs(recovered-D))),inverse_max_abs=float(np.max(abs(inv-d))),stored_gradient_max_abs_Nmm=float(np.max(abs(e0-a['grad']))),transformed_gradient_max_abs_Nmm=float(np.max(abs(e1-e0))),original_final_gradient_Nmm=float(e0[-1]),candidate_on_OLD_state_final_gradient_Nmm=float(e2[-1]),candidate_to_original_final_ratio=float(e2[-1]/e0[-1]) if e0[-1]>0 else None,passed=bool(np.max(abs(recovered-D))<1e-10 and np.max(abs(inv-d))<1e-10 and np.max(abs(e0-a['grad']))<1e-10 and np.max(abs(e1-e0))<1e-10)))
                if name=='FE_ELL_100_X144_Z16': cached[name]=D.copy()
        if len(rows)!=18 or not all(r['passed'] for r in rows): raise RuntimeError('Archived E1B energy verification failed')
        return doc,rows,cached
    finally:
        if z: z.close()

def point_checks():
    rows=[]; curves=[]
    for beta in [0.,.25,.5,.75,1.]:
        y,G,c=cal(beta); delta0=np.sqrt(2*y/K); deltaf=delta0/(1-c)
        u=np.unique(np.r_[np.linspace(0,delta0,501),np.linspace(delta0,deltaf,10001)])
        D=np.clip((1-delta0/np.maximum(u,1e-300))/c,0,1)
        traction=(1-D)*K*u; work=float(trapezoid(traction,u)); diss=y*D/(1-c*D)
        # unloading from a fixed active state and reloading below old maximum
        ustar=delta0/(1-c*.5); path=np.r_[np.linspace(0,ustar,200),np.linspace(ustar,0,100),np.linspace(0,ustar,100)]
        hist=np.maximum.accumulate(np.clip((1-delta0/np.maximum(path,1e-300))/c,0,1))
        Q0=float(np.sum((K*delta0*np.array([np.sqrt(1-beta),np.sqrt(beta),0])/ST)**2))
        row=dict(beta=beta,Y0_N_per_mm=float(y),Gc_N_per_mm=float(G),delta0_mm=float(delta0),deltaf_mm=float(deltaf),peak_traction_MPa=float(K*delta0),Q_at_initiation=Q0,work_N_per_mm=work,dissipation_N_per_mm=float(diss[-1]),work_relative_error=abs(work-G)/G,dissipation_relative_error=float(abs(diss[-1]-G)/G),unload_reload_damage_drift=float(np.max(abs(hist[199:]-.5))))
        row['passed']=bool(max(abs(Q0-1),row['work_relative_error'],row['dissipation_relative_error'],row['unload_reload_damage_drift'])<1e-8); rows.append(row); curves.append((beta,u,traction))
    if not all(r['passed'] for r in rows): raise RuntimeError('Material point checks failed')
    return rows,curves

def manufactured(m,frames=49):
    # Smooth localized pure shear: loading, unloading, reloading above prior maximum.
    x,z=m['xy'].T; spatial=.28+.72*np.exp(-((x-12)/2.)**2-((z-4)/1.)**2)
    t=np.linspace(0,.054,frames); ramp=np.interp(t/t[-1],[0,.4,.65,1],[0,2,0.3,3])
    delta=np.zeros((len(t),len(x),1,3)); delta[:,:,0,1]=(ST[1]/K)*ramp[:,None]*spatial[None,:]
    return t,delta

def solve(m,t,delta,model,ell):
    Q,Y,beta,b=kin(delta); y,G,c=cal(beta); L=m['L']; area=m['area']; weights=area/delta.shape[2]; scale=area*YR
    n=len(m['xy']); Dold=np.zeros(n); old=np.zeros(n); told=np.zeros_like(delta[0]); cumulative=work=0.; records={k:[] for k in ('D','d','grad','diss','stored','work','res','ratio','inc')}; start=time.perf_counter()
    for k in range(len(t)):
        yy=Y[k]; yr=y[k]; cc=c[k]; den0=1-cc*Dold[:,None]
        # M1 uses v=A*d, M2 uses D directly. M0 uses exact local bisection.
        def valjac(z):
            D,dp=mapping(z) if model=='M1' else (z,np.ones_like(z))
            den=1-cc*D[:,None]; dd=z-old; diff=D-Dold
            coef=GR*ell**2/(A*A) if model=='M1' else GR*ell**2
            val=weights*np.sum(yr*diff[:,None]/(den*den0)-yy*diff[:,None])+coef*(dd@(L@dd)+2*dd@(L@old))
            grad=dp*weights*np.sum(yr/den**2-yy,axis=1)+2*coef*(L@z)
            return val/scale,grad/scale
        upper=A if model=='M1' else 1.
        if model=='M0' or ell==0:
            lo=Dold.copy(); hi=np.ones(n)
            for _ in range(55):
                mid=(lo+hi)/2; r=np.mean(yr/(1-cc*mid[:,None])**2-yy,axis=1); lo=np.where(r<0,mid,lo); hi=np.where(r>=0,mid,hi)
            D=(lo+hi)/2; z=A*phase(D) if model=='M1' else D
        else:
            z=old.copy(); _,g=valjac(z)
            if np.min(g)<-1e-10:
                opt=minimize(valjac,z,jac=True,method='L-BFGS-B',bounds=list(zip(old,np.full(n,upper))),options=dict(maxiter=2500,gtol=1e-10,ftol=1e-15,maxls=60,maxcor=30))
                z=opt.x
        z=np.clip(z,old,upper); D,dp=mapping(z) if model=='M1' else (z,np.ones(n)); d=phase(D)
        _,g=valjac(z); res=float(np.max(abs(z-np.clip(z-g,old,upper))))
        # M2 is convex at fixed prescribed history. Polish active-set Newton if L-BFGS stalls.
        if model=='M2' and res>3e-6:
            from scipy.sparse.linalg import spsolve
            coef=GR*ell**2
            for _ in range(30):
                f,g=valjac(z); free=((z>old+1e-12)|(g<0))&((z<1-1e-12)|(g>0)); ii=np.flatnonzero(free)
                if not len(ii): break
                den=1-cc*z[:,None]; diag=weights*np.sum(2*yr*cc/den**3,axis=1)/scale
                H=sparse.diags(diag)+2*coef/scale*L; step=np.zeros(n); step[ii]=spsolve(H.tocsr()[ii][:,ii],-g[ii])
                for ls in range(25):
                    zz=np.clip(z+(.5**ls)*step,old,1); ff,_=valjac(zz)
                    if ff<=f+1e-14: z=zz; break
                _,g=valjac(z); res=float(np.max(abs(z-np.clip(z-g,old,1))))
                if res<1e-7: break
            D=z.copy(); d=phase(D); dp=np.ones(n)
        if res>3e-6: raise RuntimeError(f'{model} ell={ell}: projected residual {res:g}, frame {k}')
        den=1-cc*D[:,None]; inc=float(weights*np.sum(yr*(D-Dold)[:,None]/(den*den0))); cumulative+=inc
        field=d if model=='M1' else D; kg=0 if model=='M0' else GR*ell**2
        grad=float(kg*(field@(L@field)))
        reg=2*kg*(L@field)/A if model=='M1' else 2*kg*(L@field)
        drive=weights*dp*np.sum(yy,axis=1)
        ratio=float(np.linalg.norm(reg)/max(np.linalg.norm(drive),1e-30))
        traction=(1-D[:,None,None])*b[k]; traction[...,0]+=K*np.minimum(delta[k,...,0],0)
        stored=float(weights*np.sum((1-D[:,None])*yy+.5*K*np.minimum(delta[k,...,0],0)**2))
        if k: work+=float(weights*np.sum(.5*(traction+told)*(delta[k]-delta[k-1])))
        for key,value in dict(D=D.copy(),d=d.copy(),grad=grad,diss=cumulative,stored=stored,work=work,res=res,ratio=ratio,inc=inc).items(): records[key].append(value)
        Dold=D.copy(); old=z.copy(); told=traction
    out={k:np.asarray(v) for k,v in records.items()}; out.update(Q=Q.max(axis=2),times=t,runtime=time.perf_counter()-start)
    return out

def summary(name,kind,model,ell,m,r):
    D=r['D']; t=r['times']; err=r['work']-r['stored']-r['diss']-r['grad']; g=r['grad'][-1]; diss=r['diss'][-1]; active=np.flatnonzero(D.max(axis=1)>1e-4)
    row=dict(case=name,kind=kind,model=model,ell_mm=ell,nx=m['nx'],nz=m['nz'],frames=len(t),max_D=float(D.max()),final_mean_D=float(D[-1].mean()),final_area_D_gt_01_mm2=float(m['area']*np.sum(D[-1]>.1)),final_area_D_gt_05_mm2=float(m['area']*np.sum(D[-1]>.5)),onset_ms=float(t[active[0]]*1000) if len(active) else None,final_diss_Nmm=float(diss),final_grad_Nmm=float(g),grad_to_diss=float(g/max(diss,1e-30)),peak_regularization_to_drive=float(r['ratio'].max()),energy_error_pct=float(100*np.max(abs(err))/max(np.max(abs(r['work'])),1e-30)),max_projected_residual=float(r['res'].max()),min_D_increment=float(np.diff(D,axis=0).min()),min_diss_increment=float(np.diff(r['diss']).min()),runtime_s=float(r['runtime']))
    row['numerical_pass']=bool(row['max_projected_residual']<3e-6 and row['min_D_increment']>=-1e-10 and row['min_diss_increment']>=-1e-10 and row['energy_error_pct']<1.)
    return row

def length_rows():
    rows=[]
    for beta in [0.,.5,1.]:
        y,G,c=cal(beta)
        for D in [0.,.1,.3,.5,.8,.95,.99]:
            Rprime=2*y*c/(1-c*D)**3; d=phase(D); dp=mapping(A*d)[1]*A; dprime=1/dp
            for ell in [.25,1.]:
                rows.append(dict(beta=beta,D=D,ell_mm=ell,Rprime_N_per_mm=float(Rprime),dd_dD=float(dprime),original_linearized_length_mm=float(np.sqrt(2*GR*ell**2/Rprime)*dprime),candidate_linearized_length_mm=float(np.sqrt(2*GR*ell**2/Rprime))))
    return rows

def tangent_checks():
    # Small-signal active-state comparison: exact graph tangent eigenmode, no inequality active.
    rows=[]
    for nx in (48,96,192):
        m=mesh(nx,16); x=m['xy'][:,0]; mode=np.cos(2*np.pi*x/24); area=m['area']; eig=4*np.sin(np.pi/nx)**2/(24/nx)**2
        D0=.35; y,G,c=cal(1.); rp=2*y*c/(1-c*D0)**3; dprime=1/(A*mapping(A*phase(D0))[1]); eps=rp*1e-4
        for model,coef in [('M1',GR*dprime**2),('M2',GR)]:
            from scipy.sparse.linalg import spsolve
            H=area*rp*sparse.eye(len(x),format='csr')+2*coef*m['L']; u=spsolve(H,area*eps*mode)
            measured=float(np.dot(u,mode)/np.dot(mode,mode)/(eps/rp)); expected=float(rp/(rp+2*coef*eig)); continuum=float(rp/(rp+2*coef*(2*np.pi/24)**2))
            rows.append(dict(nx=nx,nz=16,model=model,ell_mm=1.,D0=D0,discrete_attenuation=measured,analytic_discrete=expected,analytic_continuum=continuum,abs_error=abs(measured-expected),passed=bool(abs(measured-expected)<1e-9)))
    if not all(r['passed'] for r in rows): raise RuntimeError('Tangent graph check failed')
    return rows

def plots(out,ar,points,curves,length,tangent,runs,rows):
    p=out/'plots'; p.mkdir()
    def save(fig,n): fig.tight_layout();fig.savefig(p/n,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4)); xx=np.linspace(0,.003,500); ax[0].plot(xx,mapping(A*xx)[0]); ax[0].set(xlabel='Phase d',ylabel='Damage D',title='Original damage mapping')
    r=[v for v in ar if v['ell_mm']==1]; ids=np.arange(len(r)); ax[1].bar(ids,[v['candidate_to_original_final_ratio'] for v in r]);ax[1].set(yscale='log',title='Candidate/original energy on OLD fields',ylabel='Ratio (not a new solution)',xticks=ids,xticklabels=[v['case'].replace('_ELL_100','') for v in r]);ax[1].tick_params(axis='x',rotation=60);save(fig,'01_archived_energy_mapping.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for b,u,tr in curves: ax[0].plot(u,tr,label=f'beta={b:g}')
    ax[0].set(xlabel='Separation (mm)',ylabel='Effective traction (MPa)',title='Proportional loading');ax[0].legend();ax[1].plot([v['beta'] for v in points],[v['Gc_N_per_mm'] for v in points],'o-',label='BK target');ax[1].plot([v['beta'] for v in points],[v['work_N_per_mm'] for v in points],'x',label='Integrated traction');ax[1].set(xlabel='Mode mix beta',ylabel='Energy (N/mm)');ax[1].legend();save(fig,'02_local_fracture_law.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for beta in [0.,.5,1.]:
        rr=[v for v in length if v['beta']==beta and v['ell_mm']==1.];
        for key,ls in [('original_linearized_length_mm','--'),('candidate_linearized_length_mm','-')]: ax[0].plot([v['D'] for v in rr],[v[key] for v in rr],ls,label=f'{key.split("_")[0]} beta={beta:g}')
    ax[0].set(yscale='log',xlabel='Damage D',ylabel='Tangent smoothing length (mm)');ax[0].legend(fontsize=7)
    for model in ['M1','M2']:
        rr=[v for v in tangent if v['model']==model];ax[1].plot([v['nx'] for v in rr],[v['discrete_attenuation'] for v in rr],'o-',label=model);ax[1].axhline(rr[-1]['analytic_continuum'],ls='--',alpha=.5)
    ax[1].set(xlabel='Longitudinal cells',ylabel='Amplitude / local amplitude',title='Linearized graph tangent check');ax[1].legend();save(fig,'03_effective_length_and_tangent.png')
    for kind in sorted(set(v['kind'] for v in rows)):
        selected=[v for v in rows if v['kind']==kind]; grid=max(((v['nx'],v['nz']) for v in selected),key=lambda g:g[0]*g[1]); selected=[v for v in selected if (v['nx'],v['nz'])==grid and (v['model']=='M0' or v['ell_mm']==1.)];
        fig,ax=plt.subplots(2,len(selected),figsize=(4*len(selected),6),squeeze=False)
        for j,s in enumerate(selected):
            m,r=runs[s['case']]; a=ax[0,j]; im=a.imshow(r['D'][-1].reshape(m['nz'],m['nx']),origin='lower',extent=[0,24,0,8],vmin=0,vmax=1,aspect='auto');a.set(title=s['model']+' final D',xlabel='x (mm)',ylabel='z (mm)');fig.colorbar(im,ax=a);a=ax[1,j];a.plot(m['x'],r['D'][-1].reshape(m['nz'],m['nx'])[m['nz']//2]);a.set(xlabel='x (mm)',ylabel='Mid-width damage',ylim=(0,1))
        save(fig,'04_'+kind+'_damage_maps.png')
        fig,ax=plt.subplots(2,2,figsize=(11,7));
        for s in selected:
            _,r=runs[s['case']]; t=r['times']*1000; label=s['model'];ax[0,0].plot(t,r['D'].max(axis=1),label=label);ax[0,1].plot(t,r['diss'],label=label);ax[1,0].plot(t,r['grad'],label=label);ax[1,1].plot(t,r['work']-r['stored']-r['diss']-r['grad'],label=label)
        for a,yl in zip(ax.flat,['Max D','Dissipation (N mm)','Gradient energy (N mm)','Energy balance error (N mm)']):a.set(xlabel='Time (ms)',ylabel=yl);a.legend();a.grid(alpha=.2)
        save(fig,'05_'+kind+'_histories.png')
    if not rows: return
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for model in ['M0','M1','M2']:
        rr=sorted([r for r in rows if r['kind']=='SYN' and r['model']==model and (r['ell_mm']==1 or model=='M0')],key=lambda r:r['nx']);ax[0].plot([r['nx']*r['nz'] for r in rr],[r['final_area_D_gt_01_mm2'] for r in rr],'o-',label=model);ax[1].plot([r['nx']*r['nz'] for r in rr],[r['final_diss_Nmm'] for r in rr],'o-',label=model)
    for a,yl in zip(ax,['Area D>0.1 (mm²)','Final dissipation (N mm)']):a.set(xlabel='Cells',ylabel=yl);a.legend()
    save(fig,'06_synthetic_grid_study.png')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--e1b',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],default='pilot');p.add_argument('--audit',type=Path);p.add_argument('--kernel',type=Path,default=Path(__file__).with_name('PF_CZM_04B_surface.py'));a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise RuntimeError('Protected nonempty output: '+str(a.out))
    doc,ar,cache=archive_audit(a.e1b); points,curves=point_checks(); lengths=length_rows(); tangent=tangent_checks();print('E1B archive, local constitutive law, tangent checks PASS',flush=True)
    source=None
    if a.audit:
        if sha(a.kernel)!=doc['kernel_sha256']: raise RuntimeError('Local 04B kernel hash differs from E1B: do not proceed until provenance is resolved')
        spec=importlib.util.spec_from_file_location('kernel04b',a.kernel);k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
        m0,t0,de0,_,_,source=k.source(a.audit)
        if source['sha256']!=doc['source']['sha256']: raise RuntimeError('04A source hash differs from E1B')
        print('04A input and 04B kernel SHA256 verified',flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    writecsv(a.out/'E2A_archive_energy.csv',ar);writecsv(a.out/'E2B_effective_length.csv',lengths);writecsv(a.out/'E2C_constitutive.csv',points);writecsv(a.out/'E2B_tangent_check.csv',tangent)
    rows=[]; runs={}; comparisons=[]; reproduction=None
    if a.study!='check':
        (a.out/'cases').mkdir(); grids=[(36,12),(72,24)] if a.study=='pilot' else [(48,16),(96,32),(144,48)]
        work=[]
        for nx,nz in grids:
            m=mesh(nx,nz);t,de=manufactured(m,49 if a.study=='pilot' else 109);work.append(('SYN',m,t,de))
        if source:
            mm,dd=k.resample(m0,de0,144,16);work.append(('FE',mesh(144,16),t0,dd))
            if a.study=='standard':
                mm,dd=k.resample(m0,de0,288,16);work.append(('FE',mesh(288,16),t0,dd))
        for kind,m,t,de in work:
            group={}
            for model,ell in [('M0',0.),('M1',.25),('M1',1.),('M2',.25),('M2',1.)]:
                name=f'{kind}_{model}_ELL{int(ell*100):03d}_X{m["nx"]}_Z{m["nz"]}';r=solve(m,t,de,model,ell);s=summary(name,kind,model,ell,m,r);rows.append(s);runs[name]=(m,r);group[(model,ell)]=r
                np.savez_compressed(a.out/'cases'/(name+'.npz'),**r,xy=m['xy'],A=A,Gref=GR,ell=ell);print(name,'max D',s['max_D'],'KKT',s['max_projected_residual'],'energy %',s['energy_error_pct'],'PASS',s['numerical_pass'],flush=True)
                if kind=='FE' and (m['nx'],m['nz'])==(144,16) and model=='M1' and ell==1.:
                    ref=cache['FE_ELL_100_X144_Z16']; reproduction=dict(max_abs=float(np.max(abs(ref-r['D']))),rmse=rmse(ref,r['D']));reproduction['passed']=reproduction['max_abs']<2e-5
            for model,ell in list(group)[1:]:
                r=group[(model,ell)];base=group[('M0',0.)]; comparisons.append(dict(kind=kind,nx=m['nx'],nz=m['nz'],model=model,ell_mm=ell,damage_RMSE_vs_local=rmse(r['D'],base['D']),max_abs_vs_local=float(np.max(abs(r['D']-base['D']))),final_damage_RMSE_vs_local=rmse(r['D'][-1],base['D'][-1])))
        writecsv(a.out/'E2D_cases.csv',rows);writecsv(a.out/'E2D_comparisons.csv',comparisons)
        final_fields={}
        for name,(m,r) in runs.items():
            final_fields[name+'__D']=r['D'][-1];final_fields[name+'__d']=r['d'][-1];final_fields[name+'__xz_mm']=m['xy']
        np.savez_compressed(a.out/'E2D_final_fields.npz',**final_fields)
    # Check mode still generates plots for A/B/C.
    plots(a.out,ar,points,curves,lengths,tangent,runs,rows)
    info=dict(stage='PF-CZM-04C9E2',study=a.study,A=float(A),Gref=float(GR),source=source,archive_source=doc['source'],script_sha256=sha(__file__),kernel_sha256=doc['kernel_sha256'],E1B_cases=len(ar),point_checks_pass=True,tangent_checks_pass=True,case_count=len(rows),case_numerical_pass=all(r['numerical_pass'] for r in rows) if rows else None,archived_FE_reproduction=reproduction,physical_validation=False,model_selected=False,fully_coupled_FE=False,scope='M2 is a candidate new gradient energy; manufactured and prescribed intact histories only; not independent fracture validation; no automatic selection or neural training')
    dump(a.out/'E2_summary.json',info)
    with zipfile.ZipFile(a.out/'PF_CZM_04C9E2_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.rglob('*')):
            if f.is_file() and (f.suffix not in ('.zip','.npz') or f.name=='E2D_final_fields.npz'):z.write(f,f.relative_to(a.out))
    print(json.dumps(info,indent=2));
    if rows and not info['case_numerical_pass']: raise SystemExit('One or more numerical gates failed; inspect saved results')
    if reproduction and not reproduction['passed']: raise SystemExit('E1B reproduction gate failed; inspect saved results')
if __name__=='__main__':main()
