#!/usr/bin/env python3
"""EC02A4: prescribed separation, spatial convergence and static directional refinement.
No physical calibration, moving mesh transfer, or coupled equilibrium.
"""
import argparse,csv,io,json,time,zipfile,traceback
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ec_fracture_energy import GR,K0,cal,graph,rect,Potential
from EC02A1_variational_audit import Source,sha,dump,table
from EC02A2_continuum_energy import load_ops
from EC02A3_damage_evolution import solve,analytic,CAP,KTOL,ACTIVE,PATHS
from ec_moment_core import support,moments
from EC01CA_positive_metric import fit_positive

CENTERS={'original':(9.3,5.1),'shift_z':(9.3,5.35),'shift_xz':(10.05,4.75)}
MODELS=[('M0',0.),('M1_D',1.),('M2',.001),('M2',.0025),('M2',.01),('M2',.025),('M2',.05),('M2',.25)]
OPS=('legacy','CA','guarded_full'); NLEG=8
# thresholds are numerical reference agreement criteria, not material tolerances
REF_RMS=.02; REF_PEAK=.02; REF_AREA=.10; REF_SPREAD=.05

def pack(x,m,e,w):
    B,K=graph(x,m,e,w);return x,m,e,w,B,K

def uniform(nx,nz):return pack(*rect(nx,nz))

def tensor(xb,zb):
    dx=np.diff(xb);dz=np.diff(zb);nx=len(dx);nz=len(dz);xs=(xb[:-1]+xb[1:])/2;zs=(zb[:-1]+zb[1:])/2
    X,Z=np.meshgrid(xs,zs);i=np.arange(nx*nz).reshape(nz,nx)
    ex=np.c_[i[:,:-1].ravel(),i[:,1:].ravel()];ez=np.c_[i[:-1].ravel(),i[1:].ravel()]
    return pack(np.c_[X.ravel(),Z.ravel()],np.outer(dz,dx).ravel(),np.vstack((ex,ez)),np.r_[ (dz[:,None]/np.diff(xs)[None,:]).ravel(),(dx[None,:]/np.diff(zs)[:,None]).ravel()])

def fit_ca(op,h,maxiter):
    x,m,e0,w0,B,K=op;I=np.all((x>=h-1e-9)&(x<=np.array([24.,8.])-h+1e-9),axis=1);old=dict(zip(map(tuple,e0),w0));attempt=[]
    for rad in (2.8,3.4):
        try:
            e,phi=support(x,h,rad);ref=np.array([old.get(tuple(k),0.) for k in e]);A,b=moments(x,e,m,I,h);w,d=fit_positive(A,b,phi,ref,maxiter)
            bb=b.reshape(-1,5);mr=float(np.max(abs((A@w-b).reshape(-1,5))/np.maximum(np.max(abs(bb),axis=1),1e-30)[:,None]));P=pack(x,m,e,w)
            ee=e[w>1e-10*max(w.max(),1e-30)];from scipy import sparse
            adj=sparse.coo_matrix((np.ones(len(ee)),(ee[:,0],ee[:,1])),shape=(len(x),len(x)))
            nc=int(connected_components(adj,directed=False,return_labels=False));ok=bool(d['solver_success'] and mr<1e-7 and nc==1 and all(d[k]<1e-6 for k in ('stationarity_rel','dual_sign_rel','complementarity_rel')))
            attempt.append(dict(radius=rad,moment_residual=mr,components=nc,accepted=ok,**d))
            if ok:return P,attempt
        except Exception as ex:attempt.append(dict(radius=rad,accepted=False,error=repr(ex)))
    return None,attempt

def loading(x,center):
    X,Z=x.T;cx,cz=CENTERS[center];return .15+.85*np.exp(-.5*((X-cx)/.65)**2-.5*((Z-cz)/.35)**2)

def stats(D,x,m):
    md=m@D;mu=(m*D)@x/max(md,1e-30);sig=np.sqrt(np.maximum(0,(m*D)@((x-mu)**2)/max(md,1e-30)))
    return dict(peak=float(D.max()),mean=float(md/m.sum()),area01=float(m[D>=.1].sum()),area05=float(m[D>=.5].sum()),spread_x=float(sig[0]),spread_z=float(sig[1]))

def trajectory(op,model,ell,center):
    x,m,e,w,B,K=op;sp=loading(x,center);amp=np.array(PATHS['narrow'][0]);t=np.linspace(0,len(amp)-1,(len(amp)-1)*NLEG+1);a=np.interp(t,np.arange(len(amp)),amp);y,_,_=cal(.35);old=np.zeros(len(x));states=[old.copy()];steps=[];clock=time.perf_counter()
    for i in range(1,len(t)):
        mag=a[i]*sp*np.sqrt(2*y/K0);delta=np.zeros((len(x),1,3));delta[:,0,0]=mag*np.sqrt(.65);delta[:,0,1]=mag*np.sqrt(.35);p=Potential(m,K,old,delta,model,ell);D,r=solve(p,model);inc=D-old;sub=a[i]<max(a[:i])-1e-12
        cross=0.;crosspass=True
        if model=='M0':
            num,nr=solve(p,model,True);cross=float(abs(num-D).max());crosspass=bool(nr['solver_pass'] and cross<=2e-6)
        steps.append(dict(step=i,time=float(t[i]),load=float(a[i]),subpeak=bool(sub),max_inc=float(inc.max()),min_inc=float(inc.min()),M0_crosscheck=cross,passed=bool(r['solver_pass'] and crosspass and (not sub or inc.max()<=ACTIVE)),**r));states.append(D.copy());old=D
    return np.array(states),t,a,steps,time.perf_counter()-clock

def reconstruct(x,Ds,q):
    xs=np.unique(x[:,0]);zs=np.unique(x[:,1]);n=len(x)
    if len(xs)*len(zs)==n:
        order=np.lexsort((x[:,0],x[:,1]));v=Ds[:,order].reshape(len(Ds),len(zs),len(xs)).transpose(1,2,0);qq=np.c_[np.clip(q[:,1],zs[0],zs[-1]),np.clip(q[:,0],xs[0],xs[-1])];out=RegularGridInterpolator((zs,xs),v)(qq).T;outside=np.any(qq!=q[:,::-1],axis=1)
    else:
        val=LinearNDInterpolator(x,Ds.T)(q);outside=~np.isfinite(val).all(axis=1)
        if outside.any():val[outside]=NearestNDInterpolator(x,Ds.T)(q[outside])
        out=val.T
    return out,float(outside.mean())

def diff(a,b,q,m):
    d=a-b;den=np.sqrt(np.sum(b*b*m,axis=1));rms=np.sqrt(np.sum(d*d*m,axis=1));rel=rms/np.maximum(den,1e-14);s=stats(a[-1],q,m);r=stats(b[-1],q,m)
    def relative(k):return abs(s[k]-r[k])/max(abs(r[k]),1e-12)
    return dict(final_rel_l2=float(rel[-1]),max_knot_rel_l2=float(rel.max()),final_abs_rms=float(rms[-1]/np.sqrt(m.sum())),max_abs=float(abs(d).max()),peak_abs=abs(s['peak']-r['peak']),area01_rel=relative('area01'),area05_rel=relative('area05'),spread_x_rel=relative('spread_x'),spread_z_rel=relative('spread_z'))

def split_intervals(b,score,n):
    ids=np.argsort(-score,kind='stable')[:n];return np.sort(np.r_[b,(b[ids]+b[ids+1])/2]),ids

def refine_indicator(op,D,center):
    x,m,*_=op;xs=np.unique(x[:,0]);zs=np.unique(x[:,1]);nx=len(xs);nz=len(zs);dx=24/nx;dz=8/nz
    # combine dimensionless damage and known prescribed-load gradients to avoid missing a peak on coarse cells
    vals=[D.reshape(nz,nx),loading(x,center).reshape(nz,nx)];scores=[]
    for u in vals:
        gz,gx=np.gradient(u,dz,dx);scores.append((dx*gx,dz*gz))
    gx2=sum(v[0]**2 for v in scores);gz2=sum(v[1]**2 for v in scores);sx=gx2.sum(axis=0);sz=gz2.sum(axis=1)
    xb=np.linspace(0,24,nx+1);zb=np.linspace(0,8,nz+1);xx,ix=split_intervals(xb,sx,nx//2);zz,iz=split_intervals(zb,sz,nz//2)
    return {'adaptive_x':tensor(xx,zb),'adaptive_z':tensor(xb,zz),'uniform_x':uniform(nx+nx//2,nz),'uniform_z':uniform(nx,nz+nz//2)},dict(indicator_x=float(gx2.sum()),indicator_z=float(gz2.sum()),selected_axis='z' if gz2.sum()>=gx2.sum() else 'x',split_x=ix.tolist(),split_z=iz.tolist())

def main():
    p=argparse.ArgumentParser()
    for k in ('previous','ec02a2','ec02a1','ec01cc','ec01a','ec01ca','ec01cb','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--study',required=True,choices=('check','pilot','standard'));p.add_argument('--max-iter',type=int,default=4000);a=p.parse_args();out=a.out
    prev=Source(a.previous,'EC02A3_summary.json');a2=Source(a.ec02a2,'EC02A2_summary.json');a1=Source(a.ec02a1,'EC02A1_summary.json');srcs={k:Source(getattr(a,k.lower()),k+'_summary.json') for k in ('EC01CC','EC01A','EC01CA','EC01CB')}
    if prev.summary['study']!='standard' or not prev.summary['EC02A3_numerical_pass'] or a2.summary['study']!='standard' or not a2.summary['EC02A2_pass'] or a1.summary['study']!='standard' or not a1.summary['EC02A1_pass']:raise ValueError('Require passed standard A1-A3')
    here=Path(__file__);hashes=dict(previous=a2.hash,EC02A1=a1.hash,**{k:s.hash for k,s in srcs.items()})
    for key,name in [('energy_module','ec_fracture_energy.py'),('audit_script','EC02A1_variational_audit.py'),('EC02A2_script','EC02A2_continuum_energy.py'),('EC02A3_script','EC02A3_damage_evolution.py')]:hashes[key]=sha(here.with_name(name).read_bytes())
    lock=json.loads(prev.read('source_hashes.json'))
    for k,v in hashes.items():
        if lock[k]!=v:raise ValueError('A3 source hash mismatch '+k)
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    for d in ('plots','trajectories','operators'):(out/d).mkdir(parents=True,exist_ok=True)
    dump(out/'source_hashes.json',dict(EC02A3=prev.hash,EC02A4_script=sha(here.read_bytes()),**hashes,metric_module=sha(here.with_name('EC01CA_positive_metric.py').read_bytes()),moment_module=sha(here.with_name('ec_moment_core.py').read_bytes())))
    check=a.study=='check';standard=a.study=='standard';centers=list(CENTERS) if standard else ['original','shift_z'] if not check else ['original'];models=MODELS if standard else [('M0',0.),('M1_D',1.),('M2',.0025),('M2',.025),('M2',.05)] if not check else [('M0',0.),('M2',.025)]
    sizes=[4,8,16,32,64] if not check else [4,16,32];reflo,refhi=((144,64),(288,128)) if not check else ((72,32),(144,64));gname=lambda nz:f'heldout_k11_z_144x{nz}_s0'
    irregular=['heldout_jitter_24x8_s71001','heldout_jitter_48x16_s71001','heldout_local_24x8_s71002','heldout_local_48x16_s71002'] if standard else ['heldout_jitter_24x8_s71001','heldout_local_24x8_s71002'] if not check else ['heldout_jitter_24x8_s71001'];names=[gname(z) for z in sizes if z<=32]+irregular
    ops,prov=load_ops(a1,srcs,names);table(out/'operator_sources.csv',prov)
    for nz in sizes:
        if nz>32:ops[f'Z{nz}']={'FV':uniform(144,nz)}
    ops['ref_low']={'FV':uniform(*reflo)};ops['ref_high']={'FV':uniform(*refhi)};base_nx,base_nz=(24,8) if check else (48,16);ops['indicator_base']={'FV':uniform(base_nx,base_nz)}
    q,qm,_,_=rect(576,256) if not check else rect(288,128)
    dump(out/'experiment_plan.json',dict(centers={c:CENTERS[c] for c in centers},models=models,ref_low=reflo,ref_high=refhi,evaluation_grid=[576,256] if not check else [288,128],steps_per_leg=NLEG,reference_thresholds=dict(max_knot_rel_l2=REF_RMS,peak_abs=REF_PEAK,area01_rel=REF_AREA,spread_z_rel=REF_SPREAD),indicator=f'{base_nx}x{base_nz} coarse solve, M2 ell .025; squared spacing-scaled damage and loading gradients, split half of intervals in x or z; compare equal-budget uniform grids; no damage transfer.'))
    rows=[];step_rows=[];refs=[];comparisons=[];indicators=[];attempts=[];errors=[];cache={};replay=[]
    def run(name,op,model,ell,center):
        key=(name,op,model,ell,center)
        if key in cache:return cache[key]
        x,m,e,w,B,K=ops[name][op];D,t,l,steps,elapsed=trajectory(ops[name][op],model,ell,center);file=f'{name}__{op}__{model}_{ell:g}__{center}.npz';np.savez_compressed(out/'trajectories'/file,coords=x,mass=m,time=t,load=l,D=D)
        row=dict(case=name,operator=op,model=model,ell_mm=ell,center=center,nodes=len(x),active_edges=int(np.count_nonzero(w>1e-10*max(w.max(),1e-30))),runtime_s=elapsed,steps=len(steps),passed=all(s['passed'] for s in steps),max_kkt=max(s['kkt'] for s in steps),max_subpeak=max((s['max_inc'] for s in steps if s['subpeak']),default=0.),trajectory=file,**stats(D[-1],x,m));rows.append(row);step_rows.extend(dict(case=name,operator=op,model=model,ell_mm=ell,center=center,**s) for s in steps);cache[key]=row;print(name,op,model,ell,center,'pass',row['passed'],flush=True);return row
    def readrow(r):
        with np.load(out/'trajectories'/r['trajectory']) as d:return d['coords'],d['mass'],d['D']
    def interp(r):
        x,m,D=readrow(r);return reconstruct(x,D[::NLEG],q)
    for center in centers:
        # run full sweep at original; shifted centers focus on selected models without claiming full factorial
        subset=models if center=='original' else [v for v in models if v in [('M0',0.),('M1_D',1.),('M2',.0025),('M2',.025),('M2',.05)]]
        for model,ell in subset:
            try:
                lo=run('ref_low','FV',model,ell,center);hi=run('ref_high','FV',model,ell,center);v0,_=interp(lo);v1,_=interp(hi);d=diff(v0,v1,q,qm);ok=bool(lo['passed'] and hi['passed'] and d['max_knot_rel_l2']<=REF_RMS and d['peak_abs']<=REF_PEAK and d['area01_rel']<=REF_AREA and d['spread_z_rel']<=REF_SPREAD);refs.append(dict(model=model,ell_mm=ell,center=center,reference_agreement=ok,**d))
                def comp(name,op):
                    r=run(name,op,model,ell,center);v,outside=interp(r);comparisons.append(dict(case=name,operator=op,model=model,ell_mm=ell,center=center,nodes=r['nodes'],reference_agreement=ok,solver_pass=r['passed'],outside_hull_fraction=outside,**diff(v,v1,q,qm)));return r
                for z in sizes:
                    name=gname(z) if z<=32 else f'Z{z}';op=('legacy' if model=='M0' else 'CA') if z<=32 else 'FV';r=comp(name,op)
                    if center=='original' and z==16 and model in ('M0','M1_D','M2') and (model!='M2' or ell in (.0025,.05)):
                        oldfile=f'trajectories/{name}__{op}__{model}__ell{ell:g}__narrow__n8.npz';old,digest=prev.npz(oldfile);x,m,D=readrow(r);assert np.array_equal(x,old['coords']) and np.array_equal(m,old['mass']);err=float(abs(D-old['D']).max());replay.append(dict(model=model,ell_mm=ell,sha256=digest,max_abs=err,passed=err<=2e-6))
                if model=='M0' or (model=='M2' and ell in (.0025,.025,.05)) or (model=='M1_D' and ell==1.):
                    for name in irregular:
                        for op in ('legacy',) if model=='M0' else OPS:comp(name,op)
                if model=='M2' and ell==.025:
                    b=comp('indicator_base','FV');_,_,D=readrow(b);new,ind=refine_indicator(ops['indicator_base']['FV'],D[-1],center);indicators.append(dict(center=center,**ind))
                    for label,P in new.items():
                        name=f'{label}_{center}';ops[name]={'FV':P};comp(name,'FV')
                        if label.startswith('adaptive'):
                            start=time.perf_counter();C,aa=fit_ca(P,np.array([24/base_nx,8/base_nz]),a.max_iter);elapsed=time.perf_counter()-start;attempts.append(dict(case=name,center=center,elapsed_s=elapsed,accepted=C is not None,attempts=aa))
                            if C is not None:
                                ops[name]['CA']=C;xx,mm,ee,ww,*_=C;np.savez_compressed(out/'operators'/f'{name}_CA.npz',coords=xx,mass=mm,edges=ee,weights=ww,candidate_pass=True);comp(name,'CA')
            except Exception as ex:errors.append(dict(center=center,model=model,ell_mm=ell,error=repr(ex),traceback=traceback.format_exc()));print('ERROR',errors[-1],flush=True)
        table(out/'case_metrics.csv',rows);dump(out/'errors.json',errors)
    # matched fixed-budget indicator assessment; choice never uses fine solution
    adaptive=[]
    for ind in indicators:
        c=ind['center'];axis=ind['selected_axis'];lookup={(r['case'],r['operator']):r for r in comparisons if r['center']==c and r['model']=='M2' and r['ell_mm']==.025}
        for ax in ('x','z'):
            u=lookup.get((f'uniform_{ax}_{c}','FV'));v=lookup.get((f'adaptive_{ax}_{c}','FV'));ca=lookup.get((f'adaptive_{ax}_{c}','CA'))
            if u and v:adaptive.append(dict(center=c,axis=ax,indicator_selected=ax==axis,nodes=v['nodes'],reference_agreement=v['reference_agreement'],uniform_rel_l2=u['final_rel_l2'],adaptive_FV_rel_l2=v['final_rel_l2'],adaptive_CA_rel_l2=ca['final_rel_l2'] if ca else '',FV_error_reduction=1-v['final_rel_l2']/max(u['final_rel_l2'],1e-30)))
    for name,rr in [('case_metrics',rows),('step_metrics',step_rows),('reference_convergence',refs),('field_comparison',comparisons),('adaptive_comparison',adaptive),('A3_replay',replay)]:
        if rr:table(out/(name+'.csv'),rr)
    dump(out/'indicators.json',indicators);dump(out/'metric_attempts.json',attempts);dump(out/'errors.json',errors)
    # figures use actual solved fields and comparisons
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for model,ell in models:
        rr=[r for r in comparisons if r['center']=='original' and r['model']==model and r['ell_mm']==ell and ('k11_z' in r['case'] or r['case']=='Z64')];rr.sort(key=lambda r:r['nodes']);
        if rr:axs[0].loglog([r['nodes']/144 for r in rr],[max(r['final_rel_l2'],1e-12) for r in rr],'o-',label=f'{model} {ell:g}');axs[1].semilogx([r['nodes']/144 for r in rr],[r['spread_z_rel'] for r in rr],'o-')
    axs[0].set(xlabel='Transverse points',ylabel='Final reconstructed relative L2');axs[1].set(xlabel='Transverse points',ylabel='Relative transverse spread error');axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'plots/01_directional_convergence.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));rr=[r for r in rows if r['case']=='ref_high' and r['center']=='original' and r['model']=='M2'];rr.sort(key=lambda r:r['ell_mm']);ax.semilogx([r['ell_mm'] for r in rr],[r['peak'] for r in rr],'o-',label='Peak');ax.semilogx([r['ell_mm'] for r in rr],[r['mean'] for r in rr],'s-',label='Mean');ax.set(xlabel='ell (mm)',ylabel='Damage');ax.legend();fig.tight_layout();fig.savefig(out/'plots/02_length_scale.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));rr=[r for r in comparisons if r['model']=='M2' and r['ell_mm']==.025 and r['center']=='original' and r['case'] in irregular];
    for op in OPS:
        u=[r for r in rr if r['operator']==op];ax.plot([r['case'].replace('heldout_','') for r in u],[r['final_rel_l2'] for r in u],'o-',label=op)
    ax.set_ylabel('Final relative L2');ax.tick_params(axis='x',rotation=20);ax.legend();fig.tight_layout();fig.savefig(out/'plots/03_meshfree_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));j=np.arange(len(adaptive));ax.bar(j-.2,[r['uniform_rel_l2'] for r in adaptive],.4,label='Uniform FV');ax.bar(j+.2,[r['adaptive_FV_rel_l2'] for r in adaptive],.4,label='Directional FV');ax.set_xticks(j,[r['center']+' '+r['axis'] for r in adaptive],rotation=20);ax.set_ylabel('Final relative L2');ax.legend();fig.tight_layout();fig.savefig(out/'plots/04_adaptive_budget.png',dpi=150);plt.close(fig)
    rr=[r for r in rows if r['center']=='original' and r['model']=='M2' and r['ell_mm']==.025 and r['case'] in ('ref_high','indicator_base','adaptive_x_original','adaptive_z_original') and r['operator']=='FV'];fig,axs=plt.subplots(max(1,len(rr)),1,figsize=(8,2.6*max(1,len(rr))),squeeze=False)
    for ax,r in zip(axs.ravel(),rr):
        x,m,D=readrow(r);im=ax.scatter(*x.T,c=D[-1],s=6,vmin=0,vmax=1,cmap='viridis');ax.set_aspect('equal');ax.set_title(r['case']);fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(out/'plots/05_damage_fields.png',dpi=150);plt.close(fig)
    expected=sum(len(models if c=='original' else [v for v in models if v in [('M0',0.),('M1_D',1.),('M2',.0025),('M2',.025),('M2',.05)]]) for c in centers)
    s=dict(stage='EC02A4',study=a.study,cases=len(rows),passed_cases=sum(r['passed'] for r in rows),steps=len(step_rows),passed_steps=sum(r['passed'] for r in step_rows),reference_pairs=len(refs),expected_reference_pairs=expected,reference_agreement_count=sum(r['reference_agreement'] for r in refs),all_references_agree=bool(len(refs)==expected and all(r['reference_agreement'] for r in refs)),field_comparisons=len(comparisons),adaptive_comparisons=len(adaptive),new_CA_attempts=len(attempts),new_CA_accepted=sum(r['accepted'] for r in attempts),A3_replay_records=len(replay),A3_replay_pass_count=sum(r['passed'] for r in replay),max_kkt=max((r['max_kkt'] for r in rows),default=None),errors=len(errors),EC02A4_numerical_pass=bool(rows and not errors and len(refs)==expected and all(r['passed'] for r in rows) and replay and all(r['passed'] for r in replay)),physical_validation=False,coupled_FE_solved=False,dynamic_adaptation=False,notes='Fine reference is numerical, not exact. Compare piecewise linear reconstructions at common cell centers and path knots; constant boundary extension on tensor grids, nearest outside irregular convex hull. Native area metrics also saved. Reference agreement is separate from solver acceptance; failed new CA construction reported, never silently substituted. Static directional tensor-grid experiments, no history transfer; M1 local optimality only.')
    dump(out/'EC02A4_summary.json',s)
    with zipfile.ZipFile(out/'EC02A4_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(s,indent=2),flush=True);return 0 if s['EC02A4_numerical_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
