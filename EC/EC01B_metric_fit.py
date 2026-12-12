#!/usr/bin/env python3
"""Moment-consistency audit using saved EC01A point clouds; no fracture calibration."""
import argparse,csv,hashlib,json,re,zipfile,time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh,spsolve,ArpackNoConvergence,MatrixRankWarning
import warnings
from ec_moment_core import support,moments,fit,operators
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rms(v,m):return float(np.sqrt(np.sum(m*v*v)/np.sum(m)))
def maxabs(v):return float(np.max(np.abs(v))) if len(v) else 0.
def csvwrite(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def setup(name,x):
    if name.startswith('K11'):
        h=np.array([24/144,8/(4 if name.endswith('BASE') else 8)])
    else:
        nx,nz=map(int,re.search(r'(\d+)x(\d+)',name).groups());h=np.array([24/nx,8/nz])
    # One nominal cell collar; same mask for all radii and methods. Not true boundary nodes.
    I=np.all((x>=h-1e-9)&(x<=np.array([24,8])-h+1e-9),axis=1)
    if name.startswith('hole'):I &= np.linalg.norm(x-[12,4],axis=1)>=2+max(h)-1e-9
    if not I.any():raise ValueError('No interior '+name)
    return h,I


def diagnostics(x,m,e,w,I,h):
    B,K,L=operators(len(x),e,w,m);mi=m[I];x0,z0=x.T
    # Centered/scaled global coordinates reduce cancellation; exact derivatives physical.
    X=(x0-12)/24;Z=(z0-4)/8
    polys=[('constant',np.ones(len(x)),0.),('linear_x',X,0.),('linear_z',Z,0.),('quadratic_x',X**2,-2/24**2),('quadratic_z',Z**2,-2/8**2),('cross_xz',X*Z,0.)]
    errs={};
    for name,u,exact in polys:errs[name+'_rms']=rms((L@u)[I]-exact,mi)
    # Independent affine vector field with nonzero curl; edge line integral by midpoint rule.
    d=x[e[:,1]]-x[e[:,0]];mid=(x[e[:,0]]+x[e[:,1]])/2
    p=np.column_stack((1+2*mid[:,0]-3*mid[:,1],-2+4*mid[:,0]+5*mid[:,1]))
    sig=np.sum(d*p,axis=1);div=(B.T@(w*sig))/m
    errs['affine_flux_rms']=rms(div[I]+7,mi)
    # Smooth non-polynomial field: prescribed exact values on collar, not Neumann BC.
    u=np.sin(np.pi*x0/24)*np.cos(2*np.pi*z0/8)+.2*np.cos(3*np.pi*x0/24)
    f=((np.pi/24)**2+(2*np.pi/8)**2)*np.sin(np.pi*x0/24)*np.cos(2*np.pi*z0/8)+.2*(3*np.pi/24)**2*np.cos(3*np.pi*x0/24)
    errs['smooth_operator_rel']=rms((L@u-f)[I],mi)/max(rms(f[I],mi),1e-30)
    Ki=K[I,:][:,I];rhs=mi*f[I]-K[I,:][:,~I]@u[~I]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',MatrixRankWarning);v=spsolve(Ki.tocsc(),rhs)
        if not np.isfinite(v).all():raise ValueError('nonfinite')
        errs['dirichlet_solution_rel']=rms(v-u[I],mi)/max(rms(u[I],mi),1e-30)
        errs['dirichlet_residual_rel']=float(np.linalg.norm(Ki@v-rhs)/max(np.linalg.norm(rhs),1e-30))
    except (ValueError,RuntimeError,MatrixRankWarning):errs['dirichlet_solution_rel']=None;errs['dirichlet_residual_rel']=None
    # Full K energy: negative eigenvalue disproves PSD; positive samples do not prove PSD.
    eig=None;status='not_computed'
    if np.all(w>=0):eig=0.;status='PSD_by_nonnegative_weights'
    else:
        try:
            eig=float(eigsh(K,k=1,which='SA',return_eigenvectors=False,tol=1e-7,maxiter=4000)[0]);status='numerical_eigenestimate'
        except ArpackNoConvergence as ex:
            if len(ex.eigenvalues):eig=float(np.min(ex.eigenvalues));status='partial_eigenestimate'
            else:status='eigensolver_not_converged'
    errs.update(min_weight=float(w.min()),max_weight=float(w.max()),negative_edges=int(np.sum(w<-1e-12)),negative_fraction=float(np.mean(w<-1e-12)),min_K_eigen=eig,spectral_status=status,negative_energy_detected=bool(eig is not None and eig<-1e-8*max(1,maxabs(K.diagonal()))),constant_gradient=maxabs(B@np.ones(len(x))),internal_flux_balance_rel=float(abs(np.sum(B.T@(w*sig)))/max(1,np.sum(np.abs(w*sig)))),weighted_symmetry_rel=float(maxabs((K-K.T).data)/max(1,maxabs(K.data))),scaled_stencil_l1_max=float(np.max(np.asarray(abs(L[I,:]).sum(axis=1)).ravel())*min(h)**2),energy_quadratic=float((B@u)@(w*(B@u))))
    return errs


def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);a=p.parse_args()
    prev=a.previous;summary=json.loads((prev/'EC01A_summary.json').read_text())
    if not summary.get('EC01A_pass') or summary.get('study')!='standard':raise ValueError('Require passed EC01A standard')
    files={p.stem:p for p in (prev/'operators').glob('*.npz') if re.search(r'\d+x\d+$',p.stem) or p.stem.startswith('K11_')}
    if set(['K11_BASE','K11_Z8'])-files.keys():raise ValueError('Missing K11 operators')
    names=sorted(files) if a.study=='standard' else (['cartesian_24x8','jittered_24x8'] if a.study=='check' else ['cartesian_24x8','jittered_24x8','local_refinement_24x8','hole_24x8','anisotropic_24x4','K11_BASE','K11_Z8'])
    out=a.out
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);(out/'operators').mkdir()
    rows=[];provenance={};maps=[]
    for name in names:
        fp=files[name];provenance[name]=sha(fp)
        with np.load(fp,allow_pickle=False) as d:x,m,e0,w0=[d[k] for k in ['coords','mass','edges','weights']]
        h,I=setup(name,x);base=dict(case=name,nodes=len(x),interior_nodes=int(I.sum()),hx_mm=float(h[0]),hz_mm=float(h[1]),area_mm2=float(m.sum()))
        for kind,radius in [('legacy',None),('heuristic',2.8),('fit',2.8),('heuristic',3.4),('fit',3.4)]:
            t=time.perf_counter()
            if radius is None:e,w=e0,w0;method='EC01A';it=0;label='legacy'
            else:
                e,phi=support(x,h,radius,name.startswith('hole'));label=f'{kind}_r{radius}'
                if kind=='fit':
                    A,b=moments(x,e,m,I,h);w,method,it=fit(A,b,phi)
                else:
                    deg=np.bincount(e.ravel(),minlength=len(x));r2=np.sum((x[e[:,1]]-x[e[:,0]])**2,axis=1)
                    w=4*(m[e[:,0]]+m[e[:,1]])/((deg[e[:,0]]+deg[e[:,1]])*r2);method='EC01A_formula_same_support';it=0
            A,b=moments(x,e,m,I,h);res=(A@w-b).reshape(-1,5);bb=b.reshape(-1,5);scale=np.maximum(np.max(abs(bb),axis=1),1e-30);mr=float(np.max(abs(res)/scale[:,None]));metrics=diagnostics(x,m,e,w,I,h)
            ok=bool(mr<1e-7 and metrics['affine_flux_rms']<1e-6 and metrics['constant_gradient']==0 and metrics['internal_flux_balance_rel']<1e-12 and metrics['weighted_symmetry_rel']<1e-12)
            row=dict(**base,model=label,radius_factor=radius,edges=len(e),solver=method,iterations=it,moment_max_scaled_residual=mr,moment_pass=ok,**metrics,elapsed_s=time.perf_counter()-t);rows.append(row)
            if kind=='fit':
                np.savez_compressed(out/'operators'/f'{name}_{label}.npz',coords=x,mass=m,edges=e,weights=w,interior=I,h=h,radius=radius,source_sha256=provenance[name])
                if radius==2.8 and name in ['jittered_24x8','local_refinement_24x8','K11_BASE','hole_24x8']:maps.append((name,x,e,w,I))
            print(name,label,'moment',f'{mr:.3e}','neg',row['negative_edges'],'smooth',f'{row["smooth_operator_rel"]:.4g}',flush=True)
    csvwrite(out/'metrics.csv',rows);(out/'source_hashes.json').write_text(json.dumps(provenance,indent=2))
    fig,axs=plt.subplots(1,2,figsize=(13,max(4,.36*len(names)+1)),sharey=True);y=np.arange(len(names));
    for k,label in enumerate(['legacy','heuristic_r2.8','fit_r2.8','heuristic_r3.4','fit_r3.4']):
        r=[next(z for z in rows if z['case']==n and z['model']==label) for n in names]
        for ax,key in zip(axs,['moment_max_scaled_residual','smooth_operator_rel']):ax.barh(y+(k-2)*.16,[max(z[key],1e-16) for z in r],height=.15,label=label);ax.set_xscale('log');ax.set_xlabel(key)
    axs[0].set_yticks(y,names);axs[0].legend();fig.tight_layout();fig.savefig(out/'plots/01_consistency.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,max(4,.36*len(names)+1)),sharey=True)
    for k,label in enumerate(['legacy','heuristic_r2.8','fit_r2.8','heuristic_r3.4','fit_r3.4']):
        r=[next(z for z in rows if z['case']==n and z['model']==label) for n in names]
        axs[0].barh(y+(k-2)*.16,[100*z['negative_fraction'] for z in r],height=.15,label=label)
        axs[1].barh(y+(k-2)*.16,[max(z['dirichlet_solution_rel'] or 0,1e-16) if z['dirichlet_solution_rel'] is not None else np.nan for z in r],height=.15,label=label)
    axs[0].set_yticks(y,names);axs[0].set_xlabel('Negative edges (%)');axs[1].set_xlabel('Collar Dirichlet solution relative L2');axs[1].set_xscale('log');axs[0].legend();fig.tight_layout();fig.savefig(out/'plots/02_stability_and_solution.png',dpi=150);plt.close(fig)
    if maps:
        fig,axs=plt.subplots(len(maps),1,figsize=(10,2.5*len(maps)),squeeze=False)
        for ax,(name,x,e,w,I) in zip(axs[:,0],maps):
            for mask,color in [(w>=0,'#278a92'),(w<0,'#c33e36')]:ax.add_collection(LineCollection(x[e[mask]],colors=color,linewidths=.35,alpha=.45))
            ax.scatter(*x[~I].T,s=6,c='black');ax.scatter(*x[I].T,s=3,c='gray');ax.autoscale();ax.set_aspect('equal');ax.set_title(name+' (red: negative, black points: collar)')
        fig.tight_layout();fig.savefig(out/'plots/03_signed_edges.png',dpi=150);plt.close(fig)
    fits=[r for r in rows if r['model'].startswith('fit_')];primary=[r for r in fits if r['model']=='fit_r2.8'];result=dict(stage='EC01B',study=a.study,point_clouds=len(names),records=len(rows),fit_records=len(fits),moment_pass_count=sum(r['moment_pass'] for r in fits),primary_moment_pass_count=sum(r['moment_pass'] for r in primary),negative_weight_records=sum(r['negative_edges']>0 for r in fits),negative_energy_detected_records=sum(r['negative_energy_detected'] for r in fits),max_fit_moment_residual=max(r['moment_max_scaled_residual'] for r in fits),EC01B_moment_pass=all(r['moment_pass'] for r in fits),fracture_energy_certified=False,physical_validation=False,source_summary_sha256=sha(prev/'EC01A_summary.json'),notes=['Fixed archived nodal masses; one-cell collar excludes boundary rows; elliptical support in physical coordinates for anisotropic cases.','Not an exact reproduction of paper boundary treatment or mass construction.','Same-support heuristic controls separate support changes from metric fitting.','Signed weights; do not deploy in fracture solver. Eigenvalues are diagnostics, not proof of PSD for signed metric.','Dirichlet collar is a manufactured test, not physical crack or Neumann boundary treatment.'])
    (out/'EC01B_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));
    with zipfile.ZipFile(out/'EC01B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ['.csv','.json','.png','.npz']:z.write(f,f.relative_to(out))
    print(json.dumps(result,indent=2));return 0 if result['EC01B_moment_pass'] else 2
if __name__=='__main__':raise SystemExit(main())
