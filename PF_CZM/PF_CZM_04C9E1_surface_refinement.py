#!/usr/bin/env python3
"""04C9E1: fixed-ell spatial refinement of the 04B prescribed-history kernel.
No Abaqus. Interpolated histories are not new FE solutions.
"""
import argparse, csv, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04B_surface as pf
GRIDS=[(144,4),(144,8),(144,16),(288,32),(576,64)]
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def restrict(a,g,c):
    nx,nz=g;cx,cz=c
    assert nx%cx==nz%cz==0
    return a.reshape(-1,cz,nz//cz,cx,nx//cx).mean(axis=(2,4)).reshape(-1,cx*cz)
def tag(e,g):return 'ELL_%03d_X%d_Z%d'%(round(e*100),*g)
def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['pilot','standard','fine'],default='standard');a=p.parse_args()
    grids=GRIDS[:2] if a.study=='pilot' else GRIDS[:4] if a.study=='standard' else GRIDS
    ells=[.25] if a.study=='pilot' else [.25,.5,1.]
    out=a.out;out.mkdir(parents=True,exist_ok=True);(out/'plots').mkdir(exist_ok=True);(out/'cases').mkdir(exist_ok=True)
    m,t,delta,_,_,src=pf.source(a.audit);kernel=hashlib.sha256(Path(pf.__file__).read_bytes()).hexdigest()
    prov=dict(source=src,kernel_sha256=kernel,scope='One-way PF-CZM on interpolated healthy separation history; no mechanical feedback',ell_mm=ells,grids=grids,frames=len(t),strengths=pf.ST.tolist(),GIc=pf.GI,GIIc=pf.GII)
    data={};summ=[];pairs=[];errors={}
    for g in grids:
        mm,dd=(m,delta) if g==GRIDS[0] else pf.resample(m,delta,*g)
        ck=pf.checks(mm)
        if not ck['passed']:raise RuntimeError('Operator check failed '+str(g))
        for e in ells:
            n=tag(e,g);f=out/'cases'/(n+'.npz');meta=f.with_suffix('.json');sig=dict(source=src['sha256'],kernel=kernel,grid=list(g),ell=e)
            if f.exists() and meta.exists() and json.loads(meta.read_text())==sig:
                with np.load(f,allow_pickle=False) as z:r={k:z[k] for k in z.files}
                print('REUSE',n,flush=True)
            else:
                print('RUN',n,flush=True);r=pf.surface(mm,dd,pf.ST,pf.GI,pf.GII,e,.5);np.savez_compressed(f,**r);dump(meta,sig)
            s=pf.summarize(n,mm,t,r);s.update(ell_mm=e,hx_mm=mm['dx'],hz_mm=mm['dz'],ell_over_hx=e/mm['dx'],ell_over_hz=e/mm['dz'],final_mean_D=float(r['D'][-1].mean()),final_area_D_ge_01_mm2=float(mm['area']@(r['D'][-1]>=.1)),runtime_s=float(r['runtime']),operator_check=ck['passed']);summ.append(s);data[e,g]=r
            print('CHECK',n,s['passed'],'energy %',s['energy_error_pct'],'residual',s['max_projected_residual'],flush=True)
    for e in ells:
        for c,g in zip(grids[:-1],grids[1:]):
            r,b=data[e,c],data[e,g];d=restrict(b['D'],g,c)-r['D'];rms=np.sqrt(np.mean(d*d,axis=1));i=int(rms.argmax());phase=restrict(b['d'],g,c)-r['d'];cm=pf.mesh(*c);grad=(cm['B']@phase.T).T;h1=np.sqrt((phase**2@cm['area']+e**2*(grad**2@cm['w']))/192.)
            mask=r['D'][-1]>=.1;mask2=restrict(b['D'],g,c)[-1]>=.1;union=(mask|mask2).sum()
            pairs.append(dict(ell_mm=e,coarse=tag(e,c),fine=tag(e,g),peak_D_RMSE=float(rms[i]),peak_time_ms=float(t[i]*1000),final_D_RMSE=float(rms[-1]),max_local_D_difference=float(abs(d).max()),peak_phase_H1_like_RMS=float(h1.max()),final_mean_D_difference=float(abs(r['D'][-1].mean()-b['D'][-1].mean())),final_dissipation_difference_Nmm=float(abs(r['diss'][-1]-b['diss'][-1])),final_gradient_energy_difference_Nmm=float(abs(r['grad'][-1]-b['grad'][-1])),final_threshold_Jaccard=float((mask&mask2).sum()/union) if union else None));errors[e,c,g]=(rms,h1,d[i],i)
    table(out/'case_summary.csv',summ);table(out/'mesh_comparison.csv',pairs)
    def save(fig,n):fig.tight_layout();fig.savefig(out/'plots'/n,dpi=160);plt.close(fig)
    for key,lab,n in [('D','Mean degradation','01_mean_damage'),('diss','Dissipation (N mm)','03_dissipation'),('grad','Gradient energy (N mm)','04_gradient_energy')]:
        fig,axs=plt.subplots(1,len(ells),figsize=(5*len(ells),4),squeeze=False)
        for ax,e in zip(axs[0],ells):
            for g in grids:
                v=data[e,g][key];ax.plot(t*1000,v.mean(axis=1) if key=='D' else v,label='%dx%d'%g)
            ax.set(title='ell=%g mm'%e,xlabel='Time (ms)',ylabel=lab);ax.legend(fontsize=8);ax.grid(alpha=.2)
        save(fig,n+'.png')
    fig,axs=plt.subplots(2,len(ells),figsize=(5*len(ells),7),squeeze=False)
    for j,e in enumerate(ells):
        for c,g in zip(grids[:-1],grids[1:]):
            r,h,_,_=errors[e,c,g];label='%dx%d vs %dx%d'%(*c,*g);axs[0,j].plot(t*1000,r,label=label);axs[1,j].plot(t*1000,h,label=label)
        axs[0,j].set(title='ell=%g mm'%e,ylabel='Spatial D RMSE');axs[1,j].set(xlabel='Time (ms)',ylabel='Phase H1-like RMS');axs[0,j].legend(fontsize=7)
    save(fig,'02_mesh_error.png')
    fig,axs=plt.subplots(len(ells),len(grids),figsize=(3.3*len(grids),2.8*len(ells)),squeeze=False,layout='constrained')
    for i,e in enumerate(ells):
        for j,g in enumerate(grids):
            ax=axs[i,j];im=ax.imshow(data[e,g]['D'][-1].reshape(g[1],g[0]),origin='lower',extent=[0,24,0,8],vmin=0,vmax=1,aspect='auto');ax.set(title='ell=%g | %dx%d'%(e,*g),xlabel='x (mm)',ylabel='z (mm)')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='D',shrink=.8);fig.savefig(out/'plots/05_final_damage_maps.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(len(ells),len(grids)-1,figsize=(4*(len(grids)-1),2.8*len(ells)),squeeze=False,layout='constrained')
    for i,e in enumerate(ells):
        for j,(c,g) in enumerate(zip(grids[:-1],grids[1:])):
            _,_,d,k=errors[e,c,g];lim=max(float(abs(d).max()),1e-10);ax=axs[i,j];im=ax.imshow(d.reshape(c[1],c[0]),origin='lower',extent=[0,24,0,8],cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto');ax.set(title='ell=%g | %dx%d | %.2f ms'%(e,*c,t[k]*1000),xlabel='x (mm)',ylabel='z (mm)');fig.colorbar(im,ax=ax,shrink=.7)
    fig.savefig(out/'plots/06_peak_difference_maps.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4));x=np.arange(len(summ));axs[0].bar(x,[s['energy_error_pct'] for s in summ]);axs[0].axhline(.5,ls='--',color='k');axs[0].set(ylabel='Work balance error (%)');axs[1].bar(x,[s['max_projected_residual'] for s in summ]);axs[1].axhline(3e-6,ls='--',color='k');axs[1].set(ylabel='Projected residual')
    for ax in axs:ax.set_xticks(x,[s['case'] for s in summ],rotation=65,ha='right',fontsize=7)
    save(fig,'07_numerical_checks.png')
    dump(out/'04C9E1_summary.json',dict(provenance=prov,all_numerical_checks_pass=all(s['passed'] for s in summ),cases=summ,mesh_comparisons=pairs,mesh_convergence_claim=False,limitations=['Same coarse FE input, interpolated; not physical FE mesh convergence.','Compare each fixed ell separately. Numerical pass is not mesh convergence.']))
    dest=out/'PF_CZM_04C9E1_results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob('*.csv'))+sorted(out.glob('*.json')):z.write(f,f.name)
        for f in sorted((out/'plots').glob('*.png')):z.write(f,'plots/'+f.name)
    print('DONE',dest,'numerical checks:',all(s['passed'] for s in summ),flush=True)
if __name__=='__main__':main()
