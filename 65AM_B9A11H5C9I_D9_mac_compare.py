#!/usr/bin/env python3
"""Compare six REAL Abaqus D9 mesh/viscosity simulations, with optional D8 curves."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MESHES=(48,96)
MUS=('1e-5','3e-5','1e-4')
JOBS={(nx,mu):'H5C9I_D9_nx%d_%s'%(nx,mu) for nx in MESHES for mu in MUS}
REQUIRED={'step','deflection_mm','load_N','delamination_fraction','ALLCD_Nmm','ALLIE_Nmm','regularization_ratio'}


def collect(project):
    root=project/'H5C9I_D9_exports'
    actual={};damage={};missing=[]
    for case,job in JOBS.items():
        hp=root/(job+'_history.csv');dp=root/(job+'_damage_final.csv')
        if not hp.is_file() or not dp.is_file():
            missing.extend(str(f) for f in (hp,dp) if not f.is_file());continue
        df=pd.read_csv(hp)
        absent=REQUIRED-set(df.columns)
        if absent:raise RuntimeError('%s is missing columns %s'%(job,sorted(absent)))
        if set(df['step'])!={'PRELOAD','POSTPEAK'}:raise RuntimeError(job+' requires PRELOAD and POSTPEAK')
        if df.deflection_mm.max()<0.498:raise RuntimeError(job+' did not reach 0.5 mm')
        if len(df[df.step=='POSTPEAK'])<25:raise RuntimeError(job+' has too few postpeak output frames')
        cols=['deflection_mm','load_N','delamination_fraction','ALLCD_Nmm','ALLIE_Nmm','regularization_ratio']
        if not np.isfinite(df[cols].to_numpy(float)).all():raise RuntimeError(job+' contains nonfinite key result')
        df=df.sort_values('deflection_mm').drop_duplicates('deflection_mm',keep='last')
        if not (np.diff(df.deflection_mm.to_numpy(float))>=0).all():raise RuntimeError('Nonmonotone displacement '+job)
        actual[case]=df
        d=pd.read_csv(dp)
        if not {'x_mm','y_mm','sdeg'}.issubset(d.columns):raise RuntimeError('Damage spatial columns missing: '+str(dp))
        if len(d)!=nx_for(case)*4:raise RuntimeError('Expected %d cohesive elements, got %d'%(nx_for(case)*4,len(d)))
        damage[case]=d
    if missing:raise RuntimeError('Missing REAL Abaqus exports (no fabricated results):\n'+'\n'.join(missing))
    print('CHECK PASS: six full Abaqus histories and six spatial damage maps')
    return actual,damage

def nx_for(case):return case[0]

def metric(d):
    xs=d.deflection_mm.to_numpy(float);y=d.load_N.to_numpy(float)
    best=np.maximum.accumulate(y)
    drop_candidates=np.where((xs>=0.48)&(best-y>=50))[0]
    idx_peak=int(np.argmax(y))
    return {'peak_load_N':float(y[idx_peak]),'peak_deflection_mm':float(xs[idx_peak]),
            'load_50N_drop_mm':float(xs[drop_candidates[0]]) if len(drop_candidates) else None,
            'final_force_N':float(y[-1]),
            'final_delaminated_fraction':float(d.delamination_fraction.iloc[-1]),
            'final_regularization_ratio':float(d.regularization_ratio.iloc[-1]),
            'max_regularization_ratio':float(d.regularization_ratio.max())}

def mesh_error(coarse,fine,key):
    a=coarse; b=fine
    grid=np.linspace(max(a.deflection_mm.min(),b.deflection_mm.min(),.475),min(a.deflection_mm.max(),b.deflection_mm.max(),.5),251)
    ya=np.interp(grid,a.deflection_mm,a[key]); yb=np.interp(grid,b.deflection_mm,b[key]);scale=max(np.max(np.abs(yb)),1e-10)
    return float(np.sqrt(np.mean((ya-yb)**2))/scale)

def optional_D8(project):
    r=project/'H5C9I_D8_exports';d={}
    for mu in MUS:
        p=r/('H5C9I_D8_postpeak_'+mu+'_history.csv')
        if p.is_file():
            df=pd.read_csv(p)
            if REQUIRED.issubset(df.columns):d[mu]=df.sort_values('deflection_mm').drop_duplicates('deflection_mm')
    return d

def plot_lines(actual,old,key,label,title,out):
    fig,ax=plt.subplots(figsize=(10,5.5))
    colors={mu:plt.get_cmap('tab10')(i) for i,mu in enumerate(MUS)}
    for mu in MUS:
        if mu in old:
            df=old[mu];ax.plot(df.deflection_mm,df[key],label='nx24 / '+mu,ls=':',lw=1.3,color=colors[mu],alpha=.7)
        for nx,sty in ((48,'--'),(96,'-')):
            df=actual[(nx,mu)]
            ax.plot(df.deflection_mm,df[key],label='nx%d / %s'%(nx,mu),ls=sty,lw=1.7,color=colors[mu])
    ax.set(xlim=(.475,.501),xlabel='Prescribed deflection (mm)',ylabel=label,title=title)
    ax.grid(alpha=.25);ax.legend(ncol=3,fontsize=8);fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)

def plot_onsets(summary,out):
    fig,ax=plt.subplots(figsize=(8.7,5.4));cols=plt.get_cmap('tab10')
    for i,mu in enumerate(MUS):
        pts=[]
        for nx in MESHES:
            x=summary['cases']['nx%d_%s'%(nx,mu)]['load_50N_drop_mm']
            if x is not None:pts.append((nx,x))
        if pts:ax.plot([p[0] for p in pts],[p[1] for p in pts],'-o',label=mu,color=cols(i))
        else:ax.plot([],[],label=mu+' (no 50 N drop)')
    ax.set(xlabel='Axial mesh divisions nx',ylabel='First load drop ≥ 50 N (mm)',title='D9: sensitivity of major load-drop onset')
    ax.set_xticks(MESHES);ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)

def plot_damage(damage,out):
    fig,axes=plt.subplots(2,3,figsize=(13,6),constrained_layout=True,sharex=True,sharey=True)
    last=None
    for i,nx in enumerate(MESHES):
        for j,mu in enumerate(MUS):
            ax=axes[i,j];d=damage[(nx,mu)]
            xs=sorted(d.x_mm.unique());ys=sorted(d.y_mm.unique())
            arr=np.full((len(ys),len(xs)),np.nan)
            for _,r in d.iterrows():
                xi=min(range(len(xs)),key=lambda a:abs(xs[a]-r.x_mm));yi=min(range(len(ys)),key=lambda a:abs(ys[a]-r.y_mm))
                arr[yi,xi]=r.sdeg
            if np.isnan(arr).any():raise RuntimeError('Incomplete cohesive damage map nx%d %s'%(nx,mu))
            last=ax.imshow(arr,origin='lower',aspect='auto',extent=(0,24,0,4),cmap='viridis',vmin=0,vmax=1,interpolation='nearest')
            ax.set(title='nx=%d, μ=%s'%(nx,mu),xlabel='Beam x (mm)',ylabel='Width y (mm)')
    fig.colorbar(last,ax=axes,shrink=.85,label='Final cohesive SDEG');fig.savefig(out,dpi=170);plt.close(fig)

def run(project):
    actual,damage=collect(project);old=optional_D8(project)
    out=project/'results'/'65AM_B9_coupled_feasibility'/'B9A11H5C9I'/'mesh_viscosity_D9'
    out.mkdir(parents=True,exist_ok=True)
    plot_lines(actual,old,'load_N','Reaction force (N)','D9: mesh/viscosity-dependent postpeak force',out/'H5C9I_D9_01_force.png')
    plot_lines(actual,old,'delamination_fraction','Cohesive elements with SDEG ≥ 0.95','D9: delamination growth',out/'H5C9I_D9_02_delamination.png')
    plot_lines(actual,old,'regularization_ratio','|ALLCD/ALLIE|','D9: viscous dissipation ratio',out/'H5C9I_D9_03_energy_ratio.png')
    summary={'cases':{},'pairwise_mesh_errors':{},'notes':['Real Abaqus results only; D8 nx24 optional','50N drop rule is a diagnostic definition, not a failure criterion','Requires cohesive process-zone and multi-direction mesh checks before validation']}
    for (nx,mu),d in actual.items():summary['cases']['nx%d_%s'%(nx,mu)]=metric(d)
    for mu in MUS:
        summary['pairwise_mesh_errors'][mu]={'48_vs_96_force_RMS_rel':mesh_error(actual[(48,mu)],actual[(96,mu)],'load_N'),
                                            '48_vs_96_delamination_RMS_abs':float(np.sqrt(np.mean((np.interp(np.linspace(.475,.5,251),actual[(48,mu)].deflection_mm,actual[(48,mu)].delamination_fraction)-np.interp(np.linspace(.475,.5,251),actual[(96,mu)].deflection_mm,actual[(96,mu)].delamination_fraction))**2)))}
        if mu in old:summary['pairwise_mesh_errors'][mu]['24_vs_48_force_RMS_rel']=mesh_error(old[mu],actual[(48,mu)],'load_N')
    plot_onsets(summary,out/'H5C9I_D9_04_drop_onset.png')
    plot_damage(damage,out/'H5C9I_D9_05_damage_maps.png')
    (out/'H5C9I_D9_comparison_summary.json').write_text(json.dumps(summary,indent=2))
    print('RESULTS',out)
    for mu in MUS:
        print('mu',mu,'48-vs-96 force RMS',round(summary['pairwise_mesh_errors'][mu]['48_vs_96_force_RMS_rel'],5))
    print('NOTE: successful runs alone do not establish mesh-independent fracture physics')

def selftest():
    d=pd.DataFrame({'deflection_mm':[.48,.49,.495,.5],'load_N':[900,970,900,880],'delamination_fraction':[.1,.2,.5,.6],'regularization_ratio':[0,.01,.04,.05]})
    m=metric(d)
    assert m['load_50N_drop_mm']==.495 and m['peak_load_N']==970
    assert mesh_error(d,d,'load_N')==0.0
    print('SELFTEST PASS: force-drop metric, mesh difference; no simulated outputs created')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['selftest','check','run'],required=True);ap.add_argument('--project',default='.')
    a=ap.parse_args()
    try:
        if a.stage=='selftest':selftest()
        elif a.stage=='check':collect(Path(a.project).resolve())
        else:run(Path(a.project).resolve())
    except Exception as e:print('NOT READY:',e);sys.exit(2)
