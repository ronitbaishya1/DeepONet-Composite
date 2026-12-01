#!/usr/bin/env python3
"""Analyze actual D8 two-step Abaqus ODB exports, with no synthetic outputs."""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

JOBS={
 '1e-5':'H5C9I_D8_postpeak_1e-5',
 '3e-5':'H5C9I_D8_postpeak_3e-5',
 '1e-4':'H5C9I_D8_postpeak_1e-4',
}
REQUIRED=['step','global_time','deflection_mm','load_N','damage_max','delamination_fraction','damage_init_max','ALLIE_Nmm','ALLCD_Nmm','regularization_ratio']

def base(project):return project/'H5C9I_D8_exports'

def validate(project):
    root=base(project);result={};bad=[]
    for viscosity,job in JOBS.items():
        p=root/(job+'_history.csv')
        if not p.exists():bad.append(str(p));continue
        d=pd.read_csv(p)
        missing=[x for x in REQUIRED if x not in d.columns]
        if missing:raise RuntimeError(job+' missing columns '+', '.join(missing))
        if not {'PRELOAD','POSTPEAK'}.issubset(set(d.step)):raise RuntimeError(job+' missing PRELOAD or POSTPEAK results')
        if d['deflection_mm'].max()<0.498:raise RuntimeError(job+' did not reach 0.5 mm')
        if len(d[d.step=='POSTPEAK'])<25:raise RuntimeError(job+' fewer than 25 POSTPEAK frames: refine output sampling')
        arr=d['deflection_mm'].to_numpy(float)
        if np.diff(arr).min()<-1e-4:raise RuntimeError(job+' deflection is not monotonically increasing')
        result[viscosity]=d.sort_values('deflection_mm').drop_duplicates('deflection_mm',keep='last')
    if bad:raise RuntimeError('Missing actual Abaqus exports:\n'+'\n'.join(bad))
    print('CHECK PASS: all 3 real Abaqus histories, both steps, final load achieved')
    return result

def first_crossing(df,key,limit):
    x=df[df[key]>=limit]
    return None if len(x)==0 else float(x.iloc[0]['deflection_mm'])

def summarize(data):
    result={}
    for name,d in data.items():
        x=d['deflection_mm'].to_numpy(float);f=d['load_N'].to_numpy(float)
        mid=(x>=0.48)&(x<=0.501)
        local_slope=np.diff(f[mid])/np.maximum(np.diff(x[mid]),1e-10)
        neg=int(np.argmin(local_slope)) if len(local_slope) else -1
        slice_x=x[mid]
        result[name]={
            'frames':len(d),'postpeak_frames':int((d.step=='POSTPEAK').sum()),
            'peak_force_N':float(np.max(f)),'deflection_at_peak_mm':float(x[np.argmax(f)]),
            'terminal_force_N':float(f[-1]),'terminal_delamination_fraction':float(d.delamination_fraction.iloc[-1]),
            'terminal_regularization_ratio':float(d.regularization_ratio.iloc[-1]),
            'maximum_regularization_ratio':float(d.regularization_ratio.max()),
            'first_SDEG_over_0p01_mm':first_crossing(d,'damage_max',0.01),
            'first_SDEG_over_0p95_mm':first_crossing(d,'damage_max',0.95),
            'first_QUADSCRT_ge_1_mm':first_crossing(d,'damage_init_max',1.0),
            'initiation_available':bool(d.damage_init_max.notna().any()),
            'steepest_negative_slope_N_per_mm':float(local_slope[neg]) if neg>=0 else None,
            'steepest_slope_interval_mm':[float(slice_x[neg]),float(slice_x[neg+1])] if neg>=0 else None,
            'force_at_0p49_N':float(np.interp(0.49,x,f)),
            'force_at_0p495_N':float(np.interp(0.495,x,f)),
        }
    return result

def makeplot(data,key,ylabel,title,path,xticks=False):
    fig,ax=plt.subplots(figsize=(10,5.5))
    for label,df in data.items():
        df=df[df.deflection_mm>=0.475]
        ax.plot(df.deflection_mm,df[key],lw=1.7,label='viscosity '+label)
    ax.axvspan(0.4875,0.49375,alpha=0.09,label='Old D1 branch split')
    ax.set(xlim=(0.475,0.501),xlabel='Prescribed midspan deflection (mm)',ylabel=ylabel,title=title)
    ax.grid(True,alpha=.3);ax.legend();fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)

def run(project):
    data=validate(project)
    dest=project/'results'/'65AM_B9_coupled_feasibility'/'B9A11H5C9I'/'postpeak_refinement_D8'
    dest.mkdir(parents=True,exist_ok=True)
    makeplot(data,'load_N','Reaction force (N)','D8: refined postpeak force response',dest/'H5C9I_D8_01_load_zoom.png')
    makeplot(data,'delamination_fraction','Fraction of cohesive elements with SDEG ≥ 0.95','D8: delamination growth',dest/'H5C9I_D8_02_delamination_zoom.png')
    makeplot(data,'ALLCD_Nmm','Cumulative ALLCD (N mm)','D8: viscous dissipation',dest/'H5C9I_D8_03_ALLCD_zoom.png')
    makeplot(data,'regularization_ratio','|ALLCD/ALLIE|','D8: artificial dissipation ratio',dest/'H5C9I_D8_04_energy_ratio_zoom.png')
    if any(df['damage_init_max'].notna().any() for df in data.values()):
        makeplot(data,'damage_init_max','Quadratic nominal stress initiation index','D8: damage initiation criterion',dest/'H5C9I_D8_05_damage_initiation_zoom.png')
    s=summarize(data);(dest/'H5C9I_D8_comparison_summary.json').write_text(json.dumps(s,indent=2))
    print('PLOTS SAVED TO',dest)
    for k,v in s.items():print(k,'force=%.2f N, final degraded=%.3f, ALLCD/ALLIE=%.4f, postpeak frames=%d'%(v['terminal_force_N'],v['terminal_delamination_fraction'],v['terminal_regularization_ratio'],v['postpeak_frames']))
    print('NOTE: Convergence and low ALLCD/ALLIE do not by themselves validate postpeak mechanics')

def selftest():
    test=pd.DataFrame({'deflection_mm':[0,.48,.49,.5],'load_N':[0,900,960,780],'damage_max':[0,.1,.9,1.0],
        'delamination_fraction':[0,.2,.5,.8],'regularization_ratio':[0,.01,.01,.05],
        'damage_init_max':[0,.5,1,1.0],'step':['PRELOAD','PRELOAD','POSTPEAK','POSTPEAK']})
    r=summarize({'test':test})['test']
    assert math.isclose(r['force_at_0p49_N'],960) and r['first_QUADSCRT_ge_1_mm']==.49
    print('SELFTEST PASS: interpolation and onset diagnostics (no synthetic scientific outputs saved)')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','check','run'],required=True);p.add_argument('--project',default='.');a=p.parse_args()
    try:
        if a.stage=='selftest':selftest()
        elif a.stage=='check':validate(Path(a.project).resolve())
        elif a.stage=='run':run(Path(a.project).resolve())
    except Exception as e:print('NOT READY:',e);sys.exit(2)
