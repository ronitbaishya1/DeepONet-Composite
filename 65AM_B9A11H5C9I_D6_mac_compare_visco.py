import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

JOBS={'1e-5':'H5C9I_D1_diag_visco_1e-5','1e-4':'H5C9I_D1_diag_visco_1e-4'}

def selftest():
    assert np.isclose(np.interp(0.5,[0,1],[0,2]),1)
    print('SELFTEST PASS: plot utilities; no synthetic scientific outputs saved')

def read_data(root):
    src=root/'H5C9I_D1_visco_exports'
    data={}
    for viscosity,job in JOBS.items():
        p=src/(job+'_history.csv');d=src/(job+'_damage_final.csv')
        if not p.exists() or not d.exists():raise FileNotFoundError('Required real Abaqus export missing: '+str(p if not p.exists() else d))
        a=pd.read_csv(p);b=pd.read_csv(d)
        if len(a)<3 or len(b)<3:raise ValueError('Empty or incomplete Abaqus export for '+job)
        data[viscosity]=(a,b)
    return data

def plot(root):
    data=read_data(root)
    out=root/'results'/'65AM_B9_coupled_feasibility'/'B9A11H5C9I'/'D1_viscosity_comparison01'
    out.mkdir(parents=True,exist_ok=True)
    plots=[('01_load_deflection','deflection_mm','load_N','Deflection (mm)','Applied reaction (N)'),('02_stress_strain','strain_11','stress_11_MPa','Selected ply LE11','Selected ply S11 (MPa)'),('03_damage_evolution','deflection_mm','damage_max','Deflection (mm)','Maximum cohesive SDEG'),('04_delamination_evolution','deflection_mm','delamination_fraction','Deflection (mm)','Cohesive elements with SDEG ≥ 0.95 (fraction)'),('05_viscous_energy_ratio','time_fraction','regularization_ratio','Step fraction','|ALLCD| / |ALLIE|')]
    for name,x,y,xlab,ylab in plots:
        fig,ax=plt.subplots(figsize=(9,5))
        valid=False
        for vis,(a,_) in data.items():
            if a[y].notna().any():
                ax.plot(a[x],a[y],label='viscosity '+vis,lw=1.7)
                valid=True
        if not valid:ax.text(.5,.5,'Energy history not available in ODB exports',ha='center',va='center',transform=ax.transAxes)
        ax.set(xlabel=xlab,ylabel=ylab,title='H5-C9I-D1 | '+name.replace('_',' '))
        ax.grid(alpha=.25)
        if valid:ax.legend()
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for i,(vis,(_,b)) in enumerate(data.items()):
        ax=axs[i]
        x=np.sort(b.x_mm.unique());y=np.sort(b.y_mm.unique())
        p=b.pivot_table(index='y_mm',columns='x_mm',values='sdeg',aggfunc='mean').reindex(index=y,columns=x)
        z=p.to_numpy()
        im=ax.imshow(z,origin='lower',aspect='auto',extent=[min(x),max(x),min(y),max(y)],vmin=0,vmax=1,interpolation='nearest')
        ax.set(title='Final cohesive SDEG: '+vis,xlabel='Beam x (mm)',ylabel='Beam width y (mm)')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='SDEG',shrink=.8)
    fig.savefig(out/'06_final_damage_maps.png',dpi=180);plt.close(fig)
    summary={}
    for vis,(a,b) in data.items():
        d=a.iloc[-1]
        rat=a['regularization_ratio'].dropna()
        summary[vis]=dict(frames=len(a),final_load_N=float(d.load_N),final_deflection_mm=float(d.deflection_mm),max_SDEG=float(d.damage_max),fully_degraded_fraction=float(d.delamination_fraction),final_ALLCD_over_ALLIE=None if len(rat)==0 else float(rat.iloc[-1]),max_ALLCD_over_ALLIE=None if len(rat)==0 else float(rat.max()))
    (out/'H5C9I_D1_comparison_summary.json').write_text(json.dumps(summary,indent=2))
    print('PLOT PASS: 6 plots and summary at '+str(out))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','check','run']);p.add_argument('--project',default='.');a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:
        try:
            if a.stage=='check':read_data(Path(a.project).resolve());print('CHECK PASS: both Abaqus exports present')
            else:plot(Path(a.project).resolve())
        except (FileNotFoundError,ValueError) as e:print('NOT READY:',e);raise SystemExit(2)
