import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R1'
CASES=('nx144_CENTER','nx192_CENTER')

def onset_index(n,s,t):
    return (np.maximum(n,0)/20.)**2+(s/8.)**2+(t/8.)**2

def run(root,stage):
    base=root/'results'/TAG
    dat={}
    for case in CASES:
        job=TAG+'_'+case+'_080'
        hist=base/'csv'/(job+'_history.csv')
        field=base/'csv'/(job+'_cohesive_fields.csv')
        audit=base/'summaries'/(job+'_audit.json')
        for f in (hist,field,audit):
            if not f.is_file():raise FileNotFoundError(str(f))
        h=pd.read_csv(hist);c=pd.read_csv(field);a=json.loads(audit.read_text())
        required=['time_s','displacement_mm','max_Q','x_at_peak_mm','z_at_peak_mm','force_N']
        if any(k not in h for k in required) or len(h)<3:raise RuntimeError('Incomplete history '+case)
        if any(k not in c for k in ('x_mm','z_mm','Q_initiation','frame')):raise RuntimeError('Bad cohesive field '+case)
        if not np.all(np.isfinite(h.max_Q.values)):raise RuntimeError('Invalid index '+case)
        check=onset_index(c.t_normal_MPa.values,c.t_shear1_MPa.values,c.t_shear2_MPa.values)
        if not np.allclose(check,c.Q_initiation.values,atol=1e-8):raise RuntimeError('Inconsistent QUADS normalization '+case)
        dat[case]=(h,c,a)
        print('CHECK',case,'max Q',round(float(h.max_Q.max()),5),'first crossing',a.get('first_trial_initiation'))
    if stage=='selftest':return
    out=base/'plots';out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8.4,4.7))
    for case,(h,c,a) in dat.items():
        ax.plot(h.displacement_mm,h.max_Q,label=case.replace('_CENTER',''))
    ax.axhline(1.,ls='--',color='black',lw=1.,label='Trial initiation threshold')
    ax.set(xlabel='Absolute imposed displacement [mm]',ylabel='Maximum quadratic initiation index',
           title='Healthy (no-softening) Abaqus/Explicit initiation screening')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/'D10P_R1_01_initiation_vs_displacement.png',dpi=190);plt.close(fig)
    result={}
    for case,(h,c,a) in dat.items():
        # Use latest available full-field snapshot, not independent component maxima.
        lastframe=int(c.frame.max());f=c[c.frame==lastframe]
        grouped=f.groupby(['element','x_mm','z_mm'],as_index=False)['Q_initiation'].max()
        fig,ax=plt.subplots(figsize=(9.4,3.8))
        pts=ax.scatter(grouped.x_mm,grouped.z_mm,c=grouped.Q_initiation,s=23,cmap='viridis',
                       vmin=0,vmax=max(1.,float(grouped.Q_initiation.max())))
        ax.set(xlabel='Along beam X [mm]',ylabel='Across width Z [mm]',ylim=(0,8),xlim=(0,24),
               title=case+' : max initiation index per element at latest field snapshot')
        fig.colorbar(pts,ax=ax,label='Q (trial strengths)');fig.tight_layout()
        fig.savefig(out/('D10P_R1_02_interface_Q_map_'+case+'.png'),dpi=190);plt.close(fig)
        edge=grouped[grouped.z_mm.isin([1.,7.])]
        inside=grouped[grouped.z_mm.isin([3.,5.])]
        # Only discretized width bins are available; this is NOT an exact Z=0/8 free edge estimate.
        result[case]={
            'first_trial_threshold_crossing':a.get('first_trial_initiation'),
            'overall_max_Q':float(h.max_Q.max()),
            'peak_end_field_Q':float(grouped.Q_initiation.max()),
            'edge_adjacent_elements_max_Q':float(edge.Q_initiation.max()) if len(edge) else None,
            'width_interior_elements_max_Q':float(inside.Q_initiation.max()) if len(inside) else None,
            'last_recorded_displacement_mm':float(h.displacement_mm.iloc[-1]),
            'cohesive_strengths_assumed_MPa':[20.,8.,8.]}
    summary={
        'stage':TAG,'claim':'Trial-strength onset-location screening only; no damage evolution; no validated material strength.',
        'physics':'Explicit healthy response with OFFLINE quadratic index computed from cohesive S33,S13,S23 (no Abaqus damage keywords)',
        'model_split_warning':'Do not train and test a neural operator on snapshots from the same FEM parameter case.',
        'cases':result}
    dest=base/'summaries';dest.mkdir(parents=True,exist_ok=True)
    (dest/'D10P_R1_initiation_comparison.json').write_text(json.dumps(summary,indent=2))
    print('SAVED',dest/'D10P_R1_initiation_comparison.json')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('selftest','run'),required=True)
    p.add_argument('--project',default='.')
    a=p.parse_args()
    run(Path(a.project).resolve(),a.stage)
if __name__=='__main__':main()
