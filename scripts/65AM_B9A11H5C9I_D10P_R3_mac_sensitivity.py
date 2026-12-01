#!/usr/bin/env python3
"""D10P-R3: review healthy trial-onset and +/-5% material sensitivities.
Reads the original D10P-R1 exported Abaqus/Explicit CSVs. No FE solve or neural
operator training is performed. Case-level training split is required later.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

TAG = 'H5C9I_D10P_R1'
OUT = 'H5C9I_D10P_R3'
PROPERTIES = ('E1', 'E2', 'G12', 'G13')
TRIAL_STRENGTHS = {'Tn_MPa': 20., 'Ts_MPa': 8., 'Tt_MPa': 8.}
DISP = 0.045  # pre-initiation comparison displacement, mm

def get_case(root, case):
    fn = root/'results'/TAG/'csv'/('H5C9I_D10P_R1_'+case+'_080_history.csv')
    if not fn.is_file():return None
    df = pd.read_csv(fn)
    needed={'displacement_mm','force_N','max_Q','x_at_peak_mm','z_at_peak_mm'}
    if not needed.issubset(df.columns):
        raise RuntimeError('Missing required fields in '+str(fn))
    if df.empty or not np.all(np.isfinite(df[['displacement_mm','force_N','max_Q']].to_numpy(float))):
        raise RuntimeError('Empty or invalid history '+str(fn))
    df=df.sort_values('displacement_mm').drop_duplicates('displacement_mm')
    return df

def interp(df, col, disp):
    x=df.displacement_mm.to_numpy(float)
    if disp<x[0] or disp>x[-1]:raise ValueError('Target displacement outside history range')
    return float(np.interp(disp,x,df[col].to_numpy(float)))

def onset(df):
    ix=np.flatnonzero(df.max_Q.to_numpy(float)>=1.)
    if not len(ix):return None
    j=int(ix[0]); a,b=df.iloc[max(0,j-1)],df.iloc[j]
    frac=0. if j==0 or b.max_Q==a.max_Q else float((1.-a.max_Q)/(b.max_Q-a.max_Q))
    frac=max(0.,min(1.,frac))
    return {'onset_disp_linear_mm':float(a.displacement_mm+frac*(b.displacement_mm-a.displacement_mm)),
            'onset_force_linear_N':float(a.force_N+frac*(b.force_N-a.force_N)),
            'first_recorded_above_threshold_mm':float(b.displacement_mm),
            'x_first_recorded_mm':float(b.x_at_peak_mm),'z_first_recorded_mm':float(b.z_at_peak_mm)}

def metrics(root,case,disp):
    df=get_case(root,case)
    if df is None:return None,None
    o=onset(df)
    m=dict(case=case,n_frames=int(len(df)),target_displacement_mm=disp,
           force_at_target_N=interp(df,'force_N',disp),
           Q_at_target=interp(df,'max_Q',disp),
           peak_Q=float(df.max_Q.max()),
           last_displacement_mm=float(df.displacement_mm.iloc[-1]),
           onset_disp_linear_mm=(o['onset_disp_linear_mm'] if o else None),
           onset_force_linear_N=(o['onset_force_linear_N'] if o else None),
           x_first_recorded_mm=(o['x_first_recorded_mm'] if o else None),
           z_first_recorded_mm=(o['z_first_recorded_mm'] if o else None))
    return m,df

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=['selftest','run'])
    parser.add_argument('--project',default='.')
    parser.add_argument('--target-displacement',type=float,default=DISP)
    a=parser.parse_args()
    root=Path(a.project).expanduser().resolve()
    if not 0.01<=a.target_displacement<=0.048:
        raise ValueError('Choose a pre-onset reference displacement between 0.01 and 0.048 mm')
    base={}
    hist={}
    for case in ('nx144_CENTER','nx192_CENTER'):
        m,d=metrics(root,case,a.target_displacement)
        if m is None:raise FileNotFoundError('Missing baseline history for '+case)
        if m['onset_disp_linear_mm'] is None:raise RuntimeError('No threshold crossing in '+case)
        base[case]=m;hist[case]=d
    # At the first threshold crossing nearly all Q arises from t_shear1.
    if a.stage=='selftest':
        print('D10P-R3 SELFTEST PASS: two healthy baselines, finite histories, trial onset present')
        for n,m in base.items():print(n,'Qpeak=',round(m['peak_Q'],4),'onset mm=',round(m['onset_disp_linear_mm'],6))
        return
    summary_dir=root/'results'/OUT/'summaries';plot_dir=root/'results'/OUT/'plots'
    summary_dir.mkdir(parents=True,exist_ok=True);plot_dir.mkdir(parents=True,exist_ok=True)
    rows=[];available=[];pending=[]
    for p in PROPERTIES:
        lo,ld=metrics(root,'nx144_'+p+'_LOW',a.target_displacement)
        hi,hd=metrics(root,'nx144_'+p+'_HIGH',a.target_displacement)
        if lo is None or hi is None:
            pending.append(p)
            if lo is not None or hi is not None:
                print('WARNING',p,'only one of LOW/HIGH is present; waiting for complete pair')
            continue
        available.append(p)
        b=base['nx144_CENTER']
        vals=[('force_N','force_at_target_N'),('max_Q','Q_at_target'),('onset_mm','onset_disp_linear_mm')]
        for label,k in vals:
            if lo[k] is None or hi[k] is None:continue
            central=(float(hi[k])-float(lo[k]))/0.10 # response per unit fractional change in parameter
            ref=float(b[k]);rel=central/ref if abs(ref)>1.e-12 else None
            rows.append(dict(property=p,metric=label,baseline=ref,low=float(lo[k]),high=float(hi[k]),
                derivative_per_fractional_property_change=central,
                normalized_sensitivity=rel,
                note='exploratory +/-5% finite difference, not inverse identifiability'))
        hist['nx144_'+p+'_LOW']=ld;hist['nx144_'+p+'_HIGH']=hd
    with (summary_dir/'D10P_R3_sensitivity.csv').open('w',newline='') as f:
        names=['property','metric','baseline','low','high','derivative_per_fractional_property_change','normalized_sensitivity','note']
        w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.6))
    for case in ('nx144_CENTER','nx192_CENTER'):
        df=hist[case]
        ax.plot(df.displacement_mm,df.max_Q,label=case)
    ax.axhline(1,color='black',ls='--',label='Trial threshold Q=1')
    ax.set_xlabel('Absolute imposed displacement (mm)');ax.set_ylabel('Maximum Q')
    ax.set_title('Healthy FE onset screen (no damage evolution)');ax.legend()
    fig.tight_layout();fig.savefig(plot_dir/'D10P_R3_01_baseline_Q.png',dpi=160);plt.close(fig)
    if available:
        fig,axs=plt.subplots(1,2,figsize=(11,4.1))
        for case in ('nx144_CENTER',)+tuple('nx144_'+p+'_'+s for p in available for s in ('LOW','HIGH')):
            df=hist[case]
            axs[0].plot(df.displacement_mm,df.force_N,label=case)
            axs[1].plot(df.displacement_mm,df.max_Q,label=case)
        axs[0].set(xlabel='Displacement (mm)',ylabel='Force (N)',title='Healthy force sensitivity')
        axs[1].axhline(1,color='black',ls='--')
        axs[1].set(xlabel='Displacement (mm)',ylabel='Maximum Q',title='Trial initiation sensitivity')
        axs[1].legend(loc='best',fontsize=7)
        fig.tight_layout();fig.savefig(plot_dir/'D10P_R3_02_parameter_perturbations.png',dpi=170);plt.close(fig)
    # Dimensionless sensitivity comparison: a 1% fractional change in property
    # changes an output by approximately normalized_sensitivity percent.
    if rows:
        sens=pd.DataFrame(rows)
        fig,axs=plt.subplots(1,3,figsize=(12,3.9))
        for ax,(metric,name) in zip(axs,[('force_N','Reaction force'),('max_Q','Initiation index Q'),('onset_mm','Onset displacement')]):
            sub=sens[sens.metric==metric]
            ax.bar(sub['property'].tolist(), sub['normalized_sensitivity'].to_numpy(float))
            ax.axhline(0,color='black',linewidth=.8)
            ax.set_ylabel('Normalized local sensitivity')
            ax.set_title(name)
        fig.tight_layout();fig.savefig(plot_dir/'D10P_R3_03_normalized_sensitivity.png',dpi=170);plt.close(fig)
    data={'stage':'H5C9I_D10P_R3','source':'D10P-R1 healthy Explicit CSVs','assumed_strengths_MPa':TRIAL_STRENGTHS,
          'preonset_target_displacement_mm':a.target_displacement,
          'baselines':base,'complete_perturbation_pairs':available,'pending_perturbation_pairs':pending,
          'limitations':['No damage evolution or experimentally calibrated initiation strength.',
                         'Mesh refined only along beam length, not across width.',
                         'Crossing is linearly interpolated between saved frames, not an exact event solve.',
                         'Finite differences are local sensitivities, not neural-operator training or identifiability.',
                         'Do not split train/test by snapshots from the same material case.',
                         'Longitudinal-through-thickness shear is governed by local ply G13; consider adding its perturbations.']}
    (summary_dir/'D10P_R3_sensitivity_summary.json').write_text(json.dumps(data,indent=2))
    print('D10P-R3 RUN PASS; pairs:',available,'pending:',pending,'results:',root/'results'/OUT)

if __name__=='__main__':main()
