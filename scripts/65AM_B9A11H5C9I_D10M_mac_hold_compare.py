from __future__ import print_function
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OLD='H5C9I_D10L_nx192_T030_050'
NEW='H5C9I_D10M_nx192_T030_H034_050'

def load(path):
    if not path.is_file():raise RuntimeError('Missing '+str(path))
    with path.open(newline='') as f:return list(csv.DictReader(f))

def array(rows,key):return np.asarray([float(r[key]) if r.get(key) not in (None,'') else float('nan') for r in rows],dtype=float)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','run'],required=True);p.add_argument('--project',default='.')
    a=p.parse_args();root=Path(a.project).resolve()
    op=root/'results'/'H5C9I_D10L'/'csv';npth=root/'results'/'H5C9I_D10M'/'csv'
    old=load(op/(OLD+'_history.csv'));new=load(npth/(NEW+'_history.csv'));field=load(npth/(NEW+'_field.csv'))
    oldfield=load(op/(OLD+'_field.csv'))
    for rows,keys in [(old,['time_s','force_N','imposed_displacement_mm']),
                      (new,['time_s','force_N','imposed_displacement_mm','ALLIE','ALLKE','ALLWK','ETOTAL']),
                      (field,['time_s','RF2_sum_N','RF2_load_N','max_CPRESS_MPa'])]:
        for k in keys:array(rows,k)
    if len(new)<100 or len(field)<40:raise RuntimeError('Insufficient D10M frames')
    times=array(new,'time_s');uu=np.abs(array(new,'imposed_displacement_mm'));ff=array(new,'force_N')
    if times[-1]<.0339:raise RuntimeError('Hold simulation did not reach 0.034 s')
    if abs(uu[-1]-.05)>.001:raise RuntimeError('Unexpected final imposed U2')
    ft=array(field,'time_s');res=array(field,'RF2_sum_N');fl=np.abs(array(field,'RF2_load_N'))
    lastmax=np.maximum(fl,1e-6);imb=100*np.abs(res)/lastmax
    holdmask=times>=.0305
    holdf=ff[holdmask]
    if len(holdf)<10:raise RuntimeError('Hold history has too few samples')
    trailing=times>=.033
    steady=ff[trailing];pk=np.max(ff[np.logical_and(times>=.029, times<=.030)])
    ep=float(ff[-1]);late_mean=float(np.mean(steady));late_range=float(np.ptp(steady))
    holdfield=ft>=.0305
    latefield=ft>=.033
    outcome={'source':'Actual D10M Abaqus ODB exports',
       'baseline_d10l_last_force_N':float(old[-1]['force_N']),
       'baseline_d10l_penultimate_force_N':float(old[-2]['force_N']),
       'baseline_d10l_last_reaction_imbalance_N':float(oldfield[-1]['RF2_sum_N']),
       'D10M_force_at_load_end_N':float(np.interp(.03,times,ff)),
       'D10M_hold_final_force_N':ep,
       'D10M_last_1ms_mean_force_N':late_mean,
       'D10M_last_1ms_force_range_N':late_range,
       'D10M_max_abs_final_1ms_deviation_percent':float(100*np.max(np.abs(steady-late_mean))/max(abs(late_mean),1e-10)),
       'D10M_final_reaction_imbalance_N':float(res[-1]),
       'D10M_final_reaction_imbalance_percent_of_load':float(imb[-1]),
       'D10M_max_imbalance_percent_during_hold':float(np.max(imb[holdfield])),
       'D10M_max_imbalance_percent_last_1ms':float(np.max(imb[latefield])),
       'D10M_final_kinetic_to_internal_percent':float(100*float(new[-1]['ALLKE'])/float(new[-1]['ALLIE'])),
       'D10M_final_energy_drift_percent_of_work':float(100*abs(float(new[-1]['ETOTAL']))/max(abs(float(new[-1]['ALLWK'])),1e-10)),
       'D10M_final_displacement_mm':float(uu[-1]),
       'limitations':'Abaqus/Explicit dynamic force sums require careful evaluation of all support/load forces and inertia; no damage.'}
    if a.stage=='selftest':print('SELFTEST PASS:',len(old),'old history,',len(new),'hold history,',len(field),'field frames');return
    out=root/'results'/'H5C9I_D10M';plot=out/'plots';plot.mkdir(parents=True,exist_ok=True)
    summary=out/'summaries';summary.mkdir(parents=True,exist_ok=True)
    (summary/'D10M_hold_audit.json').write_text(json.dumps(outcome,indent=2))
    def save(fig,name):
        fig.tight_layout();fig.savefig(plot/name,dpi=170);plt.close(fig);print('PLOT',name)
    fig,ax=plt.subplots(figsize=(8,4.5));
    ot=array(old,'time_s');of=array(old,'force_N');subset=ot>=.028
    ax.plot(ot[subset],of[subset],label='D10L slow original (ends 0.030s)',marker='o',ms=2)
    subset=times>=.028;ax.plot(times[subset],ff[subset],label='D10M slow + hold',marker='.',ms=2)
    ax.axvline(.030,color='gray',ls='--',lw=1);ax.set(xlabel='Time (s)',ylabel='Load RF2 magnitude (N)',title='D10M: end of ramp and hold');ax.legend();save(fig,'D10M_01_end_event_and_hold.png')
    fig,ax=plt.subplots(figsize=(8,4.5));
    ax.plot(ft,imb,label='|sum RP RF2| / |load RP RF2|');ax.axvline(.03,color='gray',ls='--',lw=1)
    ax.set(xlabel='Time (s)',ylabel='Reaction imbalance (%)',title='D10M: support/load force balance');ax.legend();save(fig,'D10M_02_reaction_balance.png')
    fig,ax=plt.subplots(figsize=(8,4.5));
    energy=array(new,'ALLIE');ke=array(new,'ALLKE');drift=np.abs(array(new,'ETOTAL'))
    ax.plot(times,100*ke/np.maximum(energy,1e-6),label='ALLKE / ALLIE (%)');ax.plot(times,100*drift/max(abs(float(new[-1]['ALLWK'])),1e-9),label='|ETOTAL| / final ALLWK (%)')
    ax.axvline(.03,color='gray',ls='--',lw=1);ax.set(xlabel='Time (s)',ylabel='Energy ratios (%)',title='D10M: hold energy (zoom after engagement)',xlim=(.005,.034));ax.legend();save(fig,'D10M_03_energies.png')
    fig,ax=plt.subplots(figsize=(8,4.5));
    p=array(field,'max_CPRESS_MPa');ax.plot(ft,p,label='Maximum beam CPRESS',marker='.',ms=2)
    ax.axvline(.03,color='gray',ls='--',lw=1);ax.set(xlabel='Time (s)',ylabel='Peak contact pressure (MPa)',title='D10M: pressure during hold',xlim=(.025,.034));ax.legend();save(fig,'D10M_04_contact_pressure_hold.png')
    print(json.dumps(outcome,indent=2))

if __name__=='__main__':main()
