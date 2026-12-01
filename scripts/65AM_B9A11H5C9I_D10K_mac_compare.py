import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TAG='H5C9I_D10K'
CASES=('nx192_original_energy','nx192_center_gauge','nx144_center_gauge','nx192_fine_step')

def table(path):
    if not path.is_file():raise FileNotFoundError('Missing '+str(path))
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows:raise RuntimeError('Empty CSV '+str(path))
    return rows

def vec(rows,k):
    try:return np.array([float(row[k]) for row in rows],dtype=float)
    except (KeyError,ValueError,TypeError) as e:raise RuntimeError('Invalid CSV field '+k+': '+str(e))

def series(root,case):
    job=TAG+'_'+case+'_050'
    rows=table(root/'results'/TAG/'csv'/(job+'_history.csv'))
    d={k:vec(rows,k) for k in ('U2_load_mm','RF2_load_N','ALLWK','ALLIE','ALLCCDW','ETOTAL',
                               'U3_width_even_mm','U3_width_odd_mm','max_CPRESS_MPa','raw_gap_pct',
                               'contact_work_pct','total_energy_residual_pct')}
    d['u']=np.abs(d['U2_load_mm']);d['f']=np.abs(d['RF2_load_N'])
    idx=np.argsort(d['u'])
    for k,v in d.items():
        if isinstance(v,np.ndarray):d[k]=v[idx]
    if abs(d['u'][-1]-.05)>1e-5:raise RuntimeError('Incomplete displacement '+case)
    d['case']=case
    return d

def d10j(root,nx):
    rows=table(root/'results'/'H5C9I_D10J'/'csv'/('D10J_nx%d_width_energy.csv'%nx))
    return np.abs(vec(rows,'U2_load_mm')),np.abs(vec(rows,'RF2_load_N'))

def displayname(case):return case.replace('nx','nx').replace('_',' ')

def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=175);plt.close(fig)
    print('PLOT',path)

def run(root,stage,cases):
    available={case:series(root,case) for case in cases}
    old={nx:d10j(root,nx) for nx in (144,192)}
    if stage=='selftest':
        print('SELFTEST PASS: cases',','.join(available))
        print('D10J reference histories present: nx144, nx192')
        return
    plots=root/'results'/TAG/'plots';plots.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,5))
    for nx,(u,f) in old.items():ax.plot(u,f,'--',label='D10J original nx%d'%nx,alpha=.65)
    for case,data in available.items():ax.plot(data['u'],data['f'],label=displayname(case))
    ax.set(xlabel='Imposed displacement |U2| (mm)',ylabel='Loading roller reaction |RF2| (N)',
           title='D10K: elastic three-point bending')
    ax.grid(alpha=.25);ax.legend(fontsize=8)
    save(fig,plots/'D10K_01_force_displacement.png')

    fig,ax=plt.subplots(figsize=(9,5))
    for case,data in available.items():ax.plot(data['u'],data['U3_width_even_mm'],label=displayname(case))
    ax.axvspan(.042,.046,alpha=.08)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='Width-even U3 (mm)',
           title='D10K: lateral motion at top center');ax.grid(alpha=.25);ax.legend(fontsize=8)
    save(fig,plots/'D10K_02_width_even_U3.png')

    fig,ax=plt.subplots(figsize=(9,5))
    for case,data in available.items():ax.plot(data['u'],data['raw_gap_pct'],label=displayname(case))
    ax.axvspan(.042,.046,alpha=.08)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='100(ALLWK–ALLIE)/|ALLWK| (%)',
           title='D10K: apparent work–internal energy gap');ax.grid(alpha=.25);ax.legend(fontsize=8)
    save(fig,plots/'D10K_03_raw_energy_gap.png')

    fig,ax=plt.subplots(figsize=(9,5))
    for case,data in available.items():ax.plot(data['u'],data['contact_work_pct'],label=displayname(case))
    ax.axvspan(.042,.046,alpha=.08)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='100|ALLCCDW|/|ALLWK| (%)',
           title='D10K: contact-constraint discontinuity work');ax.grid(alpha=.25);ax.legend(fontsize=8)
    save(fig,plots/'D10K_04_contact_constraint_work.png')

    fig,ax=plt.subplots(figsize=(9,5))
    for case,data in available.items():ax.plot(data['u'],data['total_energy_residual_pct'],label=displayname(case))
    ax.axvspan(.042,.046,alpha=.08)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='100|ETOTAL|/|ALLWK| (%)',
           title='D10K: full Abaqus energy balance residual');ax.grid(alpha=.25);ax.legend(fontsize=8)
    save(fig,plots/'D10K_05_total_energy_balance.png')

    output=[]
    for case,data in available.items():
        force=data['f'];u=data['u'];delta=np.diff(force)
        inevent=(u>=.041)&(u<=.046)
        output.append(dict(case=case,final_force_N=float(force[-1]),final_work_Nmm=float(data['ALLWK'][-1]),
             final_internal_energy_Nmm=float(data['ALLIE'][-1]),final_ALLCCDW_Nmm=float(data['ALLCCDW'][-1]),
             final_ETOTAL_Nmm=float(data['ETOTAL'][-1]),final_raw_gap_pct=float(data['raw_gap_pct'][-1]),
             final_contact_work_pct=float(data['contact_work_pct'][-1]),
             final_total_residual_pct=float(data['total_energy_residual_pct'][-1]),
             event_max_abs_even_U3_mm=float(np.max(np.abs(data['U3_width_even_mm'][inevent]))) if inevent.any() else None,
             negative_force_increments=int(np.sum(delta<-1e-4)),
             min_force_increment_N=float(np.min(delta)) if len(delta) else 0.))
    outroot=root/'results'/TAG/'summaries';outroot.mkdir(parents=True,exist_ok=True)
    with (outroot/'D10K_case_comparison.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(output[0].keys()));wr.writeheader();wr.writerows(output)
    m={x['case']:x for x in output}
    notes={
      'baseline_repeat_difference_pct_vs_original_nx192':None,
      'center_gauge_nx144_vs_nx192_force_difference_pct':None,
      'interpretation':'Do not treat apparent ALLWK minus ALLIE as total energy imbalance; use ETOTAL and ALLCCDW. Gauge test is diagnostic, not proof of the correct physical boundary conditions.'}
    if 'nx192_original_energy' in m:
        oldf=old[192][1][-1];newf=m['nx192_original_energy']['final_force_N']
        notes['baseline_repeat_difference_pct_vs_original_nx192']=100*abs(newf-oldf)/max(abs(oldf),1e-12)
    if 'nx144_center_gauge' in m and 'nx192_center_gauge' in m:
        a=m['nx144_center_gauge']['final_force_N'];b=m['nx192_center_gauge']['final_force_N']
        notes['center_gauge_nx144_vs_nx192_force_difference_pct']=100*abs(a-b)/max(abs(b),1e-12)
    (outroot/'D10K_decision.json').write_text(json.dumps({'cases':output,'comparisons':notes},indent=2))
    print('COMPARISON',json.dumps(notes,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',default='.')
    p.add_argument('--stage',required=True,choices=['selftest','run'])
    p.add_argument('--cases',default='nx192_original_energy,nx192_center_gauge,nx144_center_gauge')
    a=p.parse_args();cases=[c.strip() for c in a.cases.split(',') if c.strip()]
    if any(c not in CASES for c in cases) or not cases:raise RuntimeError('Unknown case')
    run(Path(a.project).resolve(),a.stage,cases)
if __name__=='__main__':main()
