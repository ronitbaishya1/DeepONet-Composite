import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STEP='H5C9I_D10D_R3'
JOBS={
    '0.010 mm':'H5C9I_D10D_R3_nx48_gauge_010',
    '0.050 mm':'H5C9I_D10D_R3_nx48_gauge_050',
}


def read_csv(path):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)<2:raise RuntimeError('Not enough frames: '+str(path))
    return rows


def series(rows,key):
    out=[]
    for r in rows:
        try:out.append(float(r[key]))
        except (TypeError,ValueError,KeyError):out.append(np.nan)
    return np.asarray(out,dtype=float)


def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=180)
    plt.close(fig)
    print('PLOT',path)


def run(root):
    out=root/'results'/STEP
    csvdir=out/'csv';plots=out/'plots';sums=out/'summaries'
    for d in (csvdir,plots,sums):d.mkdir(parents=True,exist_ok=True)
    histories={}
    for key,name in JOBS.items():
        path=csvdir/(name+'_history.csv')
        if not path.exists():
            print('NOT AVAILABLE:',path)
            continue
        data=read_csv(path)
        u=np.abs(series(data,'RP_LOAD_U2_mm'))
        f=np.abs(series(data,'RP_LOAD_RF2_N'))
        p=series(data,'max_CPRESS_MPa')
        if not np.isfinite(u).all() or not np.isfinite(f).all():
            raise RuntimeError('Nonfinite displacement/reaction: '+str(path))
        if u[-1]<1e-6:raise RuntimeError('Final displacement nearly zero: '+str(path))
        histories[key]=(data,u,f,p)
    if not histories:
        print('Copy completed Abaqus CSV(s) into',csvdir)
        return

    r2file=root/'results'/'H5C9I_D10D_R2'/'csv'/'H5C9I_D10D_R2_n2s_gauge_probe_audit.csv'
    r2=None
    if r2file.exists():
        d=read_csv(r2file)
        r2=(np.abs(series(d,'RP_LOAD_U2_mm')),np.abs(series(d,'RP_LOAD_RF2_N')))

    fig,ax=plt.subplots(figsize=(9,5.5))
    if r2 is not None:ax.plot(*r2,'k--',label='R2 accepted 0.005 mm probe',linewidth=1.8)
    for label,(_,u,f,_) in histories.items():ax.plot(u,f,label='R3 '+label,linewidth=1.9)
    ax.set(xlabel='Loading displacement |U2| (mm)',ylabel='Reaction |RF2| (N)',
           title='D10D-R3: load transfer at longer deflection')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10D_R3_01_load_deflection.png')

    fig,ax=plt.subplots(figsize=(9,5.5))
    for label,(_,u,_,p) in histories.items():ax.plot(u,p,label='R3 '+label,linewidth=1.9)
    ax.set(xlabel='Loading displacement |U2| (mm)',ylabel='Maximum CPRESS (MPa)',
           title='D10D-R3: contact pressure throughout loading')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10D_R3_02_contact_pressure.png')

    fig,ax=plt.subplots(figsize=(9,5.5))
    for label,(rows,u,f,_) in histories.items():
        residual=np.abs(series(rows,'RF2_sum_N'))
        relative=100*residual/np.maximum(f,1e-6)
        relative[0]=np.nan
        ax.plot(u,relative,label='R3 '+label,linewidth=1.9)
    ax.set(xlabel='Loading displacement |U2| (mm)',ylabel='3-RP force imbalance / |load| (%)',
           title='D10D-R3: vertical equilibrium diagnostic')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10D_R3_03_force_balance.png')

    fig,ax=plt.subplots(figsize=(9,5.5))
    for label,(rows,u,f,_) in histories.items():
        g=np.abs(series(rows,'RF3_gauge_node49_N'))
        ax.plot(u,100*g/np.maximum(f,1e-6),label='R3 '+label,linewidth=1.9)
    ax.set(xlabel='Loading displacement |U2| (mm)',ylabel='Gauge reaction / |load| (%)',
           title='D10D-R3: unintended force from extra U3 restraint')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10D_R3_04_gauge_reaction_ratio.png')

    fig,ax=plt.subplots(figsize=(9,5.5))
    for label,(rows,u,_,_) in histories.items():
        drift=series(rows,'max_abs_U3_beam_mm')
        ax.plot(u,drift,label='R3 '+label,linewidth=1.9)
    ax.set(xlabel='Loading displacement |U2| (mm)',ylabel='Max |U3| in beam (mm)',
           title='D10D-R3: transverse displacement (possible twist)')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10D_R3_05_out_of_plane_motion.png')

    fig,ax=plt.subplots(figsize=(9,5.5))
    for label,(_,u,f,_) in histories.items():
        k=np.full(u.shape,np.nan)
        mask=u>max(1e-5,u[-1]*0.001)
        k[mask]=f[mask]/u[mask]
        ax.plot(u,k,label='R3 '+label,linewidth=1.9)
    ax.set(xlabel='Loading displacement |U2| (mm)',ylabel='Secant |RF2| / |U2| (N/mm)',
           title='D10D-R3: incremental stiffness evolution')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10D_R3_06_secant_stiffness.png')

    summary={}
    for label,(rows,u,f,p) in histories.items():
        last=rows[-1]
        val=dict(
            final_deflection_mm=float(u[-1]),
            final_load_N=float(f[-1]),
            final_secant_stiffness_N_per_mm=float(f[-1]/u[-1]),
            final_max_pressure_MPa=float(p[-1]) if np.isfinite(p[-1]) else None,
            final_force_imbalance_N=float(abs(float(last['RF2_sum_N']))),
            final_gauge_reaction_N=float(abs(float(last['RF3_gauge_node49_N']))),
            final_max_out_of_plane_motion_mm=float(last['max_abs_U3_beam_mm']),
        )
        val['force_imbalance_percent']=100*val['final_force_imbalance_N']/max(f[-1],1e-12)
        val['gauge_reaction_percent']=100*val['final_gauge_reaction_N']/max(f[-1],1e-12)
        val['contact_positive_at_final']=bool(np.isfinite(p[-1]) and p[-1]>0)
        val['force_equilibrium_under_1_percent']=bool(val['force_imbalance_percent']<1)
        summary[label]=val
        print(label,':',json.dumps(val,indent=2))
    (sums/'D10D_R3_comparison.json').write_text(json.dumps(summary,indent=2))
    print('OUTPUTS SAVED TO:',out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','run'],default='run')
    p.add_argument('--project',default='.')
    a=p.parse_args()
    if a.stage=='selftest':
        assert len(JOBS)==2
        assert STEP.endswith('_R3')
        print('SELFTEST PASS')
    else:run(Path(a.project).expanduser().resolve())

if __name__=='__main__':main()
