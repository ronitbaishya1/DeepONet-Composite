from __future__ import print_function
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OLD='H5C9I_D10M_nx192_T030_H034_050'
NEW='H5C9I_D10N_nx144_T030_H034_050'

def read(path):
    if not path.is_file():raise RuntimeError('Missing '+str(path))
    with path.open(newline='') as f:return list(csv.DictReader(f))

def a(rows,key):
    if key not in rows[0]:raise RuntimeError('Missing column '+key)
    return np.array([float(r[key]) if r[key] not in ('',None) else np.nan for r in rows],dtype=float)

def inspect(root,tag,job):
    folder=root/'results'/tag
    hist=read(folder/'csv'/(job+'_history.csv'))
    field=read(folder/'csv'/(job+'_field.csv'))
    auditpath=folder/'summaries'/(job+'_audit.json')
    if not auditpath.is_file():raise RuntimeError('Missing ODB audit '+str(auditpath))
    audit=json.loads(auditpath.read_text())
    h={k:a(hist,k) for k in ('time_s','imposed_displacement_mm','force_N','ALLIE','ALLKE','ALLWK','ETOTAL')}
    f={k:a(field,k) for k in ('time_s','RF2_sum_N','RF2_load_N','max_CPRESS_MPa','positive_CPRESS_nodes','U3_width_even_mm')}
    if len(hist)<100 or len(field)<30:raise RuntimeError('Not enough ODB output frames')
    if h['time_s'][-1]<.0339 or f['time_s'][-1]<.0339:
        raise RuntimeError('ODB did not complete 0.034s hold')
    if not np.isfinite(h['force_N']).all() or not np.isfinite(h['imposed_displacement_mm']).all():
        raise RuntimeError('Nonfinite force/displacement series')
    if np.any(np.diff(h['time_s'])<=0) or np.any(np.diff(f['time_s'])<=0):
        raise RuntimeError('Non-increasing sample times')
    u=abs(h['imposed_displacement_mm'][-1]);e=h['ALLIE'][-1]
    if not (.049<=u<=.051):raise RuntimeError('Unexpected final RP displacement')
    if f['positive_CPRESS_nodes'][-1]<1:raise RuntimeError('No final contact pressure')
    last=h['time_s']>=.033
    hold=f['time_s']>=.033
    if np.sum(last)<8 or np.sum(hold)<3:raise RuntimeError('Hold sampling is insufficient')
    fr=h['force_N'][last];fieldmax=np.nanmax(abs(f['RF2_sum_N'][hold])/np.maximum(abs(f['RF2_load_N'][hold]),1e-8))
    finalfield=float(100*abs(f['RF2_sum_N'][-1])/max(abs(f['RF2_load_N'][-1]),1e-8))
    report={
      'job':job,'source':'Abaqus/Explicit ODB exports',
      'final_U2_measured_mm':float(u),'U2_offset_from_prescribed_0p05_mm':float(u-.05),
      'force_final_N':float(h['force_N'][-1]),
      'force_last_1ms_mean_N':float(np.mean(fr)),
      'force_last_1ms_range_N':float(np.ptp(fr)),
      'force_last_1ms_range_pct':float(100*np.ptp(fr)/max(np.mean(fr),1e-8)),
      'RF2_imbalance_final_pct':finalfield,
      'RF2_imbalance_max_last_1ms_pct':float(fieldmax*100),
      'KE_IE_final_pct':float(100*h['ALLKE'][-1]/max(abs(e),1e-8)),
      'ETOTAL_final_work_pct':float(100*abs(h['ETOTAL'][-1])/max(abs(h['ALLWK'][-1]),1e-8)),
      'last_contact_pressure_MPa':float(f['max_CPRESS_MPa'][-1]),
      'last_positive_pressure_nodes':int(f['positive_CPRESS_nodes'][-1]),
    }
    return h,f,report

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','run']);p.add_argument('--project',default='.')
    args=p.parse_args();root=Path(args.project).resolve()
    h144,f144,r144=inspect(root,'H5C9I_D10N',NEW)
    h192,f192,r192=inspect(root,'H5C9I_D10M',OLD)
    uend=min(abs(h144['imposed_displacement_mm'][-1]),abs(h192['imposed_displacement_mm'][-1]))
    # Compare on common achieved-displacement interval, not the prescribed nominal endpoint.
    dis=np.linspace(.01, min(.05,uend),150)
    def interp_force(h):
        mask=(h['time_s']<=.0300001)
        u=np.abs(h['imposed_displacement_mm'][mask]);force=h['force_N'][mask]
        ind=np.argsort(u);uu,idx=np.unique(u[ind],return_index=True)
        if uu[-1]<dis[-1]-1e-6:raise RuntimeError('Ramp does not reach comparison displacement')
        return np.interp(dis,uu,force[ind][idx])
    curve144=interp_force(h144);curve192=interp_force(h192)
    mesh_err=100*abs(r144['force_last_1ms_mean_N']-r192['force_last_1ms_mean_N'])/abs(r192['force_last_1ms_mean_N'])
    curve_err=100*np.sqrt(np.mean((curve144-curve192)**2))/max(np.sqrt(np.mean(curve192**2)),1e-8)
    px_err=100*abs(r144['last_contact_pressure_MPa']-r192['last_contact_pressure_MPa'])/r192['last_contact_pressure_MPa']
    summary={'scope':'Two-mesh, matched ramp-and-hold quasi-static Explicit elastic contact; no damage or delamination',
      'nx144':r144,'nx192_reference':r192,'common_curve_range_mm':[float(dis[0]),float(dis[-1])],
      'held_force_mesh_difference_pct_reference_nx192':float(mesh_err),
      'ramp_curve_rms_relative_difference_pct':float(curve_err),
      'peak_CPRESS_final_difference_pct_reference_nx192':float(px_err),
      'initial_gate':{'force_mesh_below_2pct':bool(mesh_err<2),
         'both_energy_drift_below_1pct':bool(max(r144['ETOTAL_final_work_pct'],r192['ETOTAL_final_work_pct'])<1),
         'both_ke_ie_below_5pct':bool(max(r144['KE_IE_final_pct'],r192['KE_IE_final_pct'])<5),
         'both_last_ms_force_range_below_1pct':bool(max(r144['force_last_1ms_range_pct'],r192['force_last_1ms_range_pct'])<1),
         'both_final_RP_balance_below_1pct':bool(max(r144['RF2_imbalance_final_pct'],r192['RF2_imbalance_final_pct'])<1)},
      'caution':'Two meshes are insufficient to prove spatial convergence. The prescribed 0.05 mm and measured final RP displacement can differ.'}
    print(json.dumps(summary,indent=2))
    if args.stage=='selftest':return
    target=root/'results'/'H5C9I_D10N';plot=target/'plots';out=target/'summaries';plot.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    (out/'D10N_matched_mesh_comparison.json').write_text(json.dumps(summary,indent=2))
    with (out/'D10N_mesh_comparison.csv').open('w',newline='') as fp:
        keys=['mesh','mean_force_last_1ms_N','range_force_last_1ms_N','max_force_imbalance_last_1ms_pct','final_CP_MPa','final_U2_measured_mm','final_KE_IE_pct','final_energy_drift_pct']
        wr=csv.DictWriter(fp,fieldnames=keys);wr.writeheader()
        for nx,r in [(144,r144),(192,r192)]:
            wr.writerow(dict(zip(keys,[nx,r['force_last_1ms_mean_N'],r['force_last_1ms_range_N'],r['RF2_imbalance_max_last_1ms_pct'],r['last_contact_pressure_MPa'],r['final_U2_measured_mm'],r['KE_IE_final_pct'],r['ETOTAL_final_work_pct']])))
    def save(fig,name):
        fig.tight_layout();fig.savefig(plot/name,dpi=175);plt.close(fig);print('Saved:',name)
    fig,ax=plt.subplots(figsize=(7.5,4.3))
    ax.plot(dis,curve144,label='nx144 ramp + hold')
    ax.plot(dis,curve192,label='nx192 ramp + hold')
    ax.set(xlabel='Achieved load RP |U2| (mm)',ylabel='Loading reaction force (N)',title='D10N: matched Explicit force-displacement');ax.legend();save(fig,'D10N_01_matched_force_displacement.png')
    fig,ax=plt.subplots(figsize=(7.5,4.3))
    for nx,h in [(144,h144),(192,h192)]:
        mask=h['time_s']>=.029;ax.plot(h['time_s'][mask],h['force_N'][mask],label='nx%d'%nx)
    ax.axvline(.030,ls='--',color='gray',lw=1);ax.set(xlabel='Time (s)',ylabel='Load force (N)',title='D10N: matched 4 ms hold');ax.legend();save(fig,'D10N_02_force_hold.png')
    fig,ax=plt.subplots(figsize=(7.5,4.3))
    for nx,f in [(144,f144),(192,f192)]:
        mask=f['time_s']>=.025
        ax.plot(f['time_s'][mask],100*np.abs(f['RF2_sum_N'][mask])/np.maximum(abs(f['RF2_load_N'][mask]),1e-8),label='nx%d'%nx)
    ax.axvline(.030,ls='--',color='gray',lw=1);ax.set(xlabel='Time (s)',ylabel='Abs RP reaction imbalance (%)',title='D10N: balance through hold');ax.legend();save(fig,'D10N_03_reaction_balance.png')
    fig,ax=plt.subplots(figsize=(7.5,4.3))
    for nx,f in [(144,f144),(192,f192)]:
        mask=f['time_s']>=.025
        ax.plot(f['time_s'][mask],f['max_CPRESS_MPa'][mask],label='nx%d'%nx)
    ax.axvline(.030,ls='--',color='gray',lw=1);ax.set(xlabel='Time (s)',ylabel='Maximum nodal CPRESS (MPa)',title='D10N: contact pressure (local metric)');ax.legend();save(fig,'D10N_04_contact_pressure.png')
if __name__=='__main__':main()
