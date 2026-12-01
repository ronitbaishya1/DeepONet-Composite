import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TAG='H5C9I_D10L'
CASES=('nx144_T010','nx192_T010','nx192_T030')

def load(path):
    if not path.is_file():raise FileNotFoundError('Missing '+str(path)+'; copy D10L Windows csv/ folder to Mac')
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise RuntimeError('Empty '+str(path))
    return rows

def col(rows,key):
    try:return np.array([float(r[key]) if r.get(key) not in ('',None) else np.nan for r in rows],float)
    except (KeyError,ValueError) as exc:raise RuntimeError('Bad CSV column '+key+': '+str(exc))

def read_case(project,case):
    job=TAG+'_'+case+'_050'
    folder=project/'results'/TAG/'csv'
    h=load(folder/(job+'_history.csv'))
    f=load(folder/(job+'_field.csv'))
    u=np.abs(col(h,'imposed_displacement_mm'));rf=col(h,'force_N')
    idx=np.argsort(u);u=u[idx];rf=rf[idx]
    u,i=np.unique(u,return_index=True);rf=rf[i]
    if u[-1]<.0490 or not np.isfinite(rf).all():raise RuntimeError('Incomplete/nonfinite force for '+case)
    ka=col(h,'KE_over_IE_pct');res=col(h,'ETOTAL')
    ie=col(h,'ALLIE');ke=col(h,'ALLKE');wk=col(h,'ALLWK')
    t=col(h,'time_s')
    cp=col(f,'max_CPRESS_MPa');xf=np.array([float(r['time_s']) for r in f])
    xx=np.abs(col(f,'U3_width_even_mm'))
    if not np.isfinite(ie[-1]) or ie[-1]<=0:raise RuntimeError('Invalid final ALLIE for '+case)
    if not np.isfinite(wk[-1]) or abs(wk[-1])<1e-6:raise RuntimeError('Invalid external work for '+case)
    mask=np.abs(col(h,'imposed_displacement_mm'))>=.01
    maxratio=float(np.nanmax(ka[mask])) if np.isfinite(ka[mask]).any() else None
    maxdrift=float(np.nanmax(np.abs(res[mask]))/abs(wk[-1])*100.) if np.isfinite(res[mask]).any() else None
    metric={'case':case,'final_force_N':float(rf[-1]),'max_KE_IE_percent_after_0p01mm':maxratio,
      'final_ETOTAL_percent_of_final_work':float(abs(res[-1])/abs(wk[-1])*100.),
      'max_ETOTAL_percent_of_final_work_after_0p01mm':maxdrift,
      'max_CPRESS_MPa':float(np.nanmax(cp)) if np.isfinite(cp).any() else None,
      'field_pressure_available':bool(np.isfinite(cp).any()),
      'end_U_mm':float(u[-1])}
    return {'case':case,'metric':metric,'u':u,'rf':rf,'t':t,'ke':ke,'ie':ie,'wk':wk,'ka':ka,
            'res':res,'xf':xf,'cp':cp,'width_even':xx}

def percent_difference(a,b):return abs(a-b)/max(abs(b),1e-10)*100.
def curve_rmse(a,b):
    x=np.linspace(.005,.05,100)
    aa=np.interp(x,a['u'],a['rf']);bb=np.interp(x,b['u'],b['rf'])
    return float(100*np.sqrt(np.mean((aa-bb)**2))/max(np.mean(np.abs(bb)),1e-8))

def save(fig,p):
    fig.tight_layout();fig.savefig(p,dpi=170);plt.close(fig)
    print('PLOT',p)

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',default='.')
    p.add_argument('--stage',choices=['selftest','run'],required=True)
    p.add_argument('--cases',default='nx144_T010,nx192_T010')
    a=p.parse_args();sel=[x.strip() for x in a.cases.split(',') if x.strip()]
    if not sel or any(x not in CASES for x in sel):raise RuntimeError('Cases: '+','.join(CASES))
    project=Path(a.project).resolve()
    groups={key:read_case(project,key) for key in sel}
    for key,data in groups.items():
        s=data['metric']
        print('PASS',key,'force_N',round(s['final_force_N'],4),
              'max KE/IE %',s['max_KE_IE_percent_after_0p01mm'],
              'ETOTAL/finalWK %',round(s['final_ETOTAL_percent_of_final_work'],5))
    if a.stage=='selftest':return
    out=project/'results'/TAG;pl=out/'plots';pl.mkdir(parents=True,exist_ok=True)
    summary=out/'summaries';summary.mkdir(parents=True,exist_ok=True)
    order=[groups[k] for k in sel]
    fig,ax=plt.subplots(figsize=(8,5))
    for d in order:ax.plot(d['u'],d['rf'],label='Explicit '+d['case'])
    # Optional Standard reference from earlier D10K, when available.
    for case,label in [('nx144_center_gauge','Standard nx144'),('nx192_center_gauge','Standard nx192')]:
        old=project/'results'/'H5C9I_D10K'/'csv'/('H5C9I_D10K_'+case+'_050_history.csv')
        if old.is_file():
            vals=load(old);ux=np.abs(col(vals,'U2_load_mm'));ff=np.abs(col(vals,'RF2_load_N'))
            idx=np.argsort(ux);ax.plot(ux[idx],ff[idx],'--',linewidth=1.2,label=label)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='Load magnitude (N)',title='D10L: Load-displacement')
    ax.legend(fontsize=8);ax.grid(alpha=.25)
    save(fig,pl/'D10L_01_force_displacement.png')
    fig,ax=plt.subplots(figsize=(8,5))
    for d in order:ax.plot(d['t'],d['ka'],label=d['case'])
    ax.axhline(5,linestyle='--',label='Initial 5% screening target')
    ax.set(xlabel='Time (s)',ylabel='ALLKE / ALLIE (%)',title='D10L: Kinetic/internal energy')
    ax.legend(fontsize=8);ax.grid(alpha=.25)
    save(fig,pl/'D10L_02_kinetic_energy_ratio.png')
    fig,ax=plt.subplots(figsize=(8,5))
    for d in order:
        denom=max(abs(d['wk'][-1]),1e-8)
        ax.plot(d['t'],100*d['res']/denom,label=d['case'])
    ax.axhline(1,linestyle='--',alpha=.6);ax.axhline(-1,linestyle='--',alpha=.6)
    ax.set(xlabel='Time (s)',ylabel='ETOTAL / |final ALLWK| (%)',title='D10L: Signed energy drift')
    ax.legend(fontsize=8);ax.grid(alpha=.25)
    save(fig,pl/'D10L_03_total_energy_balance.png')
    if any(np.isfinite(d['cp']).any() for d in order):
        fig,ax=plt.subplots(figsize=(8,5))
        for d in order:
            if np.isfinite(d['cp']).any():ax.plot(d['xf'],d['cp'],label=d['case'])
        ax.set(xlabel='Time (s)',ylabel='Peak nodal CPRESS (MPa)',title='D10L: Contact-pressure diagnostic')
        ax.legend(fontsize=8);ax.grid(alpha=.25)
        save(fig,pl/'D10L_04_contact_pressure.png')
    metrics={key:v['metric'] for key,v in groups.items()}
    comparisons={}
    if 'nx144_T010' in groups and 'nx192_T010' in groups:
        a1,b1=groups['nx144_T010'],groups['nx192_T010']
        comparisons['nx144_vs_nx192']={'final_force_diff_pct':percent_difference(a1['rf'][-1],b1['rf'][-1]),
           'full_curve_RMS_percent':curve_rmse(a1,b1)}
    if 'nx192_T010' in groups and 'nx192_T030' in groups:
        a1,b1=groups['nx192_T010'],groups['nx192_T030']
        comparisons['rate_sensitivity_nx192']={'final_force_diff_pct':percent_difference(a1['rf'][-1],b1['rf'][-1]),
           'full_curve_RMS_percent':curve_rmse(a1,b1)}
    qc={key:{'kinetic_energy_below_5pct':(m['max_KE_IE_percent_after_0p01mm'] is not None and m['max_KE_IE_percent_after_0p01mm']<5),
             'energy_drift_below_1pct':(m['max_ETOTAL_percent_of_final_work_after_0p01mm'] is not None and m['max_ETOTAL_percent_of_final_work_after_0p01mm']<1)}
        for key,m in metrics.items()}
    report={'metrics':metrics,'comparisons':comparisons,'screening':qc,
            'acceptance':'PROVISIONAL ONLY. Needs low kinetic energy, energy balance, mesh and loading-rate checks.',
            'note':'No material damage. Density values are provisional. Peak CPRESS need not converge with global force.'}
    (summary/'D10L_comparison.json').write_text(json.dumps(report,indent=2))
    with (summary/'D10L_summary.csv').open('w',newline='') as f:
        cols=['case','final_force_N','max_KE_IE_percent_after_0p01mm','final_ETOTAL_percent_of_final_work','max_ETOTAL_percent_of_final_work_after_0p01mm','max_CPRESS_MPa']
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(metrics.values())
    print('SUMMARY',summary/'D10L_comparison.json')
    for key,val in comparisons.items():print('COMPARE',key,val)

if __name__=='__main__':main()
