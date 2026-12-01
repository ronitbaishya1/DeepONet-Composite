#!/usr/bin/env python3
"""R5C: analyze existing R5B oracle cut reactions/energy/time. No FE-NO claim.
All commands are supplied in chat; no README needed.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

TAG='H5C9I_D10P_R5C'
R5B='H5C9I_D10P_R5B'


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def selftest():
    a=np.array([0.,1.,2.]);b=np.array([0.,2.,4.])
    assert np.isclose(np.trapezoid(b,a),4.)
    d=pd.DataFrame([{'case':'X','time_s':0.,'FX_N':0.},{'case':'X','time_s':1.,'FX_N':1.}])
    assert len(d.groupby('case'))==1
    print('R5C SELFTEST PASS: plotting and integration utilities')


def find_csv(root,name):
    f=root/'results'/TAG/'csv'/name
    require(f.is_file(), 'Missing transferred Windows file: '+str(f))
    return f


def read(root):
    c=pd.read_csv(find_csv(root,'R5C_cut_force_moment_work.csv'))
    e=pd.read_csv(find_csv(root,'R5C_energy_history.csv'))
    n=pd.read_csv(find_csv(root,'R5C_final_cut_nodal_RF_U.csv'))
    auditpath=root/'results'/TAG/'summaries'/'R5C_windows_audit.json'
    require(auditpath.is_file(), 'Missing transferred Windows audit: '+str(auditpath))
    a=json.loads(auditpath.read_text())
    for name,df,cols in [('cut',c,('case','time_s','cut','FX_N','FY_N','FZ_N','MX_Nmm','MY_Nmm','MZ_Nmm','cumulative_cut_work_Nmm')),
                         ('energy',e,('case','time_s','ALLIE_Nmm','ALLKE_Nmm','ALLWK_Nmm','ETOTAL_Nmm')),
                         ('nodes',n,('case','cut','node_label','RF1_N','RF2_N','RF3_N'))]:
        require(set(cols).issubset(df.columns),'Missing '+name+' columns: '+str(set(cols)-set(df.columns)))
        require(set(df['case'])=={'X','XY'},'Unexpected '+name+' cases: '+str(set(df['case'])))
    require(not c.duplicated(['case','time_s','cut']).any(),'Repeated cut-time rows')
    require(not e.duplicated(['case','time_s']).any(),'Repeated energy-time rows')
    require(not n.duplicated(['case','cut','node_label']).any(),'Repeated cut-node rows')
    for case,required in [('X',{'X_LEFT','X_RIGHT'}),('XY',{'X_LEFT','X_RIGHT','Y_TOP'})]:
        require(set(c.loc[c.case==case,'cut'])==required,'Wrong cut names for '+case)
        ct=c[c.case==case].groupby('time_s').cut.nunique()
        require((ct==len(required)).all(),'Missing cut at some '+case+' times')
        et=e[e.case==case]
        require(len(et)==len(ct) and len(et)>=3,'Field-frame mismatch for '+case)
        require(np.all(np.diff(et.time_s.to_numpy(float))>0),'Nonincreasing time for '+case)
        require(np.isfinite(et['ALLIE_Nmm']).all() and np.isfinite(et['ALLKE_Nmm']).all(),
                'Missing energy history values; inspect Windows ODB energy region')
    return c,e,n,a


def cases_summary(c,e,n,a):
    out=[]
    for case in ('X','XY'):
        ce=c[c.case==case]
        en=e[e.case==case].sort_values('time_s')
        last=en.iloc[-1]
        late=en[en.time_s>=0.25*last.time_s]
        endcut=ce[np.isclose(ce.time_s,last.time_s,atol=1e-9)]
        require(len(endcut) in (2,3),'Missing end cut rows '+case)
        d=a['cases'][case]
        lastenergy=last.to_dict()
        out.append(dict(case=case,beam_nodes=d['node_count'],cut_nodes=len(n[n.case==case]),
            cut_count=len(endcut),solver_wallclock_s=d['wallclock_sec'],
            frames=len(en),end_time_s=float(last.time_s),
            ALLIE_Nmm=float(last.ALLIE_Nmm),ALLWK_Nmm=float(last.ALLWK_Nmm),
            ALLKE_Nmm=float(last.ALLKE_Nmm),ETOTAL_Nmm=float(last.ETOTAL_Nmm),
            end_KE_over_IE_pct=float(last.KE_over_IE_pct),
            max_late_KE_over_IE_pct=float(late.KE_over_IE_pct.max()),
            end_energy_drift_pct=float(last.ETOTAL_over_WK_pct),
            max_late_energy_drift_pct=float(late.ETOTAL_over_WK_pct.max()),
            cut_work_sum_Nmm=float(endcut.cumulative_cut_work_Nmm.sum()),
            total_FY_cut_N=float(endcut.FY_N.sum()),
            cuts=';'.join(sorted(endcut.cut.astype(str))),
            passes_preliminary_energy=bool(float(last.KE_over_IE_pct)<5. and float(last.ETOTAL_over_WK_pct)<1.),
            full_domain_traction_verified=False))
    return pd.DataFrame(out)


def plot_results(root,c,e,n,a,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'results'/TAG/'plots';out.mkdir(parents=True,exist_ok=True)
    # 1. Energies over time; no plot colors hardcoded.
    fig,ax=plt.subplots(figsize=(9.2,4.6))
    for case in ('X','XY'):
        d=e[e.case==case].sort_values('time_s')
        ax.plot(d.time_s,d.KE_over_IE_pct,label=case+' KE/IE (%)')
        ax.plot(d.time_s,d.ETOTAL_over_WK_pct,'--',label=case+' |ETOTAL|/|ALLWK| (%)')
    ax.set(xlabel='Step time (s)',ylabel='Percent',title='R5C: quasi-static and energy-balance diagnostics')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'R5C_01_energy_diagnostics.png',dpi=175);plt.close(fig)
    # 2. Vertical cut reaction evolution.
    fig,ax=plt.subplots(figsize=(9.2,4.6))
    for (case,cut),d in c.groupby(['case','cut']):
        d=d.sort_values('time_s')
        ax.plot(d.time_s,d.FY_N,label=case+' '+cut)
    ax.set(xlabel='Step time (s)',ylabel='Summed cut-node RF2 (N)',title='R5C: prescribed cut reactions (not original full-FEM tractions)')
    ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(out/'R5C_02_cut_reaction_FY.png',dpi=175);plt.close(fig)
    # 3. cut moment magnitude; about same fixed point.
    fig,ax=plt.subplots(figsize=(9.2,4.6))
    for (case,cut),d in c.groupby(['case','cut']):
        d=d.sort_values('time_s')
        mag=np.sqrt(d.MX_Nmm**2+d.MY_Nmm**2+d.MZ_Nmm**2)
        ax.plot(d.time_s,mag,label=case+' '+cut)
    ax.set(xlabel='Step time (s)',ylabel='Magnitude of moment (N mm)',
           title='R5C: cut reaction moment about (6.25, 2, 4) mm')
    ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(out/'R5C_03_cut_reaction_moments.png',dpi=175);plt.close(fig)
    # 4. Approx cut reaction work vs whole model ALLWK, emphasize not equal.
    fig,ax=plt.subplots(figsize=(9.2,4.6))
    for case in ('X','XY'):
        d=e[e.case==case].sort_values('time_s')
        ax.plot(d.time_s,d.sum_cut_work_Nmm,label=case+' sampled cut RF·dU')
        ax.plot(d.time_s,d.ALLWK_Nmm,'--',label=case+' whole-subdomain ALLWK')
    ax.set(xlabel='Step time (s)',ylabel='Work (N mm)',
           title='R5C: sampled cut work vs whole-subdomain external work (different quantities)')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'R5C_04_cut_work_diagnostic.png',dpi=175);plt.close(fig)
    # 5. Cost comparison — actual R5B wallclock + cut nodes, not complete hybrid timing.
    fig,ax=plt.subplots(figsize=(7.3,4.4))
    x=np.arange(2)
    ax.bar(x,summary.solver_wallclock_s)
    ax.set_xticks(x,summary.case)
    ax.set(ylabel='R5B Abaqus wall-clock (s)',title='R5C: measured local FE solver cost (oracle-driven)')
    for j,row in enumerate(summary.itertuples()):
        ax.text(j,row.solver_wallclock_s+max(summary.solver_wallclock_s)*.015,
                f'{int(row.solver_wallclock_s)} s | {row.cut_nodes} cut nodes',ha='center',fontsize=9)
    ax.set_ylim(0,max(summary.solver_wallclock_s)*1.18)
    fig.tight_layout();fig.savefig(out/'R5C_05_solver_cost.png',dpi=175);plt.close(fig)


def run(root):
    c,e,n,a=read(root)
    s=cases_summary(c,e,n,a)
    out=root/'results'/TAG/'summaries';out.mkdir(parents=True,exist_ok=True)
    s.to_csv(out/'R5C_comparison_metrics.csv',index=False)
    plot_results(root,c,e,n,a,s)
    dx=float(s.loc[s.case=='X','solver_wallclock_s'].iloc[0]);dxy=float(s.loc[s.case=='XY','solver_wallclock_s'].iloc[0])
    audit={
        'scope':'R5C diagnostic of existing oracle-driven Abaqus subdomains',
        'solver_wallclock_reduction_XY_vs_X_pct':100*(dx-dxy)/dx if dx>0 else None,
        'preliminary_energy_checks_pass':bool(s.passes_preliminary_energy.all()),
        'real_FE_NO_coupling_implemented':False,
        'full_domain_cut_traction_equilibrium_verified':False,
        'boundary_work_validation':'Not yet exact; RF*dU sampled at field frames, not total external work',
        'mechanical_decision':'Require independent interface traction/force transfer test and future FE-NO exchange before claims of coupled energy balance or speedup.',
        'cases':s.replace({np.nan:None}).to_dict('records')}
    (out/'R5C_decision.json').write_text(json.dumps(audit,indent=2))
    print(s[['case','solver_wallclock_s','cut_nodes','end_KE_over_IE_pct','end_energy_drift_pct','passes_preliminary_energy']].to_string(index=False))
    print('R5C ANALYSIS PASS',str(root/'results'/TAG))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('selftest','check','run'))
    p.add_argument('--project',default='.')
    a=p.parse_args();root=Path(a.project).expanduser().resolve()
    if a.stage=='selftest':selftest()
    elif a.stage=='check':
        c,e,n,audit=read(root)
        print('R5C CHECK PASS',len(c),'cut rows,',len(e),'energy rows,',len(n),'cut nodes')
    else:run(root)

if __name__=='__main__':main()
