from __future__ import print_function
import argparse,json
from pathlib import Path

def files(root):
    base=root/'results'/'H5C9I_D10P_R5B'
    names=['R5B_X_XY_common_interior_displacement.csv','R5B_X_XY_cohesive_stress_Q.csv',
           'R5B_X_XY_cut_reactions.csv']
    req=[base/'csv'/s for s in names]+[base/'summaries'/'R5B_X_XY_verification.json']
    for file in req:
        if not file.is_file():raise RuntimeError('Missing '+str(file))
    return base

def selftest(root):
    import pandas as pd
    base=files(root)
    u=pd.read_csv(base/'csv'/'R5B_X_XY_common_interior_displacement.csv')
    q=pd.read_csv(base/'csv'/'R5B_X_XY_cohesive_stress_Q.csv')
    if len(u)!=2*2*2080 or len(q)!=2*2*132:
        raise RuntimeError('Incomplete two-case, half/end, matched-node comparison')
    for (case,stage),part in u.groupby(['case','stage']):
        if case not in ('X','XY') or stage not in ('half','end') or part.node_label.nunique()!=2080:
            raise RuntimeError('Bad displacement groups')
    summary=json.loads((base/'summaries'/'R5B_X_XY_verification.json').read_text())
    if len(summary['statistics'])!=4:raise RuntimeError('Unexpected stats count')
    print('R5B REVISED MAC SELFTEST PASS: matched U rows',len(u),'cohesive rows',len(q))

def run(root):
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=files(root);selftest(root)
    summary=json.loads((base/'summaries'/'R5B_X_XY_verification.json').read_text())
    stats=pd.DataFrame(summary['statistics'])
    data=pd.read_csv(base/'csv'/'R5B_X_XY_common_interior_displacement.csv')
    q=pd.read_csv(base/'csv'/'R5B_X_XY_cohesive_stress_Q.csv')
    b=pd.read_csv(base/'csv'/'R5B_X_XY_cut_reactions.csv')
    plotdir=base/'plots';plotdir.mkdir(parents=True,exist_ok=True)
    cols=['U2_relative_RMSE','Q_relative_RMSE','Q_hotspot_abs_error','max_boundary_U_error_mm']
    for c in cols:
        if not np.isfinite(stats[c].to_numpy(float)).all():
            raise RuntimeError('Nonfinite statistic '+c)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for case in ('X','XY'):
        z=data[(data.case==case)&(data.stage=='end')]
        profile=z.groupby('x_mm').err_U2_mm.agg(lambda s:float(np.sqrt(np.mean(s.to_numpy(float)**2))))
        ax.plot(profile.index,profile.values,label=case+' FEM')
    ax.set(xlabel='X (mm)',ylabel='U2 RMS error (mm)',
           title='Same interior nodes: X-only versus X–Y FEM oracle subdomains')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(plotdir/'R5B_REVISED_01_U2_matched_region.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    for case in ('X','XY'):
        z=data[(data.case==case)&(data.stage=='end')]
        ax.scatter(z.U2_ref_mm,z.U2_sub_mm,s=3,alpha=.23,label=case)
    allv=np.concatenate([data.U2_ref_mm.to_numpy(float),data.U2_sub_mm.to_numpy(float)])
    ax.plot([min(allv),max(allv)],[min(allv),max(allv)],'k--',lw=1)
    ax.set(xlabel='Full Abaqus U2 (mm)',ylabel='Cut FEM U2 (mm)',
           title='Reference vs cut FEM at final pre-onset stage')
    ax.legend();fig.tight_layout();fig.savefig(plotdir/'R5B_REVISED_02_U2_oracle_agreement.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for case in ('X','XY'):
        z=q[(q.case==case)&(q.stage=='end')]
        ax.scatter(z.Q_ref_max_ip,z.Q_sub_max_ip,s=12,alpha=.55,label=case)
    maxi=max(q.Q_ref_max_ip.max(),q.Q_sub_max_ip.max())
    ax.plot([0,maxi],[0,maxi],'k--',lw=1)
    ax.set(xlabel='Full FEM trial Q (each cohesive element)',
           ylabel='Cut FEM trial Q',title='Initiation-index reproduction (no actual damage)')
    ax.legend();fig.tight_layout()
    fig.savefig(plotdir/'R5B_REVISED_03_cohesive_Q.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    end=stats[stats.stage=='end'].set_index('case').reindex(['X','XY'])
    xx=np.arange(2)
    ax.bar(xx,end.U2_relative_RMSE.to_numpy(float)*100)
    ax.set_xticks(xx);ax.set_xticklabels(['X-only','X–Y'])
    ax.set(ylabel='U2 relative RMS error (%)',title='Matched interior error at pre-onset endpoint')
    fig.tight_layout();fig.savefig(plotdir/'R5B_REVISED_04_accuracy_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for j,case in enumerate(('X','XY')):
        z=b[(b.case==case)&(b.stage=='end')&(b.direction==2)]
        ax.bar(z.cut_id.to_numpy(float)+(j-.5)*.28,
               z.total_subdomain_cut_RF_N.to_numpy(float), width=.28,label=case)
    ax.set_xticks([1,2,3]);ax.set_xticklabels(['X=3.5','X=9.0','Y=3.0'])
    ax.set(ylabel='Vertical cut reaction RF2 (N)',
           title='Oracle BC reaction diagnostic (not full-domain interface traction)')
    ax.legend();fig.tight_layout()
    fig.savefig(plotdir/'R5B_REVISED_05_cut_reactions_diagnostic.png',dpi=180);plt.close(fig)
    stats.to_csv(base/'summaries'/'R5B_REVISED_X_XY_metrics.csv',index=False)
    decision={'scope':'Oracle-driven FEM geometry comparison; NO not yet present',
              'x_solid_elements':2112,'xy_solid_elements':1584,
              'solid_element_reduction_in_left_region_pct':25.0,
              'both_have_cohesive_elements':132,
              'comparison':stats.to_dict(orient='records'),
              'note':'No claim of 25% runtime savings: more prescribed boundaries and Explicit time step can offset element reduction.',
              'pending':'Compare FULL-RUN physical wallclock time and solver-energy indicators, and implement real FE-NO coupling.'}
    (base/'summaries'/'R5B_REVISED_X_XY_decision.json').write_text(json.dumps(decision,indent=2))
    for rec in stats.to_dict(orient='records'):
        print(rec['case'],rec['stage'],'U2 RMSE %:',round(100*rec['U2_relative_RMSE'],4),
              'Q relative RMSE %:',round(100*rec['Q_relative_RMSE'],4),
              'Q peak abs error:',round(rec['Q_hotspot_abs_error'],5))
    print('Plots:',plotdir)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['selftest','run'])
    p.add_argument('--project',default='.')
    args=p.parse_args();root=Path(args.project).expanduser().resolve()
    if args.stage=='selftest':selftest(root)
    else:run(root)
if __name__=='__main__':main()
