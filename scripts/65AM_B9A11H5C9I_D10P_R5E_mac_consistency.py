#!/usr/bin/env python3
"""R5E: Compare element-nodal solid-face force recovery to R5C cut reactions.
The recovered forces are extrapolation-based approximations, not exact Abaqus
nodal interface forces. No trained FE-NO model is involved.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

TAG='H5C9I_D10P_R5E'
CUTS={'X':['X_LEFT','X_RIGHT'],'XY':['X_LEFT','X_RIGHT','Y_TOP']}
COLORS=['#3568a3','#d27c36','#448a6a']


def require(x,msg):
    if not x:raise RuntimeError(msg)

def load(root):
    e=root/'results'/TAG/'csv'
    c=root/'results'/'H5C9I_D10P_R5C'/'csv'
    d=root/'results'/'H5C9I_D10P_R5D'/'csv'
    paths={'nodal':e/'R5E_full_reference_nodal_forces.csv',
           'cuts':e/'R5E_cut_resultants.csv',
           'faces':e/'R5E_face_tractions.csv',
           'rf':c/'R5C_final_cut_nodal_RF_U.csv',
           'rfcuts':c/'R5C_cut_force_moment_work.csv',
           'mean':d/'R5D_full_reference_cut_resultants_approx.csv'}
    for name,p in paths.items():require(p.is_file(),'Missing required file: '+str(p))
    tables={k:pd.read_csv(p) for k,p in paths.items()}
    return tables

def audit(t):
    nod=t['nodal'];g=t['cuts'];faces=t['faces'];rf=t['rf'];rfc=t['rfcuts'];avg=t['mean']
    for name,cols in {'nodal':['case','assigned_cut','time_s','node_label','F1_N','F2_N','F3_N','is_intersection'],
                      'cuts':['case','cut','grouping','time_s','FX_N','FY_N','FZ_N','MZ_Nmm','endpoint_F_dot_U_Nmm'],
                      'faces':['case','cut','time_s','element_label','FX_N'],
                      'rf':['case','cut','node_label','RF1_N','RF2_N','RF3_N','U1_mm','U2_mm','U3_mm','x_mm','y_mm','z_mm'],
                      'rfcuts':['case','cut','time_s','FX_N','FY_N','FZ_N','MZ_Nmm'],
                      'mean':['case','cut','target_time_s','approx_FX_N','approx_FY_N','approx_FZ_N','approx_MZ_Nmm']}.items():
        require(set(cols).issubset(t[name].columns),'Missing columns in '+name+': '+str(set(cols)-set(t[name].columns)))
    require(set(g.case)=={'X','XY'} and set(g.grouping)=={'physical_faces','R5C_assigned_nodes'},'Bad cases/groups')
    times=sorted(g.time_s.unique());require(len(times)==4,'Expected four analysis time points')
    require(abs(times[-1]-.0255)<1e-4,'Wrong final time')
    for case,cuts in CUTS.items():
        nrf=rf[rf.case==case]
        nn=nod[(nod.case==case)&(np.isclose(nod.time_s,times[-1]))]
        require(len(nrf)==len(nn) and len(nrf)==(180 if case=='X' else 300),'R5E node count mismatch '+case)
        require(set(nrf.node_label)==set(nn.node_label),'R5E/R5C node ids do not match for '+case)
        for cut in cuts:
            for grouping in ('physical_faces','R5C_assigned_nodes'):
                require(len(g[(g.case==case)&(g.cut==cut)&(g.grouping==grouping)])==4,'Incomplete force time samples')
    for name,df in t.items():
        num=df.select_dtypes(include=[np.number])
        require(not np.isinf(num.to_numpy(dtype=float)).any(),'Infinite data in '+name)
    return times

def local_nearest(df,time):
    idx=(df.time_s-time).abs().idxmin();row=df.loc[idx]
    require(abs(float(row.time_s)-time)<.00008,'Time mismatch for '+str(df[['case','cut']].head(1)))
    return row

def compare(t):
    times=audit(t);end=times[-1];g=t['cuts'];rf=t['rf'];rfc=t['rfcuts'];avg=t['mean'];nod=t['nodal']
    rows=[];pernode=[]
    for case,cuts in CUTS.items():
        r0=rf[rf.case==case].copy()
        n0=nod[(nod.case==case)&(np.isclose(nod.time_s,end))].copy()
        merge=r0.merge(n0,on=['case','node_label'],validate='one_to_one')
        require((merge.cut==merge.assigned_cut).all(),'R5C vs R5E cut assignment differs')
        for r in merge.itertuples(index=False):
            pernode.append({'case':case,'cut':r.cut,'node_label':int(r.node_label),
                 'x_mm':float(r.x_mm_x),'y_mm':float(r.y_mm_x),'z_mm':float(r.z_mm_x),
                 'full_solid_F1_N':float(r.F1_N),'full_solid_F2_N':float(r.F2_N),'full_solid_F3_N':float(r.F3_N),
                 'sub_RF1_N':float(r.RF1_N),'sub_RF2_N':float(r.RF2_N),'sub_RF3_N':float(r.RF3_N),
                 'intersection':bool(r.is_intersection)})
        for cut in cuts:
            for tm in times:
                rr=local_nearest(rfc[(rfc.case==case)&(rfc.cut==cut)],tm)
                gr=g[(g.case==case)&(g.cut==cut)&(g.grouping=='R5C_assigned_nodes')]
                ng=local_nearest(gr,tm)
                me=avg[(avg.case==case)&(avg.cut==cut)]
                mr=me.iloc[(me.target_time_s-tm).abs().argmin()]
                F_sub=np.array([rr.FX_N,rr.FY_N,rr.FZ_N],dtype=float)
                F_new=np.array([ng.FX_N,ng.FY_N,ng.FZ_N],dtype=float)
                F_old=np.array([mr.approx_FX_N,mr.approx_FY_N,mr.approx_FZ_N],dtype=float)
                den=max(float(np.linalg.norm(F_sub)),1.0)
                rows.append({'case':case,'cut':cut,'time_s':float(tm),
                     'sub_RF1_N':F_sub[0],'sub_RF2_N':F_sub[1],'sub_RF3_N':F_sub[2],
                     'R5D_mean_F1_N':F_old[0],'R5D_mean_F2_N':F_old[1],'R5D_mean_F3_N':F_old[2],
                     'R5E_nodal_F1_N':F_new[0],'R5E_nodal_F2_N':F_new[1],'R5E_nodal_F3_N':F_new[2],
                     'R5D_vector_error_pct':100*np.linalg.norm(F_old-F_sub)/den,
                     'R5E_vector_error_pct':100*np.linalg.norm(F_new-F_sub)/den,
                     'R5E_abs_vector_difference_N':np.linalg.norm(F_new-F_sub),
                     'sub_MZ_Nmm':float(rr.MZ_Nmm),'R5D_MZ_Nmm':float(mr.approx_MZ_Nmm),
                     'R5E_MZ_Nmm':float(ng.MZ_Nmm),
                     'R5E_endpoint_F_dot_U_Nmm':float(ng.endpoint_F_dot_U_Nmm),
                     'force_scale_N':den})
    return pd.DataFrame(rows),pd.DataFrame(pernode)

def makeplots(df,node,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    last=df[np.isclose(df.time_s,df.time_s.max())].copy()
    last['label']=last.case+' '+last.cut
    x=np.arange(len(last));w=.24
    fig,ax=plt.subplots(figsize=(10,5.2))
    for k,(c,name) in enumerate([('sub_RF1_N','Submodel RF1'),('R5D_mean_F1_N','R5D stress mean'),('R5E_nodal_F1_N','R5E nodal extrapolated')]):
        ax.bar(x+(k-1)*w,last[c],w,label=name,color=COLORS[k])
    ax.set_xticks(x);ax.set_xticklabels(last.label,rotation=22,ha='right');ax.set_ylabel('Horizontal force FX (N)')
    ax.set_title('R5E-01 | Signed cut FX near end of pre-initiation loading');ax.legend(fontsize=8)
    ax.grid(axis='y',alpha=.15);fig.tight_layout();fig.savefig(out/'R5E_01_FX_cut_comparison.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.bar(x-w/2,last.R5D_vector_error_pct,w,label='R5D element mean',color=COLORS[0]);
    ax.bar(x+w/2,last.R5E_vector_error_pct,w,label='R5E nodal recovery',color=COLORS[1]);
    ax.set_xticks(x);ax.set_xticklabels(last.label,rotation=20,ha='right');ax.set_ylabel('Vector mismatch / max(|sub RF|,1N) (%)')
    ax.set_title('R5E-02 | Does improved stress recovery reduce mismatch?');ax.legend();ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(out/'R5E_02_vector_mismatch.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,5.2))
    for k,(c,name) in enumerate([('sub_MZ_Nmm','Submodel reaction moment'),('R5D_MZ_Nmm','R5D mean-stress moment'),('R5E_MZ_Nmm','R5E nodal-stress moment')]):
        ax.bar(x+(k-1)*w,last[c],w,label=name,color=COLORS[k])
    ax.set_xticks(x);ax.set_xticklabels(last.label,rotation=22,ha='right');ax.set_ylabel('Moment MZ (N mm)')
    ax.set_title('R5E-03 | Cut bending-moment transfer');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fig.savefig(out/'R5E_03_cut_moment_comparison.png',dpi=180);plt.close(fig)

    sub=node[(node.case=='XY')&(node.cut=='Y_TOP')].sort_values(['x_mm','z_mm'])
    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.scatter(sub.x_mm,sub.sub_RF1_N,s=18,alpha=.72,label='Submodel RF1',color=COLORS[0]);
    ax.scatter(sub.x_mm,sub.full_solid_F1_N,s=18,marker='x',alpha=.6,label='R5E recovered nodal force',color=COLORS[1]);
    ax.set_xlabel('X coordinate on Y=3 mm upper cut (mm)');ax.set_ylabel('Horizontal nodal force (N)')
    ax.set_title('R5E-04 | Force distribution on upper Y cut');ax.legend();ax.grid(alpha=.17)
    fig.tight_layout();fig.savefig(out/'R5E_04_Ytop_nodal_force.png',dpi=180);plt.close(fig)

    h=df[(df.case=='XY')&(df.cut=='Y_TOP')].sort_values('time_s')
    fig,ax=plt.subplots(figsize=(9.5,5.1))
    ax.plot(h.time_s,h.sub_RF1_N,'o-',label='Submodel RF1',color=COLORS[0]);
    ax.plot(h.time_s,h.R5D_mean_F1_N,'d--',label='R5D element-mean stress',color=COLORS[1]);
    ax.plot(h.time_s,h.R5E_nodal_F1_N,'s-',label='R5E element-nodal stress',color=COLORS[2]);
    ax.set_xlabel('Abaqus step time (s)');ax.set_ylabel('Horizontal force FX (N)')
    ax.set_title('R5E-05 | Y=3 mm force trend; four snapshots only');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'R5E_05_upper_force_history.png',dpi=180);plt.close(fig)

def selftest():
    # Verify signed force error and correct treatment of small reference forces.
    f=np.array([0.,-1.,0.]); r=np.array([0.,-1.1,0.])
    e=100*np.linalg.norm(r-f)/max(np.linalg.norm(f),1.)
    require(abs(e-10)<1e-9,'Vector error normalization failed')
    d=pd.DataFrame({'case':['XY'],'cut':['Y_TOP'],'time_s':[.0255], 'FX_N':[1.]})
    require(local_nearest(d,.0255).FX_N==1.,'Time lookup failed')
    print('R5E MAC SELFTEST PASS: signed vectors, time matching, error scale')

def run(project,check_only):
    t=load(project);times=audit(t)
    metrics,nodal=compare(t)
    top=metrics[(metrics.case=='XY')&(metrics.cut=='Y_TOP')].sort_values('time_s').iloc[-1]
    final=metrics[np.isclose(metrics.time_s,max(times))].copy()
    print('R5E INPUT CHECK PASS: %d rows, %d matched cuts, time %.4f s'%(len(nodal),len(metrics),max(times)))
    print('Y_TOP final: sub FX %.3f N; R5D FX %.3f N; R5E FX %.3f N'%(top.sub_RF1_N,top.R5D_mean_F1_N,top.R5E_nodal_F1_N))
    print('Y_TOP vector mismatch R5D %.2f%% -> R5E %.2f%%'%(top.R5D_vector_error_pct,top.R5E_vector_error_pct))
    if check_only:return
    root=project/'results'/TAG
    out=root/'summaries';p=root/'plots';out.mkdir(parents=True,exist_ok=True)
    require(not (out/'R5E_decision.json').exists(),'Results already generated. Back up the existing R5E outputs before rerunning.')
    metrics.to_csv(out/'R5E_matched_force_metrics.csv',index=False)
    nodal.to_csv(root/'csv'/'R5E_final_nodal_mismatch.csv',index=False)
    makeplots(metrics,nodal,p)
    summary={'stage':'R5E extrapolated global stress to consistent nodal solid-face forces',
             'Y_TOP_final_force_comparison':{k:float(top[k]) for k in ('sub_RF1_N','R5D_mean_F1_N','R5E_nodal_F1_N','R5D_vector_error_pct','R5E_vector_error_pct')},
             'all_final_cuts':final.to_dict('records'),
             'Y_top_mismatch_improved':bool(top.R5E_vector_error_pct<top.R5D_vector_error_pct),
             'full_FE_NO_coupling_complete':False,'exact_nodal_equilibrium_proven':False,
             'interpretation':'Approximate reference-stress reconstruction; nodal extrapolation and 2x2 quadrature; compare corner-aware grouping, not exact traction transfer.',
             'recommended_next':'If mismatch persists, request Abaqus internal nodal forces/element force verification where supported or perform a controlled solver-level nodal force recovery; do not train traction coupling from inconsistent labels.'}
    (out/'R5E_decision.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('R5E PLOTS AND REPORTS WRITTEN:',root)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',choices=('selftest','check','run'),required=True)
    a.add_argument('--project',default='.')
    args=a.parse_args()
    if args.stage=='selftest':selftest()
    else:run(Path(args.project).expanduser().resolve(),check_only=args.stage=='check')
if __name__=='__main__':main()
