"""R5D Mac: compare *approximate* full-FEM cut stress resultants vs prescribed
R5B reaction forces from R5C. No oracle-free FE-NO coupling is claimed.
All commands are in chat, not bundled documentation.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R5D'
R5C='H5C9I_D10P_R5C'
PLOT_NAMES=('R5D_01_cut_FY.png','R5D_02_cut_force_mismatch.png',
            'R5D_03_cut_MZ.png','R5D_04_XY_upper_traction_map.png',
            'R5D_05_existing_energy_quality.png')


def require(b,s):
    if not b:raise RuntimeError(s)


def rowmatch(case,cut,t,df):
    sel=df[(df.case==case)&(df.cut==cut)]
    require(not sel.empty,'Missing R5C reactions for '+case+cut)
    j=(sel.time_s-t).abs().idxmin()
    r=sel.loc[j]
    require(abs(float(r.time_s)-t)<0.00034,'Reference/submodel frame mismatch: %s %s target %.6f actual %.6f'%(case,cut,t,r.time_s))
    return r


def data(root):
    out=root/'results'/TAG
    ref=out/'csv'/'R5D_full_reference_cut_resultants_approx.csv'
    faces=out/'csv'/'R5D_full_reference_face_traction_approx.csv'
    ar=out/'summaries'/'R5D_export_audit.json'
    reac=root/'results'/R5C/'csv'/'R5C_cut_force_moment_work.csv'
    energy=root/'results'/R5C/'csv'/'R5C_energy_history.csv'
    for p in (ref,faces,ar,reac,energy):require(p.is_file(),'Missing '+str(p))
    a=pd.read_csv(ref);f=pd.read_csv(faces);r=pd.read_csv(reac);e=pd.read_csv(energy)
    required_a={'case','cut','target_time_s','reference_time_s','approx_FX_N','approx_FY_N','approx_FZ_N','approx_MZ_Nmm'}
    required_f={'case','cut','target_time_s','element_label','area_mm2','approx_FX_N','approx_FY_N','approx_FZ_N','x_mm','z_mm','approx_tY_MPa'}
    require(required_a.issubset(a.columns),'R5D cut CSV wrong fields')
    require(required_f.issubset(f.columns),'R5D face CSV wrong fields')
    require({'case','cut','time_s','FX_N','FY_N','FZ_N','MZ_Nmm'}.issubset(r.columns),'R5C cut CSV wrong fields')
    require({'case','time_s','ALLIE_Nmm','ALLWK_Nmm','KE_over_IE_pct','ETOTAL_over_WK_pct'}.issubset(e.columns),'R5C energy CSV wrong fields')
    require(len(a)==20 and (a.case=='X').sum()==8 and (a.case=='XY').sum()==12,'Unexpected 4-time x 5-cut reference rows')
    require(set(a.case)=={'X','XY'} and set(f.case)=={'X','XY'},'Missing cases')
    require(np.isfinite(a[['approx_FX_N','approx_FY_N','approx_FZ_N','approx_MZ_Nmm']].to_numpy(float)).all(),'Nonfinite reference tractions')
    for key,g in f.groupby(['case','cut','target_time_s']):
        q=a[(a.case==key[0])&(a.cut==key[1])&np.isclose(a.target_time_s,key[2])]
        require(len(q)==1,'No unique sum row '+str(key))
        for refkey,facekey in [('approx_FX_N','approx_FX_N'),('approx_FY_N','approx_FY_N'),('approx_FZ_N','approx_FZ_N')]:
            require(abs(float(q.iloc[0][refkey])-float(g[facekey].sum()))<1e-5,'Face integral / total mismatch: '+str(key))
    jrows=[]
    for arow in a.itertuples(index=False):
        match=rowmatch(arow.case,arow.cut,float(arow.target_time_s),r)
        refvec=np.array([arow.approx_FX_N,arow.approx_FY_N,arow.approx_FZ_N],float)
        femvec=np.array([match.FX_N,match.FY_N,match.FZ_N],float)
        jrows.append(dict(case=arow.case,cut=arow.cut,time_s=float(arow.target_time_s),
           reference_frame_time_s=float(arow.reference_time_s),submodel_frame_time_s=float(match.time_s),
           ref_FX_N=refvec[0],ref_FY_N=refvec[1],ref_FZ_N=refvec[2],
           sub_RF1_N=femvec[0],sub_RF2_N=femvec[1],sub_RF3_N=femvec[2],
           ref_MZ_Nmm=arow.approx_MZ_Nmm,sub_RMZ_Nmm=float(match.MZ_Nmm),
           ref_resultant_norm_N=float(np.linalg.norm(refvec)),sub_resultant_norm_N=float(np.linalg.norm(femvec))))
    d=pd.DataFrame(jrows).sort_values(['case','cut','time_s']).reset_index(drop=True)
    signed=[];metadata={}
    for (case,cut),g in d.groupby(['case','cut']):
        A=g[['ref_FX_N','ref_FY_N','ref_FZ_N']].to_numpy(float)
        B=g[['sub_RF1_N','sub_RF2_N','sub_RF3_N']].to_numpy(float)
        plus=np.linalg.norm(A-B)
        minus=np.linalg.norm(A+B)
        sign=1 if plus<=minus else -1
        metadata['%s:%s'%(case,cut)]={'sign_diagnostic':sign,'sum_residual_plus_N':float(plus),
                                     'sum_residual_minus_N':float(minus)}
        for idx,row in g.iterrows():
            x=A[list(g.index).index(idx)];y=B[list(g.index).index(idx)]
            denom=max(float(np.linalg.norm(x)),float(np.linalg.norm(y)),1.0)
            signed.append((idx,sign,float(np.linalg.norm(x-sign*y)/denom*100)))
    d['sign_for_diagnostic']=np.nan;d['vector_mismatch_pct']=np.nan
    for i,s,v in signed:d.loc[i,'sign_for_diagnostic']=s;d.loc[i,'vector_mismatch_pct']=v
    audit=json.loads(ar.read_text())
    return out,a,f,r,e,d,metadata,audit


def selftest():
    ex=pd.DataFrame([{'case':'X','cut':'X_LEFT','time_s':.02,'FY_N':4}])
    assert rowmatch('X','X_LEFT',.0201,ex).FY_N==4
    assert np.linalg.norm(np.array([3,4]))==5
    print('R5D MAC SELFTEST PASS: frame matching, vector norms')


def run(root,do_write):
    out,ref,faces,r,e,d,meta,win=data(root)
    print('R5D CHECK PASS:',len(ref),'cut samples,',len(faces),'face samples',len(d),'matched entries')
    for (case,cut),g in d.groupby(['case','cut']):
        last=g.iloc[-1]
        print('FINAL',case,cut,'reference FY %.4f N; R5C reaction FY %.4f N; sign diagnostic %+.0f; vector mismatch %.2f%%'%(
            last.ref_FY_N,last.sub_RF2_N,last.sign_for_diagnostic,last.vector_mismatch_pct))
    if not do_write:return
    outp=out/'plots';summary=out/'summaries'
    require(not any((outp/name).exists() for name in PLOT_NAMES),
            'R5D plots exist; back up existing output before regenerating')
    outp.mkdir(parents=True,exist_ok=True);summary.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'csv'/'R5D_matched_force_comparison.csv',index=False)
    # 1: reference and R5C node reactions aligned by the best global sign (shown explicitly).
    fig,ax=plt.subplots(figsize=(9.5,5.4))
    for case,cut in [('X','X_LEFT'),('X','X_RIGHT'),('XY','X_LEFT'),('XY','X_RIGHT'),('XY','Y_TOP')]:
        g=d[(d.case==case)&(d.cut==cut)].sort_values('time_s')
        sign=int(g.sign_for_diagnostic.iloc[0])
        ax.plot(g.time_s,g.ref_FY_N,marker='o',label='%s %s: stress approx'%(case,cut))
        ax.plot(g.time_s,sign*g.sub_RF2_N,linestyle='--',marker='.',label='%s %s: signed sub RF'%(case,cut))
    ax.set_xlabel('Step time (s)');ax.set_ylabel('Vertical cut resultant (N)')
    ax.set_title('R5D: solid-stress cut resultants vs prescribed-boundary RF (diagnostic)')
    ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(outp/PLOT_NAMES[0],dpi=175);plt.close(fig)
    # 2: mismatch by cut at end, signed orientation is a diagnostic, not verification.
    g=d.sort_values('time_s').groupby(['case','cut']).tail(1)
    fig,ax=plt.subplots(figsize=(8.6,4.6))
    labels=[a+' '+b for a,b in zip(g.case,g.cut)]
    ax.bar(labels,g.vector_mismatch_pct)
    ax.set_ylabel('Approximate resultant mismatch (%)');ax.set_title('End-of-test transfer diagnostic: lower is closer (not an error guarantee)')
    ax.tick_params(axis='x',labelrotation=15);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(outp/PLOT_NAMES[1],dpi=175);plt.close(fig)
    # 3: moment around common origin
    fig,ax=plt.subplots(figsize=(8.6,4.8))
    xx=np.arange(len(g));width=.38
    ax.bar(xx-width/2,g.ref_MZ_Nmm,width,label='Full FEM: approx solid stress moment')
    ax.bar(xx+width/2,g.sign_for_diagnostic*g.sub_RMZ_Nmm,width,label='R5C: signed constraint reaction moment')
    ax.set_xticks(xx);ax.set_xticklabels(labels,rotation=15)
    ax.set_ylabel('Moment about Z (N mm)');ax.set_title('Cut bending-moment diagnostic; common origin (6.25,2,4) mm')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(outp/PLOT_NAMES[2],dpi=175);plt.close(fig)
    # 4: full-FEM field face distribution on new horizontal cut
    y=faces[(faces.case=='XY')&(faces.cut=='Y_TOP')]
    y=y[np.isclose(y.target_time_s,y.target_time_s.max())]
    require(len(y)==132,'Expected 132 upper solid faces')
    fig,ax=plt.subplots(figsize=(8,4.5))
    s=ax.scatter(y.x_mm,y.z_mm,c=y.approx_tY_MPa,s=80,marker='s')
    fig.colorbar(s,ax=ax,label='Approximate vertical traction (MPa)')
    ax.set_xlabel('Beam X (mm)');ax.set_ylabel('Beam Z (mm)')
    ax.set_title('XY upper cut, Y=3 mm: stress-derived vertical traction (last reference frame)')
    fig.tight_layout();fig.savefig(outp/PLOT_NAMES[3],dpi=175);plt.close(fig)
    # 5: energy from previous R5C; no new work claim
    fig,ax=plt.subplots(figsize=(8.6,4.8))
    for case in ('X','XY'):
        g=e[e.case==case].sort_values('time_s')
        ax.plot(g.time_s,g.ALLWK_Nmm,label='%s: ALLWK'%(case))
        ax.plot(g.time_s,g.ALLIE_Nmm,linestyle='--',label='%s: ALLIE'%(case))
    ax.set_xlabel('Time (s)');ax.set_ylabel('Energy (N mm)')
    ax.set_title('Previously validated R5C subdomain energies (not transfer-work proof)')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(outp/PLOT_NAMES[4],dpi=175);plt.close(fig)
    audit={'stage':'R5D stress-reconstruction diagnostic only','data_source':'Full healthy R1 ODB transformed C3D8I S and R5C subdomain cut RF',
          'cut_sign_choices':meta,'last_frame_comparisons':g.to_dict(orient='records') if False else
              d.sort_values('time_s').groupby(['case','cut']).tail(1).to_dict(orient='records'),
          'boundary_training_pairs_status':'approximate stress/mean-U at solid element faces; one material state, not train/validation split',
          'does_not_prove':['exact FE traction forces','cohesive-element cut contribution',
             'inertial-force cancellation','exact transfer work','unseen-case validation',
             'true FE-NO coupling or runtime speedup'],
          'ready_for_oracle_free_FE_NO':False}
    (summary/'R5D_transfer_audit.json').write_text(json.dumps(audit,indent=2))
    print('R5D RUN COMPLETE. Files in',out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','run'));p.add_argument('--project',default='.')
    a=p.parse_args();root=Path(a.project).expanduser().resolve()
    if a.stage=='selftest':selftest()
    else:run(root,a.stage=='run')
if __name__=='__main__':main()
