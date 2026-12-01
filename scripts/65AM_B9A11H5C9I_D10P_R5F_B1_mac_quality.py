from __future__ import print_function
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R5F_B1'
CASES=['J%02d'%i for i in range(1,7)]
REQUIRED_H=['frame','time_s','displacement_mm','force_N','max_Q','x_at_peak_mm','z_at_peak_mm']
REQUIRED_F=['frame','time_s','element','integration_point','x_mm','z_mm','t_normal_MPa','t_shear1_MPa','t_shear2_MPa','Q_initiation']
REQUIRED_S=['frame','sensor','U1_mm','U2_mm','U3_mm','force_N']

def fail(msg):raise RuntimeError(msg)
def safejson(x):
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,)):return float(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    raise TypeError(str(type(x)))

def onset(df):
    h=df.sort_values('time_s').reset_index(drop=True)
    q=h.max_Q.to_numpy(dtype=float);u=h.displacement_mm.to_numpy(dtype=float)
    k=np.where(q>=1.)[0]
    if not len(k):return None
    i=int(k[0])
    if i==0:return float(u[i])
    q0,q1=q[i-1],q[i]
    return float(u[i-1]+(1.-q0)*(u[i]-u[i-1])/max(q1-q0,1.e-12))

def sample_at(df,x,col):
    rows=df[df.time_s<=0.04801].sort_values('displacement_mm')
    xx=rows.displacement_mm.to_numpy(dtype=float)
    if len(xx)<3 or x<np.min(xx) or x>np.max(xx):return None
    return float(np.interp(x,xx,rows[col].to_numpy(dtype=float)))

def selftest():
    x=pd.DataFrame({'time_s':[0,1,2,3], 'displacement_mm':[0,.02,.04,.06], 'max_Q':[0,.3,.8,1.3]})
    value=onset(x)
    if abs(value-.048)>1.e-12:fail('Onset interpolation regression failed: '+str(value))
    q=(max(-2.,0.)/20.)**2+(7./8.)**2+(2./8.)**2
    if abs(q-(53./64.))>1e-12:fail('Initiation-index regression failed')
    print('R5F-B1 MAC SELFTEST PASS; Q/threshold interpolation')

def read_case(root,case):
    out=root/'results'/TAG
    job=TAG+'_nx144_'+case+'_080'
    audit=out/'summaries'/(job+'_audit.json')
    paths={
        'history':out/'csv'/(job+'_history.csv'),
        'field':out/'csv'/(job+'_cohesive_fields.csv'),
        'sensor':out/'csv'/(job+'_sensors.csv'),
        'audit':audit}
    if any(not p.is_file() for p in paths.values()):
        fail('Missing case '+case+': '+', '.join(str(p) for p in paths.values() if not p.is_file()))
    h=pd.read_csv(paths['history']);f=pd.read_csv(paths['field']);s=pd.read_csv(paths['sensor'])
    a=json.loads(audit.read_text())
    for name,df,cols in [('history',h,REQUIRED_H),('field',f,REQUIRED_F),('sensor',s,REQUIRED_S)]:
        missing=set(cols)-set(df.columns)
        if missing:fail(case+' '+name+' columns missing '+str(missing))
        if df.empty:fail(case+' '+name+' is empty')
    if not np.all(np.diff(h.time_s.to_numpy(dtype=float))>0):fail(case+' times not ascending')
    if not 0.0535<=float(h.time_s.iloc[-1])<=0.0541:fail(case+' incomplete time history')
    if f.element.nunique()!=576:fail(case+' expected 576 cohesive elements, got '+str(f.element.nunique()))
    if s.sensor.nunique()<10:fail(case+' expected 10 surface sensors')
    actual_q=(np.maximum(f.t_normal_MPa.to_numpy(dtype=float),0)/20.)**2+(f.t_shear1_MPa.to_numpy(dtype=float)/8.)**2+(f.t_shear2_MPa.to_numpy(dtype=float)/8.)**2
    qerr=float(np.max(np.abs(actual_q-f.Q_initiation.to_numpy(dtype=float))))
    if not np.isfinite(qerr) or qerr>1e-6:fail(case+' field Q inconsistent with trial strengths: '+str(qerr))
    hist_map=h.set_index('frame').max_Q.to_dict()
    max_byframe=f.groupby('frame').Q_initiation.max()
    err_byframe=[abs(float(mx)-float(hist_map[int(fid)])) for fid,mx in max_byframe.items() if int(fid) in hist_map]
    if not err_byframe or max(err_byframe)>1e-6:fail(case+' snapshot-Q discrepancy')
    if a.get('damage_evolution') or not a.get('offline_trial_Q'):fail(case+' audit does not describe healthy screening')
    energy=a.get('energy_quality',{})
    ke=energy.get('final_KE_over_IE_pct');drift=energy.get('final_abs_ETOTAL_over_work_pct')
    if ke is None or drift is None:fail(case+' missing energy-quality numbers')
    quality_ok=float(ke)<5. and float(drift)<1.
    meta=a.get('case_parameters',{})
    if meta.get('case')!=case:fail(case+' wrong audit parameter metadata')
    if meta.get('mesh_nx')!=144:fail(case+' expected nx144')
    row={
        'case':case,'split':meta['split'], 'E1_MPa':meta['E1_MPa'],'G13_MPa':meta['G13_MPa'],
        'E1_multiplier':meta['E1_multiplier'],'G13_multiplier':meta['G13_multiplier'],
        'frames':len(h),'field_rows':len(f),'unique_sensors':s.sensor.nunique(),
        'final_displacement_mm':float(h.displacement_mm.iloc[-1]),
        'final_force_N':float(h.force_N.iloc[-1]),
        'force_at_0045_N':sample_at(h,.045,'force_N'),
        'Q_at_0045':sample_at(h,.045,'max_Q'),
        'max_Q':float(h.max_Q.max()),'onset_mm':onset(h),
        'final_KE_IE_pct':float(ke),'final_energy_drift_pct':float(drift),
        'field_Q_absolute_error':qerr,'snapshot_Q_absolute_error':max(err_byframe),
        'energy_pass':quality_ok,'localization_x_mm':None,'localization_z_mm':None}
    cross=h[h.max_Q>=1.]
    if not cross.empty:
        row['localization_x_mm']=float(cross.x_at_peak_mm.iloc[0])
        row['localization_z_mm']=float(cross.z_at_peak_mm.iloc[0])
    return row,h

def analyze(project,cases,save):
    base=project/'results'/TAG
    manifest_file=base/'summaries'/'R5F_B1_design.json'
    if not manifest_file.is_file():fail('Missing R5F_B1_design.json at '+str(manifest_file))
    manifest=json.loads(manifest_file.read_text())
    defined={p['case']:p for p in manifest['cases']}
    if set(defined)!=set(CASES):fail('Design must contain exactly 6 cases')
    data=[];hist={}
    for case in cases:
        row,h=read_case(project,case)
        design=defined[case]
        if abs(float(row['E1_MPa'])-float(design['E1_MPa']))>1e-5 or abs(float(row['G13_MPa'])-float(design['G13_MPa']))>1e-5:
            fail('Material mismatch between generated design and Abaqus export: '+case)
        data.append(row);hist[case]=h
        print('CASE',case,'E1',row['E1_MPa'],'G13',row['G13_MPa'],'Q onset',row['onset_mm'],'energy pass',row['energy_pass'])
    pending=[c for c in CASES if c not in cases]
    report={'stage':'R5F-B1 healthy 3D joint-material pilot','cases_checked':cases,
            'remaining_cases':pending,'complete_6_case_pilot':not pending,
            'all_checked_energy_pass':all(v['energy_pass'] for v in data),
            'training_ready':False,
            'scientific_limits':[
                'Q=1 is a trial-strength screening threshold, not a simulated delamination crack.',
                'All models are nx144 with 4 elements across width; width-edge convergence remains open.',
                'R5E reconstructed interface forces remain provisional; do not use as exact NO traction labels.',
                'Six new joint cases are a data-pipeline pilot, not a sufficient training dataset.',
                'Train/val/test must split by full material case and not by field frame or element.'
            ],'individual_case_quality':data}
    if not save:return report
    summ=base/'summaries';plots=base/'plots'
    summ.mkdir(parents=True,exist_ok=True);plots.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(data).to_csv(summ/'R5F_B1_case_quality.csv',index=False)
    (summ/'R5F_B1_pilot_audit.json').write_text(json.dumps(report,indent=2,default=safejson))
    fig,ax=plt.subplots(figsize=(7,5))
    for p in manifest['cases']:
        active=p['case'] in cases
        ax.scatter(p['E1_MPa'],p['G13_MPa'],s=105 if active else 45,
                   marker='o' if active else 'x', color='tab:blue' if active else 'gray')
        ax.annotate(p['case']+( '' if active else ' pending'), (p['E1_MPa'],p['G13_MPa']),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.scatter(22620,3100,marker='*',s=140,color='black',label='Existing baseline')
    ax.set(xlabel='E1 (MPa)',ylabel='G13 (MPa)',title='Joint material design: completed vs pending')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(plots/'R5F_B1_01_material_design.png',dpi=170);plt.close(fig)
    for plotname,col,ylabel in [('R5F_B1_02_force_displacement.png','force_N','Loading force (N)'),('R5F_B1_03_Q_displacement.png','max_Q','Maximum initiation index Q')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for case,h in hist.items():
            view=h[h.time_s<=.04801]
            ax.plot(view.displacement_mm,view[col],label=case,linewidth=1.6)
        if col=='max_Q':ax.axhline(1.,color='black',linestyle='--',linewidth=1.,label='Trial Q=1')
        ax.set(xlabel='Imposed displacement (mm)',ylabel=ylabel,title='Healthy 3D '+('force' if col=='force_N' else 'initiation screening')+' response')
        ax.legend(fontsize=8);ax.grid(alpha=.25);fig.tight_layout();fig.savefig(plots/plotname,dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for idx,row in enumerate(data):
        if row['onset_mm'] is not None:ax.scatter(idx,row['onset_mm'],s=85)
        ax.text(idx+.03,row['onset_mm'] if row['onset_mm'] is not None else 0.05,str(row['case']),fontsize=9)
    ax.set(xlim=(-.5,max(1,len(data)-.5)),xticks=list(range(len(data))),xticklabels=cases,
           ylabel='Interpolated onset displacement (mm)',title='Trial-strength initiation threshold across cases')
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(plots/'R5F_B1_04_onset_by_case.png',dpi=170);plt.close(fig)
    print('OUTPUT',str(base));return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['selftest','check','run'])
    p.add_argument('--project',default='.')
    p.add_argument('--cases',default='J01,J02')
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    cases=[c.strip() for c in a.cases.split(',') if c.strip()]
    if not cases or len(set(cases))!=len(cases) or any(c not in CASES for c in cases):fail('Choose distinct J01..J06 case IDs')
    report=analyze(Path(a.project).resolve(),cases,a.stage=='run')
    print('R5F-B1',a.stage.upper(),'PASS',len(cases),'cases; remaining',len(report['remaining_cases']))

if __name__=='__main__':main()
