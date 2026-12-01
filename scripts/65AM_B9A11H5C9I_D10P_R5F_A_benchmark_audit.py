#!/usr/bin/env python3
"""R5F-A: read-only healthy 3D delamination benchmark readiness audit.

This is NOT neural-operator training, a live FE-NO solver or damage validation.
Original user files remain unchanged. Output is written to results/H5C9I_D10P_R5F_A.
"""
import argparse, csv, json, math, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T_N, T_S1, T_S2 = 20.0, 8.0, 8.0  # MPa - explicitly trial strengths, not validated properties
BASE = {'E1':22620.0, 'E2':10810.0, 'G12':6130.0, 'G13':3100.0}
REQUIRED_H = {'time_s','displacement_mm','force_N','max_Q'}
REQUIRED_T = {'t_normal_MPa','t_shear1_MPa','t_shear2_MPa','Q_initiation'}


def check_columns(path, required):
    with path.open(newline='') as f:
        reader=csv.reader(f)
        headers=next(reader, [])
    missing=sorted(required.difference(headers))
    if missing: raise RuntimeError('Missing columns %s in %s'%(missing,path))
    return headers


def case_parameters(stem):
    p=dict(BASE)
    hit=re.search(r'_((?:E1|E2|G12|G13))_(LOW|HIGH)_080$',stem)
    if hit:
        p[hit.group(1)] *= (0.95 if hit.group(2)=='LOW' else 1.05)
    return p


def extract_history(path):
    check_columns(path,REQUIRED_H)
    d=[]
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            try:
                values=(float(r['time_s']),float(r['displacement_mm']),float(r['force_N']),float(r['max_Q']))
            except (TypeError, ValueError) as e: raise RuntimeError('Bad history row in %s'%path) from e
            if not all(math.isfinite(v) for v in values): raise RuntimeError('Nonfinite history value in %s'%path)
            d.append(values)
    if len(d)<2:raise RuntimeError('Insufficient history frames '+str(path))
    arr=np.asarray(d,float)
    if np.any(np.diff(arr[:,0])<0): raise RuntimeError('Nonmonotonic time '+str(path))
    if np.any(arr[:,3]<-1e-10): raise RuntimeError('Negative Q '+str(path))
    onset=None
    crosses=np.where(arr[:,3]>=1)[0]
    if crosses.size:
        i=int(crosses[0])
        if i==0: onset=float(arr[0,1])
        else:
            q1,q2=arr[i-1,3],arr[i,3]
            a=(1-q1)/(q2-q1) if q2>q1 else 1
            onset=float(arr[i-1,1]+a*(arr[i,1]-arr[i-1,1]))
    return arr,onset


def traction_check(path):
    check_columns(path,REQUIRED_T)
    n=0; mismatch=0; errmax=0.;max_q=-1.;samples=0
    # Check all integration-point rows, streaming to limit memory.
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            tn=float(r['t_normal_MPa']); ts=float(r['t_shear1_MPa']);tt=float(r['t_shear2_MPa']);q=float(r['Q_initiation'])
            qc=(max(tn,0.)/T_N)**2+(ts/T_S1)**2+(tt/T_S2)**2
            if not all(math.isfinite(x) for x in (tn,ts,tt,q)):raise RuntimeError('Nonfinite traction '+str(path))
            err=abs(q-qc);tol=1e-7*max(1.,abs(q),abs(qc))
            if err>tol:mismatch+=1
            errmax=max(errmax,err); max_q=max(max_q,q);n+=1
    if n==0:raise RuntimeError('Empty traction field '+str(path))
    return {'rows':n,'inconsistent_q_rows':mismatch,'max_abs_q_difference':errmax,'max_q_from_fields':max_q}


def find_r1_files(root):
    csvdir=root/'results'/'H5C9I_D10P_R1'/'csv'
    if not csvdir.is_dir():raise RuntimeError('Required R1 CSV directory missing: '+str(csvdir))
    return csvdir


def audit(project, quiet=False):
    src=find_r1_files(project)
    hist=sorted(src.glob('H5C9I_D10P_R1_*_history.csv'))
    if not hist:raise RuntimeError('No *_history.csv files in '+str(src))
    entries=[];series=[]
    for h in hist:
        key=h.stem[:-len('_history')]
        field=src/(key+'_cohesive_fields.csv')
        sensors=src/(key+'_sensors.csv')
        arr,onset=extract_history(h)
        tr=traction_check(field) if field.is_file() else None
        if tr and tr['inconsistent_q_rows']:raise RuntimeError('Q labels disagree with trial strengths: '+str(field))
        entry={'case':key,'mesh':192 if '_nx192_' in key else 144 if '_nx144_' in key else None,
               'parameters_MPa':case_parameters(key),'history_csv':str(h.relative_to(project)),
               'traction_csv':str(field.relative_to(project)) if field.is_file() else None,
               'sensors_csv':str(sensors.relative_to(project)) if sensors.is_file() else None,
               'n_frames':len(arr),'max_Q':float(np.max(arr[:,3])),
               'final_force_N':float(arr[-1,2]),'max_displacement_mm':float(np.max(arr[:,1])),
               'onset_displacement_mm':onset,'traction_audit':tr,
               'role':'pilot_calibration_only','trained_neural_operator':False}
        entries.append(entry);series.append((key,arr))
    dec=project/'results'/'H5C9I_D10P_R5E'/'summaries'/'R5E_decision.json'
    r5e=json.loads(dec.read_text()) if dec.exists() else None
    return entries,series,r5e


def run(project):
    entries,series,r5e=audit(project)
    out=project/'results'/'H5C9I_D10P_R5F_A'
    for sub in ('plots','summaries'):(out/sub).mkdir(parents=True,exist_ok=True)
    with (out/'summaries'/'R5F_A_case_manifest.json').open('w') as f:
        json.dump({'purpose':'3D healthy delamination initiation benchmark pilot',
         'trial_cohesive_strength_MPa':{'normal':T_N,'shear_longitudinal':T_S1,'shear_transverse':T_S2},
         'split_policy':'No random frame/element split. Hold out entire independent material combinations. Nx192 reserved for mesh/physics validation, not leakage into test cases.',
         'current_cases':entries},f,indent=2)
    with (out/'summaries'/'R5F_A_case_table.csv').open('w',newline='') as f:
        cols=['case','mesh','E1_MPa','E2_MPa','G12_MPa','G13_MPa','n_frames','max_Q','onset_displacement_mm','final_force_N','has_traction','has_sensors','role']
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for e in entries:
            w.writerow({'case':e['case'],'mesh':e['mesh'],**{k+'_MPa':v for k,v in e['parameters_MPa'].items()},
            'n_frames':e['n_frames'],'max_Q':e['max_Q'],'onset_displacement_mm':e['onset_displacement_mm'],
            'final_force_N':e['final_force_N'],'has_traction':e['traction_csv'] is not None,
            'has_sensors':e['sensors_csv'] is not None,'role':e['role']})
    fig,ax=plt.subplots(figsize=(10,5.6))
    for key,arr in series:
        name=key.split('_nx')[-1].replace('_080','')
        # Sample evenly so plots stay small, preserve all important onset data.
        ax.plot(arr[:,1],arr[:,3],label=name,lw=1.5)
    ax.axhline(1,color='black',ls='--',lw=1,label='Trial initiation threshold Q=1')
    ax.set_xlabel('Measured imposed displacement (mm)');ax.set_ylabel('Maximum healthy initiation index Q')
    ax.set_title('R5F-A: Existing healthy Abaqus cases (not damage evolution)')
    ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);fig.tight_layout()
    fig.savefig(out/'plots'/'R5F_A_01_healthy_Q_curves.png',dpi=175);plt.close(fig)
    if r5e:
        rows=[r for r in r5e.get('all_final_cuts',[]) if r['case']=='XY']
        labels=[r['cut'] for r in rows]
        a=np.arange(len(rows)); width=.34
        fig,ax=plt.subplots(figsize=(7.5,4.7))
        ax.bar(a-width/2,[r['R5D_vector_error_pct'] for r in rows],width,label='R5D averaged stress')
        ax.bar(a+width/2,[r['R5E_vector_error_pct'] for r in rows],width,label='R5E nodal stress estimate')
        ax.set_xticks(a,labels);ax.set_ylabel('Force vector mismatch (%)')
        ax.set_title('Approximate cut-force labels: DO NOT treat as exact')
        ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout()
        fig.savefig(out/'plots'/'R5F_A_02_force_label_uncertainty.png',dpi=175);plt.close(fig)
    mesh144=[e for e in entries if e['mesh']==144]
    distinct=len(set(tuple(sorted(e['parameters_MPa'].items())) for e in mesh144))
    has_non_oat=False
    for e in mesh144:
        changes=sum(abs(e['parameters_MPa'][k]-v)>1e-6 for k,v in BASE.items())
        if changes>=2:has_non_oat=True
    gate={'stage':'R5F-A benchmark readiness, not training',
          'number_of_existing_cases':len(entries),'nx144_cases':len(mesh144),
          'distinct_nx144_parameter_vectors':distinct,
          'has_joint_parameter_variation':has_non_oat,
          'sufficient_for_generalizable_operator_training':False,
          'trial_strengths_not_measured':True,
          'R5E_transfer_labels_provisional':True,
          'R5E_approx_force_gap_Y_top_pct':r5e['Y_TOP_final_force_comparison']['R5E_vector_error_pct'] if r5e else None,
          'next_actions':['Design independent multivariate healthy Abaqus cases with locked case-level train/validation/test splits',
          'Hold back x192 and z-refined models for mesh/free-edge evaluation',
          'Train forward displacement and interface-traction model, only after case-independent data exist',
          'Treat R5E stress-recovered cut forces as diagnostic, not exact supervised labels',
          'Compare whole-domain NO, fixed-region FE-NO, graph-adaptive FE-NO and full Abaqus, reporting total cost']}
    with (out/'summaries'/'R5F_A_readiness.json').open('w') as f:json.dump(gate,f,indent=2)
    print('R5F-A PASS: %d cases; %d independent nx144 property vectors; joint variation=%s'%(len(entries),distinct,has_non_oat))
    print('Created:',out)
    return gate


def selftest():
    fake={'t_normal_MPa':-5.,'t_shear1_MPa':8.,'t_shear2_MPa':0.}
    q=(max(fake['t_normal_MPa'],0)/T_N)**2+(fake['t_shear1_MPa']/T_S1)**2
    assert abs(q-1)<1e-12
    assert case_parameters('H5C9I_D10P_R1_nx144_E1_LOW_080')['E1']==BASE['E1']*.95
    assert case_parameters('H5C9I_D10P_R1_nx144_G13_HIGH_080')['G13']==BASE['G13']*1.05
    print('R5F-A SELFTEST PASS')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['selftest','check','run'],required=True)
    ap.add_argument('--project',default='.')
    a=ap.parse_args();p=Path(a.project).resolve()
    if a.stage=='selftest':selftest()
    elif a.stage=='check':
        rows,_,r5e=audit(p)
        print('CHECK PASS: %d cases; R5E audit %s'%(len(rows),'present' if r5e else 'missing (optional)'))
    else:run(p)
if __name__=='__main__':main()
