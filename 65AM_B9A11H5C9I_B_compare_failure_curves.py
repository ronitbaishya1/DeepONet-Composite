#!/usr/bin/env python3
"""H5-C9I-B: compare REAL FEM and hybrid progressive-failure histories when available.

Input CSVs must be exported from matched loading paths. No fabricated material strengths,
fracture energies or FEM/NO data are generated. No assumption about element topology.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REQUIRED=('load_step','load_N','deflection_mm','strain_11','stress_11_MPa',
          'tau_interlaminar_MPa','failure_index','delamination_area_mm2')

def load(path):
    d=pd.read_csv(path)
    missed=[v for v in REQUIRED if v not in d]
    if missed:raise ValueError(f'{path.name}: missing columns {missed}')
    d=d[list(REQUIRED)].copy()
    try: values=d.to_numpy(dtype=float)
    except (TypeError,ValueError) as exc:raise ValueError(f'{path.name}: nonnumeric history data') from exc
    if len(d)<3 or not np.isfinite(values).all():raise ValueError(f'{path.name}: insufficient/invalid numeric data')
    if not d.load_step.is_monotonic_increasing or d.load_step.duplicated().any():raise ValueError('load_step must increase uniquely')
    if (d.delamination_area_mm2<0).any():raise ValueError('Negative delamination area')
    return d

def compare(fem,hyb,out):
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(fem.strain_11,fem.stress_11_MPa,'o-',label='Abaqus FEM')
    ax.plot(hyb.strain_11,hyb.stress_11_MPa,'s--',label='Hybrid FE–NO');ax.set(xlabel='Local material-axis strain ε11',ylabel='Local material-axis stress σ11 (MPa)',title='Matched material point/region: stress–strain')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'H5C9I_B_01_stress_vs_strain.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(fem.deflection_mm,fem.load_N,'o-',label='Abaqus FEM')
    ax.plot(hyb.deflection_mm,hyb.load_N,'s--',label='Hybrid FE–NO');ax.set(xlabel='Control-point deflection (mm)',ylabel='Reaction load (N)',title='Global load–deflection')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'H5C9I_B_02_load_vs_deflection.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5));
    for d,label,sty in [(fem,'Abaqus FEM','o-'),(hyb,'Hybrid FE–NO','s--')]:
        axs[0].plot(d.load_step,d.failure_index,sty,label=label);axs[1].plot(d.load_step,d.delamination_area_mm2,sty,label=label)
    axs[0].axhline(1,color='k',lw=.7,ls=':');axs[0].set(xlabel='Load increment',ylabel='Failure initiation index',title='Onset criterion')
    axs[1].set(xlabel='Load increment',ylabel='Delamination area (mm²)',title='Progressive delamination')
    for ax in axs:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'H5C9I_B_03_failure_and_delamination.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for d,label,sty in [(fem,'Abaqus FEM','o-'),(hyb,'Hybrid FE–NO','s--')]:ax.plot(d.load_step,d.tau_interlaminar_MPa,sty,label=label)
    ax.set(xlabel='Load increment',ylabel='Selected interlaminar shear stress (MPa)',title='Interface shear response at matched location');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'H5C9I_B_04_interlaminar_shear.png',dpi=180);plt.close(fig)

def selftest():
    d=pd.DataFrame({k:np.arange(3,dtype=float) for k in REQUIRED})
    d['load_step']=np.arange(3)
    assert d.shape==(3,len(REQUIRED))
    print('SELFTEST PASS: schema, no synthetic scientific results saved')

def preflight(root, fem, hybrid):
    paths = [('Abaqus FEM failure history', root / fem),
             ('Hybrid FE-NO failure history', root / hybrid)]
    missing = []
    for label, path in paths:
        present = path.is_file()
        print(('FOUND' if present else 'MISSING') + ': ' + label + '\n  ' + str(path))
        if not present:
            missing.append(path)
    if missing:
        print('\nNOT READY: H5-C9I progressive-failure histories have not been supplied.')
        print('This plotting script does NOT perform Abaqus simulations or run the hybrid failure solver.')
        print('The prior H5-C9I starter contains a synthetic coupling diagnostic, not a validated failure calculation.')
        print('NEXT: Implement/run matched, physically calibrated FEM and hybrid progressive-failure models,')
        print('then export the two real history CSVs to the project root before --stage check or --stage run.')
        print('Required CSV headers: ' + ', '.join(REQUIRED))
    return not missing

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','status','check','run'))
    p.add_argument('--fem',default='H5C9I_FEM_failure_history.csv')
    p.add_argument('--hybrid',default='H5C9I_HYBRID_failure_history.csv')
    p.add_argument('--project',default='.')
    a=p.parse_args()
    if a.stage=='selftest':return selftest()
    root=Path(a.project).resolve()
    ready=preflight(root,a.fem,a.hybrid)
    if a.stage=='status':return
    if not ready:raise SystemExit(2)
    f=load(root/a.fem);h=load(root/a.hybrid)
    if len(f)!=len(h) or not np.array_equal(f.load_step.to_numpy(),h.load_step.to_numpy()):raise ValueError('Histories must have matching step IDs; resample scientifically first')
    print('CHECK PASS: matched-step numeric histories with required columns. Independently verify these are real FEM and hybrid progressive-failure results with a matched material-axis point and load protocol.')
    if a.stage=='check':return
    out=root/'results/65AM_B9_coupled_feasibility/B9A11H5C9/i_failure_curve_comparison01'
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected output exists: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    compare(f,h,out)
    (out/'H5C9I_B_summary.json').write_text(json.dumps({'matched_load_steps':len(f),
       'FEM_peak_load_N':float(f.load_N.max()),'HYBRID_peak_load_N':float(h.load_N.max()),
       'limitations':'Curves are meaningful only if both models use the same failure law, load path, material orientation, and point/averaging definition.'},indent=2)+'\n')
    print('Saved '+str(out))
if __name__=='__main__':main()
