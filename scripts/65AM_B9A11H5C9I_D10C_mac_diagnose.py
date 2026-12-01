#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

JOBS={48:'H5C9I_D10B_nx48_roller_elastic',96:'H5C9I_D10B_nx96_roller_elastic'}

def parse(path):
    with path.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('No rows in '+str(path))
    return {k:np.array([float(row[k]) for row in rows],float) for k in rows[0]}

def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig);print('PLOT:',path)

def run(project):
    src=project/'results'/'H5C9I_D10B'/'csv'
    dst=project/'results'/'H5C9I_D10C';p=dst/'plots';s=dst/'summaries'
    for folder in (p,s):folder.mkdir(parents=True,exist_ok=True)
    records={};summary={}
    for nx,name in JOBS.items():
        path=src/(name+'_RP_history.csv')
        if not path.is_file():raise FileNotFoundError(str(path))
        h=parse(path);records[nx]=h
        peak=int(np.argmax(np.abs(h['RP_load_RF3_N'])))
        summary[str(nx)]={'frames':len(h['step_time']),
          'final_displacement_mm':float(h['RP_load_U3_mm'][-1]),
          'final_reaction_N':float(h['RP_load_RF3_N'][-1]),
          'peak_abs_reaction_N':float(abs(h['RP_load_RF3_N'][peak])),
          'peak_reaction_displacement_mm':float(h['RP_load_U3_mm'][peak]),
          'final_secant_stiffness_N_per_mm':None if abs(h['RP_load_RF3_N'][-1])<1e-6 or abs(h['RP_load_U3_mm'][-1])<1e-12
                 else float(abs(h['RP_load_RF3_N'][-1]/h['RP_load_U3_mm'][-1])),
          'valid_for_stiffness_comparison':bool(abs(h['RP_load_RF3_N'][-1])>=1e-6)}
    fig,ax=plt.subplots(figsize=(8,5))
    for nx,h in records.items():ax.plot(abs(h['RP_load_U3_mm']),abs(h['RP_load_RF3_N']),'-o',markersize=2.5,label='nx%d'%nx)
    ax.set(xlabel='Loading roller |U3| (mm)',ylabel='Loading roller |RF3| (N)',title='D10C | Measured load force: no sustained contact')
    ax.grid(alpha=.25);ax.legend();save(fig,p/'D10C_01_actual_load_deflection.png')
    fig,ax=plt.subplots(figsize=(8,5))
    for nx,h in records.items():ax.semilogy(abs(h['RP_load_U3_mm']),np.maximum(abs(h['RP_load_RF3_N']),1e-15),'-o',markersize=2.5,label='nx%d'%nx)
    ax.set(xlabel='Loading roller |U3| (mm)',ylabel='|RF3| (N), log scale',title='D10C | Load reaction collapses toward zero')
    ax.grid(alpha=.25);ax.legend();save(fig,p/'D10C_02_force_collapse_log.png')
    # Actual source dimensions from D10B donor report, not a solved deformation plot.
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    from matplotlib.patches import Rectangle,Circle
    ax=axes[0]
    ax.add_patch(Rectangle((-12,0),24,4,facecolor='#8cc8fa',edgecolor='#1d4ed8',alpha=.6))
    for x,y,desc in [(-8,-3,'left'),(0,7,'load'),(8,-3,'right')]:
        ax.add_patch(Circle((x,y),3,fill=False,color='#c2410c',linewidth=1.8));ax.text(x,y,desc,ha='center',va='center',fontsize=9)
    ax.set(xlabel='X (mm)',ylabel='Y (mm)',title='Donor: bending through Y (4 mm)');ax.set_aspect('equal');ax.set_xlim(-13,13);ax.set_ylim(-7,11)
    ax=axes[1]
    ax.add_patch(Rectangle((0,0),24,8,facecolor='#8cc8fa',edgecolor='#1d4ed8',alpha=.6))
    for x,z,desc in [(4,-3,'left'),(12,11,'load'),(20,-3,'right')]:
        ax.add_patch(Circle((x,z),3,fill=False,color='#c2410c',linewidth=1.8));ax.text(x,z,desc,ha='center',va='center',fontsize=9)
    ax.set(xlabel='X (mm)',ylabel='Z (mm)',title='D10B pilot: bending through Z (8 mm)');ax.set_aspect('equal');ax.set_xlim(-1,25);ax.set_ylim(-7,15)
    save(fig,p/'D10C_03_donor_vs_pilot_axis.png')
    diag={}
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    anyrows=False
    for nx in JOBS:
        audit=dst/'csv'/('D10C_nx%d_all_RP_contact_history.csv'%nx)
        if not audit.is_file():continue
        anyrows=True;d=parse(audit);diag[str(nx)]={'final':{k:float(v[-1]) for k,v in d.items()}}
        axes[0].plot(d['step_time'],d['RP_LOAD_RF3_N'],label='load nx%d'%nx)
        axes[0].plot(d['step_time'],d['RP_LEFT_RF3_N']+d['RP_RIGHT_RF3_N'],'--',label='supports nx%d'%nx)
        if np.isfinite(d['max_reported_CPRESS_MPa']).any():
            axes[1].plot(d['step_time'],d['max_reported_CPRESS_MPa'],label='nx%d'%nx)
    if anyrows:
        axes[0].set(xlabel='Step fraction',ylabel='RF3 (N)',title='Load and support reactions');axes[0].legend(fontsize=8);axes[0].grid(alpha=.25)
        axes[1].set(xlabel='Step fraction',ylabel='Maximum reported CPRESS (MPa)',title='ODB contact pressure, if available');axes[1].grid(alpha=.25)
        axes[1].legend(fontsize=8) if axes[1].lines else axes[1].text(.5,.5,'No pressure field exported\nCheck ODB contact diagnostics',ha='center',va='center',transform=axes[1].transAxes)
        save(fig,p/'D10C_04_all_RP_and_contact_audit.png')
    else:
        plt.close(fig)
        print('NOTE: optional D10C Windows contact audit CSVs are not present yet')
    result={'source':'Actual uploaded D10B RP CSV files','per_mesh':summary,'contact_audit':diag,
            'conclusion':'Cannot calculate meaningful bending stiffness until loading force and support reactions persist. Donor and pilot bend about different axes.'}
    (s/'D10C_findings.json').write_text(json.dumps(result,indent=2))
    print('FINDINGS:',s/'D10C_findings.json')
    for nx,q in summary.items():print('nx%s: U_final=%g mm, RF_final=%g N, peak=%g N at %g mm'%(nx,q['final_displacement_mm'],q['final_reaction_N'],q['peak_abs_reaction_N'],q['peak_reaction_displacement_mm']))

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'test.csv';p.write_text('step_time,RP_load_U3_mm,RP_load_RF3_N\n0,0,0\n1,-.05,0\n')
        v=parse(p);assert abs(v['RP_load_U3_mm'][-1]+.05)<1e-10
    print('SELFTEST PASS')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('selftest','run'),default='run');ap.add_argument('--project',default='.')
    args=ap.parse_args()
    if args.stage=='selftest':selftest()
    else:run(Path(args.project).expanduser().resolve())
