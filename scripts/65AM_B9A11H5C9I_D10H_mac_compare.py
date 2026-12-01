import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

G='H5C9I_D10G'
H='H5C9I_D10H'
NXS=(96,144,192)
ROLLERS=('left','load','right')
CENTERS={'left':4.,'load':12.,'right':20.}


def csv_rows(path):
    if not path.is_file():
        raise FileNotFoundError('Missing '+str(path))
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def history(root,nx):
    tag=G if nx!=192 else H
    f=root/'results'/tag/'csv'/('%s_nx%d_analytic_050_history.csv'%(tag,nx))
    rows=csv_rows(f)
    if len(rows)<5:
        raise RuntimeError('Insufficient saved frames: '+str(f))
    get=lambda k:np.array([float(row[k]) for row in rows],dtype=float)
    d={'time':get('step_time'),'u':np.abs(get('U2_load_mm')),
       'force':np.abs(get('RF2_load_N')),'signed_force':get('RF2_load_N'),
       'left':get('RF2_left_N'),'right':get('RF2_right_N'),
       'pressure':get('max_CPRESS_MPa'),'u3':get('max_abs_U3_beam_mm')}
    if any(not np.all(np.isfinite(d[k])) for k in ('time','u','force','signed_force','left','right','pressure','u3')):
        raise RuntimeError('Missing or nonfinite ODB history: '+str(f))
    if abs(d['u'][-1]-.05)>0.0005 or d['force'][-1]<1.:
        raise RuntimeError('Wrong final load or incomplete displacement: '+str(f))
    if np.any(np.diff(d['u']) < -1e-4):
        raise RuntimeError('Displacement history not approximately monotone: '+str(f))
    d['balance']=d['signed_force']+d['left']+d['right']
    d['path']=str(f)
    return d


def contact(root,nx):
    tag=G if nx!=192 else H
    f=root/'results'/tag/'csv'/('%s_nx%d_analytic_050_contact_nodes.csv'%(tag,nx))
    data=csv_rows(f)
    rows=[dict(roller=r['roller'],x=float(r['x_mm']),y=float(r['y_mm']),z=float(r['z_mm']),
               pressure=float(r['CPRESS_MPa']),node=int(r['node'])) for r in data]
    if not rows:
        raise RuntimeError('No positive CPRESS nodes: '+str(f))
    for role in ROLLERS:
        if not any(r['roller']==role for r in rows):
            raise RuntimeError('CPRESS missing on roller '+role+' nx'+str(nx))
    return rows


def rms_curve(a,b):
    lo=max(0.005,float(a['u'][0]),float(b['u'][0]))
    hi=min(float(a['u'][-1]),float(b['u'][-1]))
    x=np.linspace(lo,hi,150)
    fa=np.interp(x,a['u'],a['force']);fb=np.interp(x,b['u'],b['force'])
    return float(100*np.sqrt(np.mean((fb-fa)**2))/max(np.sqrt(np.mean(fb**2)),1e-12))


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(path,dpi=190);plt.close(fig)
    print('PLOT',path)


def run(root):
    base=root/'results'/H
    plots=base/'plots';summaries=base/'summaries'
    data={n:history(root,n) for n in NXS}
    pressures={n:contact(root,n) for n in NXS}
    rows=[]
    for nx in NXS:
        d=data[nx];r=pressures[nx]
        last_force=float(d['force'][-1]);last_u=float(d['u'][-1]);balance=float(abs(d['balance'][-1]))
        row={'nx':nx,'force_N':last_force,'u_mm':last_u,'stiffness_N_per_mm':last_force/last_u,
             'global_peak_CPRESS_MPa':float(d['pressure'][-1]),
             'global_positive_CPRESS_nodes':len(r),
             'force_balance_N':balance,
             'force_balance_percent':100*balance/max(last_force,1e-12),
             'max_abs_U3_mm':float(d['u3'][-1])}
        for role in ROLLERS:
            subset=[q for q in r if q['roller']==role]
            row[role+'_peak_CPRESS_MPa']=float(max(q['pressure'] for q in subset))
            row[role+'_positive_nodes']=len(subset)
            row[role+'_axial_contact_extent_mm']=float(max(q['x'] for q in subset)-min(q['x'] for q in subset))
        rows.append(row)
    comparisons=[]
    for n1,n2 in ((96,144),(144,192),(96,192)):
        a,b=data[n1],data[n2]
        comparisons.append({'coarse_nx':n1,'fine_nx':n2,
                            'relative_final_force_gap_percent':float(100*abs(a['force'][-1]-b['force'][-1])/max(b['force'][-1],1e-12)),
                            'full_curve_RMS_percent':rms_curve(a,b),
                            'relative_peak_CPRESS_gap_percent':float(100*abs(a['pressure'][-1]-b['pressure'][-1])/max(b['pressure'][-1],1e-12))})
    last=comparisons[1]
    global_stable=last['relative_final_force_gap_percent']<1.0 and last['full_curve_RMS_percent']<2.0
    pressure_stable=last['relative_peak_CPRESS_gap_percent']<10.0
    result={'source':'Saved Abaqus D10G and D10H CSVs; not a synthetic FEM solution',
            'meshes':rows,'comparisons':comparisons,
            'global_nx144_to_192_under_1pct_endpoint_and_2pct_curve':global_stable,
            'nodal_peak_CPRESS_change_below_10pct':pressure_stable,
            'interpretation':'Global force stability is not evidence of local pressure or cohesive damage convergence.',
            'cautions':['Elastic cohesive law only, no damage initiation or delamination.',
                        'Analytical rigid cylinders are axially infinite in Abaqus.',
                        'CPRESS values are nodal contact diagnostics, not integrated reactions.',
                        'No claims of damage strength or local stress convergence from nodal CPRESS alone.']}
    summaries.mkdir(parents=True,exist_ok=True)
    (summaries/'D10H_mesh_comparison.json').write_text(json.dumps(result,indent=2))
    with (summaries/'D10H_mesh_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,5))
    for nx in NXS:
        d=data[nx];ax.plot(d['u'],d['force'],label='Analytical nx%d'%nx)
    ax.set(xlabel='Imposed load-point displacement (mm)',ylabel='Reaction magnitude (N)',
           title='D10H — analytical-roller global response')
    ax.grid(alpha=.25);ax.legend();save(fig,plots/'D10H_01_force_displacement.png')
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(NXS,[row['force_N'] for row in rows],'-o',label='Analytical rollers')
    ax.set(xlabel='Axial divisions nx',ylabel='Final reaction magnitude (N)',
           title='D10H — axial mesh sensitivity at 0.05 mm')
    ax.grid(alpha=.25);ax.legend();save(fig,plots/'D10H_02_force_vs_mesh.png')
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(NXS,[row['global_peak_CPRESS_MPa'] for row in rows],'-o',label='All rollers — max nodal CPRESS')
    for role in ROLLERS:
        ax.plot(NXS,[row[role+'_peak_CPRESS_MPa'] for row in rows],'--o',label=role)
    ax.set(xlabel='Axial divisions nx',ylabel='Maximum positive nodal CPRESS (MPa)',
           title='D10H — local contact-pressure sensitivity')
    ax.grid(alpha=.25);ax.legend();save(fig,plots/'D10H_03_contact_pressure_vs_mesh.png')
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for j,role in enumerate(ROLLERS):
        ax=axs[j]
        for nx in NXS:
            grouped=defaultdict(list)
            for q in pressures[nx]:
                if q['roller']==role:
                    grouped[round(q['x']-CENTERS[role],7)].append(q['pressure'])
            x=sorted(grouped)
            ax.plot(x,[float(np.mean(grouped[v])) for v in x],'-o',label='nx%d'%nx)
        ax.set(xlabel='Axial offset (mm)',title=role+' roller')
        ax.grid(alpha=.25);ax.legend()
    axs[0].set_ylabel('Width-averaged positive nodal CPRESS (MPa)')
    fig.suptitle('D10H — observed contact footprint (nodal diagnostic)')
    save(fig,plots/'D10H_04_roller_contact_footprints.png')
    print('D10H FINAL FORCES (N):',' '.join('nx%d=%.5f'%(r['nx'],r['force_N']) for r in rows))
    print('nx144 to nx192: force gap %.3f%%; curve RMS %.3f%%; peak CPRESS difference %.3f%%'%(
        last['relative_final_force_gap_percent'],last['full_curve_RMS_percent'],last['relative_peak_CPRESS_gap_percent']))
    print('Global force stability gate:', 'PASS' if global_stable else 'NOT YET PASSED')
    print('Nodal CPRESS stability screen:', 'PASS' if pressure_stable else 'NOT YET PASSED')
    print('OUTPUT:',summaries/'D10H_mesh_comparison.json')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',default='.')
    p.add_argument('--stage',required=True,choices=['selftest','run'])
    a=p.parse_args();root=Path(a.project).expanduser().resolve()
    if a.stage=='selftest':
        for nx in (96,144):
            d=history(root,nx);r=contact(root,nx)
            print('D10G REFERENCE PASS: nx%d final force %.6f N; positive CPRESS nodes %d'%(
                nx,d['force'][-1],len(r)))
    else:
        run(root)

if __name__=='__main__':main()
