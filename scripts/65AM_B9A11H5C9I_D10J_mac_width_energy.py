"""D10J Mac comparison. Reads the extracted width/energy CSVs; no Abaqus required."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEP='H5C9I_D10J'
NXS=(96,144,192)
EVENT=(.04279246,.04479246)


def get_rows(root,nx):
    path=root/'results'/STEP/'csv'/('D10J_nx%d_width_energy.csv'%nx)
    if not path.is_file():raise FileNotFoundError('Missing '+str(path))
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)<5:raise RuntimeError('Insufficient data in '+str(path))
    if 'top_U3_width_even_mm' not in rows[0] or 'work_internal_gap_pct' not in rows[0]:
        raise RuntimeError('Missing D10J columns in '+str(path))
    return rows


def vals(rows,key):
    return np.array([float(x[key]) if str(x.get(key,'')).strip() else float('nan') for x in rows],dtype=float)


def near(rows, u):
    a=np.abs(vals(rows,'U2_load_mm'))
    return rows[int(np.argmin(np.abs(a-u)))]


def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)
    print('PLOT',path)


def run(root):
    cases={nx:get_rows(root,nx) for nx in NXS}
    out=root/'results'/STEP
    figs=out/'plots'; figs.mkdir(parents=True,exist_ok=True)
    res=[]
    for nx,r in cases.items():
        u=np.abs(vals(r,'U2_load_mm'))
        force=np.abs(vals(r,'RF2_load_N'))
        work=vals(r,'ALLWK')
        internal=vals(r,'ALLIE')
        mid=(u>=0.041)&(u<=0.046)
        even=vals(r,'top_U3_width_even_mm')
        odd=vals(r,'top_U3_width_odd_mm')
        gap=vals(r,'work_internal_gap_pct')
        res.append({'nx':nx,'final_force_N':float(force[-1]),'final_ALLWK_Nmm':float(work[-1]),
                    'final_ALLIE_Nmm':float(internal[-1]),
                    'final_gap_pct_of_work':float(gap[-1]),
                    'negative_force_increments':int(np.sum(np.diff(force)<-1e-6)),
                    'negative_internal_energy_increments':int(np.sum(np.diff(internal)<-1e-6)),
                    'max_abs_event_even_U3_mm':float(np.nanmax(abs(even[mid]))) if mid.any() else None,
                    'max_abs_event_odd_U3_mm':float(np.nanmax(abs(odd[mid]))) if mid.any() else None,
                    'event_max_even_over_odd':float(np.nanmax(abs(even[mid])/np.maximum(abs(odd[mid]),1e-10))) if mid.any() else None})
    fig,ax=plt.subplots(figsize=(9,5))
    for nx,r in cases.items():
        ax.plot(np.abs(vals(r,'U2_load_mm')),vals(r,'work_internal_gap_pct'),label='nx%d'%nx)
    ax.axvspan(EVENT[0],EVENT[1],alpha=.13)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='100 (ALLWK - ALLIE) / |ALLWK| (%)',
           title='D10J | External-work minus internal-energy gap')
    ax.legend();ax.grid(alpha=.2);save(fig,figs/'D10J_01_energy_gap_vs_displacement.png')
    r=cases[192];u=np.abs(vals(r,'U2_load_mm'))
    fig,ax=plt.subplots(figsize=(9,5))
    for key,label in [('U3_top_z0_mm','Top z=0'),('U3_top_z8_mm','Top z=8'),
                      ('U3_top_z4_mm','Top z=4'),('top_U3_width_even_mm','Even / lateral-sway component'),
                      ('top_U3_width_odd_mm','Odd / symmetric-width component')]:
        ax.plot(u,vals(r,key),label=label)
    ax.axvspan(EVENT[0],EVENT[1],alpha=.13)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='U3 (mm)',title='D10J | nx192 width-parity check at x=12, y=4')
    ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,figs/'D10J_02_nx192_top_width_U3_parity.png')
    fig,ax=plt.subplots(figsize=(9,5))
    for target in [0.04279,0.04329,0.04479,0.05]:
        row=near(r,target)
        pressures=[float(row['load_peak_p_z%d_MPa'%z]) for z in (0,2,4,6,8)]
        ax.plot([0,2,4,6,8],pressures,marker='o',label='u=%.5f mm'%abs(float(row['U2_load_mm'])))
    ax.set(xlabel='Width coordinate z (mm)',ylabel='Nodal peak CPRESS (MPa)',
           title='D10J | nx192 loading-roller pressure across width')
    ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,figs/'D10J_03_nx192_loading_CPRESS_width.png')
    fig,ax=plt.subplots(figsize=(9,5))
    ax.plot(u,vals(r,'ALLWK'),label='ALLWK external work')
    ax.plot(u,vals(r,'ALLIE'),label='ALLIE internal energy')
    ax.axvspan(EVENT[0],EVENT[1],alpha=.13)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='Energy (N mm)',title='D10J | nx192 cumulative work and internal energy')
    ax.legend();ax.grid(alpha=.2);save(fig,figs/'D10J_04_nx192_work_internal_energy.png')
    fig,ax=plt.subplots(figsize=(9,5))
    for nx,r in cases.items():
        ax.plot(np.abs(vals(r,'U2_load_mm')),vals(r,'top_U2_edge_difference_mm'),label='nx%d'%nx)
    ax.axvspan(EVENT[0],EVENT[1],alpha=.13)
    ax.set(xlabel='Imposed displacement (mm)',ylabel='U2(top,z8) - U2(top,z0) (mm)',
           title='D10J | Top-surface vertical-displacement symmetry across width')
    ax.legend();ax.grid(alpha=.2);save(fig,figs/'D10J_05_top_width_U2_symmetry.png')
    summary={'source':'Read-only ODB samples exported by D10J Windows code','nxs':res,
             'guidance':'Opposite-sign U3 on opposite edges can be normal Poisson width deformation. ' +
                        'Compare width-even U3, U2 mismatch, CPRESS across z and the work-energy gap. ' +
                        'Neither nodal pressure nor a single displacement spike establishes instability.'}
    summary['nx192_event_samples']=[{
        'u_mm':abs(float(q['U2_load_mm'])),
        'force_N':abs(float(q['RF2_load_N'])),
        'work_gap_pct':float(q['work_internal_gap_pct']),
        'even_U3_mm':float(q['top_U3_width_even_mm']),
        'odd_U3_mm':float(q['top_U3_width_odd_mm']),
        'top_U2_edge_difference_mm':float(q['top_U2_edge_difference_mm'])}
        for q in [near(cases[192],x) for x in (.04279,.04329,.04479,.05)]]
    summdir=out/'summaries';summdir.mkdir(parents=True,exist_ok=True)
    (summdir/'D10J_width_energy_comparison.json').write_text(json.dumps(summary,indent=2))
    with (summdir/'D10J_mesh_summary.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(res[0]));wr.writeheader();wr.writerows(res)
    for row in res:print('nx%d final %.3f N; energy gap %.3f %% work; negative energy increments %d'%(
        row['nx'],row['final_force_N'],row['final_gap_pct_of_work'],row['negative_internal_energy_increments']))
    print('RESULTS',out)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','run'],required=True)
    p.add_argument('--project',default='.')
    a=p.parse_args();root=Path(a.project).resolve()
    for nx in NXS:
        r=get_rows(root,nx)
        print('DATA PASS nx%d frames %d'%(nx,len(r)))
    if a.stage=='run':run(root)

if __name__=='__main__':main()
