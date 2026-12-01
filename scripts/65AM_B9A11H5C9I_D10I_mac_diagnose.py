import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError('Missing %s' % path)
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def vec(rows, name):
    try:
        return np.array([float(row[name]) if row.get(name,'') != '' else np.nan for row in rows])
    except (KeyError,ValueError,TypeError) as e:
        raise RuntimeError('Missing/non-numeric column %s: %s'%(name,e))


def load_history(root,nx):
    if nx==192:
        f=root/'results'/'H5C9I_D10H'/'csv'/'H5C9I_D10H_nx192_analytic_050_history.csv'
    else:
        f=root/'results'/'H5C9I_D10G'/'csv'/('H5C9I_D10G_nx%d_analytic_050_history.csv'%nx)
    rows=read_csv(f)
    u=-vec(rows,'U2_load_mm')
    force=-vec(rows,'RF2_load_N')
    if len(u)<5 or abs(u[-1]-.05)>5e-4 or not np.all(np.diff(u)>-1e-8):
        raise RuntimeError('Incomplete or non-monotone displacement history for nx%d'%nx)
    return {'nx':nx,'u':u,'force':force,
            'pressure':vec(rows,'max_CPRESS_MPa'),
            'u3':vec(rows,'max_abs_U3_beam_mm'),
            'balance':vec(rows,'RF2_balance_N')}


def identify_drop(h):
    df=np.diff(h['force'])
    bad=np.flatnonzero(df < -1e-4)
    if not len(bad):
        return {'negative_increment_count':0,'largest_contiguous_drop_N':0.0}
    groups=[]
    start=last=int(bad[0])
    for idx in bad[1:]:
        idx=int(idx)
        if idx != last+1:
            groups.append((start,last+1))
            start=idx
        last=idx
    groups.append((start,last+1))
    first,end=max(groups,key=lambda g:float(h['force'][g[0]]-h['force'][g[1]]))
    return {'negative_increment_count':int(len(bad)),
            'largest_contiguous_drop_N':float(h['force'][first]-h['force'][end]),
            'drop_start_u_mm':float(h['u'][first]),'drop_end_u_mm':float(h['u'][end]),
            'force_before_drop_N':float(h['force'][first]),
            'force_after_drop_N':float(h['force'][end])}


def saveplot(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=190)
    plt.close(fig)
    print('PLOT:',path)


def plot_force(hists,drop,plots):
    fig,ax=plt.subplots(figsize=(8.0,4.5))
    for nx,h in sorted(hists.items()):
        ax.plot(h['u'],h['force'],label='Analytical nx%d'%nx,linewidth=2)
    if drop['negative_increment_count']:
        ax.axvspan(drop['drop_start_u_mm'],drop['drop_end_u_mm'],alpha=.13,label='nx192 negative-stiffness segment')
    ax.set_xlim(.038,.0502)
    ax.set_ylim(bottom=225)
    ax.set_xlabel('Imposed displacement (mm)')
    ax.set_ylabel('Loading-roller reaction magnitude (N)')
    ax.set_title('D10I | Zoomed load-path anomaly')
    ax.legend(loc='upper left')
    ax.grid(alpha=.25)
    saveplot(fig,plots/'D10I_01_force_path_anomaly.png')


def plot_u3(hists,plots):
    fig,ax=plt.subplots(figsize=(8.0,4.5))
    for nx,h in sorted(hists.items()):
        ax.plot(h['u'],h['u3'],label='nx%d'%nx,linewidth=2)
    ax.set_xlabel('Imposed displacement (mm)')
    ax.set_ylabel('Maximum absolute beam U3 (mm)')
    ax.set_title('D10I | Out-of-plane response')
    ax.legend()
    ax.grid(alpha=.25)
    saveplot(fig,plots/'D10I_02_out_of_plane_mode.png')


def plot_contacts(rows,plots):
    u=-vec(rows,'U2_load_mm')
    fig,ax=plt.subplots(figsize=(8.0,4.5))
    for role in ('left','load','right'):
        y=vec(rows,role+'_positive_CPRESS_nodes')
        ax.plot(u,y,label=role+' roller',linewidth=2)
    ax.set_xlim(.036,.0502)
    ax.set_xlabel('Imposed displacement (mm)')
    ax.set_ylabel('Number of positive-CPRESS nodes')
    ax.set_title('D10I | Contact-node activation (nx192)')
    ax.legend()
    ax.grid(alpha=.25)
    saveplot(fig,plots/'D10I_03_contact_activation.png')


def plot_energy(rows,plots):
    if not np.isfinite(vec(rows,'artificial_energy_over_internal_pct')).any():
        print('ENERGY PLOT SKIPPED: ODB history lacks ALLAE or ALLIE')
        return False
    u=-vec(rows,'U2_load_mm')
    y=vec(rows,'artificial_energy_over_internal_pct')
    fig,ax=plt.subplots(figsize=(8.0,4.5))
    ax.plot(u,y,linewidth=2)
    ax.set_xlabel('Imposed displacement (mm)')
    ax.set_ylabel('|ALLAE / ALLIE| (%)')
    ax.set_title('D10I | Artificial-to-internal energy ratio (nx192)')
    ax.grid(alpha=.25)
    saveplot(fig,plots/'D10I_04_energy_ratio.png')
    return True


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',default='.')
    ap.add_argument('--stage',choices=['selftest','run'],required=True)
    args=ap.parse_args()
    root=Path(args.project).expanduser().resolve()
    h={nx:load_history(root,nx) for nx in (96,144,192)}
    event=identify_drop(h[192])
    print('BASELINE:',[(nx,round(v['force'][-1],4)) for nx,v in h.items()])
    print('nx192 force decrease:',event)
    if args.stage=='selftest':
        print('SELFTEST PASS: three original ODB-derived histories loaded')
        return
    diagpath=root/'results'/'H5C9I_D10I'/'csv'/'D10I_nx192_frame_diagnostics.csv'
    rows=read_csv(diagpath)
    if len(rows)<5:
        raise RuntimeError('D10I nx192 ODB export has too few frames')
    if abs(-float(rows[-1]['U2_load_mm'])-.05)>5e-4:
        raise RuntimeError('D10I diagnostic export is incomplete')
    dest=root/'results'/'H5C9I_D10I'
    plots=dest/'plots';plots.mkdir(parents=True,exist_ok=True)
    plot_force(h,event,plots)
    plot_u3(h,plots)
    plot_contacts(rows,plots)
    plotted=plot_energy(rows,plots)
    focus=[]
    for row in rows:
        umm=-float(row['U2_load_mm'])
        if .041<=umm<=.047:
            focus.append({'u_mm':umm,'force_N':-float(row['RF2_load_N']),
                          'max_U3_mm':float(row['max_abs_U3_beam_mm']),
                          'max_U3_location_mm':[float(row[k]) for k in ('U3_max_x_mm','U3_max_y_mm','U3_max_z_mm')],
                          'left_contact_nodes':int(row['left_positive_CPRESS_nodes']),
                          'load_contact_nodes':int(row['load_positive_CPRESS_nodes']),
                          'right_contact_nodes':int(row['right_positive_CPRESS_nodes']),
                          'max_contact_pressure_MPa':max(float(row[k+'_peak_CPRESS_MPa']) for k in ('left','load','right')),
                          'artificial_energy_over_internal_pct':float(row['artificial_energy_over_internal_pct']) if row.get('artificial_energy_over_internal_pct','') != '' else None})
    all_events=[]
    for nx,v in sorted(h.items()):
        x=identify_drop(v)
        x.update({'nx':nx,'final_force_N':float(v['force'][-1]),'max_U3_mm':float(np.max(v['u3']))})
        all_events.append(x)
    result={'source':'Abaqus histories and per-frame D10I ODB diagnostics; not a new simulation',
            'event_by_mesh':all_events,'nx192_event_detail':focus,
            'global_force_converged':False,
            'energy_plot_created':bool(plotted),
            'next_decision':'Identify contact activation/mode change near u=0.043-0.045 mm; do not activate damage or treat nx192 as converged yet.'}
    (dest/'summaries').mkdir(exist_ok=True,parents=True)
    (dest/'summaries'/'D10I_contact_branch_diagnosis.json').write_text(json.dumps(result,indent=2))
    print('SAVED:',dest/'summaries'/'D10I_contact_branch_diagnosis.json')

if __name__=='__main__':
    main()
