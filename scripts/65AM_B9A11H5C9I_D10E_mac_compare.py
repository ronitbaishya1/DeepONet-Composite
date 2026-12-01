import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NX48 = 'H5C9I_D10D_R3_nx48_gauge_050_history.csv'
NX96 = 'H5C9I_D10E_nx96_gauge_050_history.csv'


def read_history(path):
    if not path.is_file():
        raise FileNotFoundError('Missing CSV: ' + str(path))
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 3:
        raise RuntimeError('Too few CSV frames: ' + str(path))
    def field(name):
        try:
            arr = np.array([float(r[name]) for r in rows], dtype=float)
        except (KeyError, ValueError) as exc:
            raise RuntimeError('Missing/invalid column %s in %s: %s' % (name, path, exc))
        if not np.isfinite(arr).all():
            raise RuntimeError('Nonfinite column '+name+' in '+str(path))
        return arr
    out = {
        'u': np.abs(field('RP_LOAD_U2_mm')),
        'load': np.abs(field('RP_LOAD_RF2_N')),
        'left': field('RP_LEFT_RF2_N'),
        'right': field('RP_RIGHT_RF2_N'),
        'signed_load': field('RP_LOAD_RF2_N'),
        'pressure': field('max_CPRESS_MPa'),
        'out_of_plane': field('max_abs_U3_beam_mm'),
        'balance': field('RF2_sum_N'),
        'gauge_force': field('RF3_gauge_node49_N') if 'RF3_gauge_node49_N' in rows[0] else field('RF3_gauge_N'),
    }
    # Abaqus can report identical displacements on consecutive frames.
    order = np.argsort(out['u'], kind='stable')
    out = {k: v[order] for k,v in out.items()}
    u = out['u']
    if np.any(np.diff(u) < -1.e-10):
        raise RuntimeError('Could not order displacement data')
    keep = np.r_[np.diff(u)>1.e-10, True]
    out = {k:v[keep] for k,v in out.items()}
    if out['u'][-1] < 0.0495 or out['load'][-1] < 1.e-5 or out['pressure'][-1] <= 0:
        raise RuntimeError('Incomplete or contact-free result: ' + str(path))
    return out


def make_plot(dest,title,xlabel,ylabel,data,reference=None):
    fig,ax=plt.subplots(figsize=(8,5))
    for label,(x,y) in data.items():
        ax.plot(x,y,linewidth=1.7,label=label)
    if reference is not None:
        ax.axhline(reference,linewidth=1.0,linestyle='--',color='gray',label='Exploratory 3% line')
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    ax.grid(alpha=.24)
    ax.legend()
    fig.tight_layout();fig.savefig(dest,dpi=180);plt.close(fig)
    print('PLOT:',dest)


def summarize(nx48,nx96,out):
    out.mkdir(parents=True,exist_ok=True)
    plotdir=out/'plots';summarydir=out/'summaries'
    plotdir.mkdir(parents=True,exist_ok=True)
    summarydir.mkdir(parents=True,exist_ok=True)
    labels={'nx48 / R3':nx48,'nx96 / D10E':nx96}
    make_plot(plotdir/'D10E_01_load_deflection.png',
              'Elastic three-point bending: nx48 versus nx96',
              'Magnitude of loading displacement (mm)', 'Magnitude of loading reaction (N)',
              {k:(v['u'],v['load']) for k,v in labels.items()})
    stiffness={k:(v['u'][v['u']>0.001],v['load'][v['u']>0.001]/v['u'][v['u']>0.001]) for k,v in labels.items()}
    make_plot(plotdir/'D10E_02_secant_stiffness.png',
              'Secant stiffness after initial contact',
              'Magnitude of loading displacement (mm)','Force / displacement (N/mm)',stiffness)
    make_plot(plotdir/'D10E_03_max_contact_pressure.png',
              'Maximum reported contact pressure (mesh-dependent)',
              'Magnitude of loading displacement (mm)', 'Maximum CPRESS (MPa)',
              {k:(v['u'],v['pressure']) for k,v in labels.items()})
    make_plot(plotdir/'D10E_04_force_balance.png',
              'Equilibrium: sum of all three roller reactions',
              'Magnitude of loading displacement (mm)', 'Algebraic reaction sum (N)',
              {k:(v['u'],v['balance']) for k,v in labels.items()})
    make_plot(plotdir/'D10E_05_out_of_plane_motion.png',
              'Maximum beam out-of-plane motion',
              'Magnitude of loading displacement (mm)', 'Maximum |U3| (mm)',
              {k:(v['u'],v['out_of_plane']) for k,v in labels.items()})
    low=max(nx48['u'][0],nx96['u'][0],0.005)
    high=min(nx48['u'][-1],nx96['u'][-1])
    if high < 0.0495 or low >= high:
        raise RuntimeError('Displacement ranges do not cover common 0.05 mm comparison')
    grid = np.linspace(low,high,100)
    f48 = np.interp(grid,nx48['u'],nx48['load'])
    f96 = np.interp(grid,nx96['u'],nx96['load'])
    difference = np.abs(f48-f96)/np.maximum(f96,1.e-8)*100.0
    make_plot(plotdir/'D10E_06_pointwise_force_gap.png',
              'Axial mesh difference in loading force (nx96 denominator)',
              'Magnitude of loading displacement (mm)', 'Force difference (%)',
              {'|F48-F96| / |F96|':(grid,difference)},reference=3.0)
    rms = float(np.sqrt(np.mean((f48-f96)**2))/max(float(np.sqrt(np.mean(f96**2))),1.e-9)*100.0)
    def summary(v):
        i=-1
        return {
            'U2_load_mm':float(v['u'][i]),'F_load_N':float(v['load'][i]),
            'secant_stiffness_N_per_mm':float(v['load'][i]/v['u'][i]),
            'left_reaction_N':float(v['left'][i]),
            'right_reaction_N':float(v['right'][i]),
            'force_balance_N':float(v['balance'][i]),
            'max_contact_pressure_MPa':float(v['pressure'][i]),
            'max_out_of_plane_mm':float(v['out_of_plane'][i]),
            'gauge_reaction_N':float(v['gauge_force'][i]),
        }
    s48=summary(nx48);s96=summary(nx96)
    force_gap = abs(s48['F_load_N']-s96['F_load_N'])/max(abs(s96['F_load_N']),1.e-8)*100.0
    stiffness_gap = abs(s48['secant_stiffness_N_per_mm']-s96['secant_stiffness_N_per_mm'])/max(abs(s96['secant_stiffness_N_per_mm']),1.e-8)*100.0
    results = {
        'case':'H5-C9I-D10E',
        'baseline':'H5C9I_D10D_R3_nx48_gauge_050',
        'new_job':'H5C9I_D10E_nx96_gauge_050',
        'nx48':s48,'nx96':s96,
        'endpoint_force_gap_percent':float(force_gap),
        'endpoint_secant_stiffness_gap_percent':float(stiffness_gap),
        'normalized_force_curve_RMS_percent':rms,
        'comparison_range_mm':[float(low),float(high)],
        'notes':['3% is exploratory, not a formal verification criterion.',
                 'Only axial mesh refinement is assessed; thickness and width convergence remain.',
                 'CPRESS maxima are mesh sensitive; use pressure distributions for full contact validation.',
                 'Model is elastic cohesive only; no progressive delamination or failure.',
                 'Material orientation and gauge reaction require mechanics review.']
    }
    resultfile=summarydir/'D10E_axial_mesh_comparison.json'
    resultfile.write_text(json.dumps(results,indent=2))
    print('Endpoint force gap: %.3f%%'%force_gap)
    print('Endpoint secant stiffness gap: %.3f%%'%stiffness_gap)
    print('Normalized curve RMS: %.3f%%'%rms)
    print('SAVED:',resultfile)
    return results


def selftest():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for fname,slope in [('a.csv',6200.),('b.csv',6250.)]:
            with (root/fname).open('w',newline='') as f:
                fields=['RP_LOAD_U2_mm','RP_LOAD_RF2_N','RP_LEFT_RF2_N','RP_RIGHT_RF2_N',
                        'max_CPRESS_MPa','max_abs_U3_beam_mm','RF2_sum_N','RF3_gauge_N']
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for u in np.linspace(0,.05,7):
                    ff=slope*u
                    w.writerow(dict(zip(fields,[-u,-ff,ff/2,ff/2,80*u/.05,.004*u/.05,0.,0.])))
        r=summarize(read_history(root/'a.csv'),read_history(root/'b.csv'),root/'output')
        assert 0.75<r['endpoint_force_gap_percent']<0.85
    print('SELFTEST PASS: synthetic histories, interpolation, all plots and summaries')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','run'],required=True)
    p.add_argument('--project',default='.')
    a=p.parse_args()
    if a.stage=='selftest':
        selftest();return
    root=Path(a.project).expanduser().resolve()
    r48=read_history(root/'results'/'H5C9I_D10D_R3'/'csv'/NX48)
    r96=read_history(root/'results'/'H5C9I_D10E'/'csv'/NX96)
    summarize(r48,r96,root/'results'/'H5C9I_D10E')

if __name__=='__main__':main()
