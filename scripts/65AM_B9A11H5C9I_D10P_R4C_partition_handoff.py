#!/usr/bin/env python3
"""D10P-R4C: audit R4B load-to-load domain switching and export FE/NO layout.

Source: existing R4B offline masks calculated from full-domain Abaqus fields.
Does not train a neural operator or run any FE/NO coupling.
All commands are supplied in the ChatGPT conversation, not in a README.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STEP = 'H5C9I_D10P_R4C'
SOURCE = 'H5C9I_D10P_R4B'
METHODS = ('original', 'peak_safe_same_budget', 'compact_50percent_cap')


def intervals(mask: np.ndarray, edges: np.ndarray):
    """Returns contiguous 1D FE and NO segments, including domain-edge spans."""
    mask = np.asarray(mask, dtype=bool)
    assert len(edges) == len(mask) + 1
    runs = []
    start = 0
    for i in range(1, len(mask) + 1):
        if i == len(mask) or mask[i] != mask[start]:
            runs.append(dict(kind='FE' if mask[start] else 'NO',
                             i_start=int(start), i_end=int(i - 1),
                             x_start_mm=float(edges[start]), x_end_mm=float(edges[i]),
                             width_mm=float(edges[i] - edges[start]),
                             n_columns=int(i - start)))
            start = i
    return runs


def grid_edges(x):
    x = np.asarray(x, float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.diff(x) > 0):
        raise ValueError('Invalid x coordinates')
    dx = np.diff(x)
    if not np.allclose(dx, dx[0], rtol=0, atol=1e-5):
        raise ValueError('Not a uniform axial mesh')
    return np.r_[x[0] - dx[0] / 2, (x[:-1] + x[1:]) / 2, x[-1] + dx[-1] / 2]


def check_masks(df):
    require = {'displacement_mm','x_mm','method','FE','column_max_Q','mandatory'}
    if not require.issubset(df.columns):
        raise ValueError('R4B input missing columns: '+str(sorted(require-set(df.columns))))
    if df.duplicated(['method','displacement_mm','x_mm']).any():
        raise ValueError('Duplicate R4B method/displacement/column rows')
    if set(df.method.unique()) != set(METHODS):
        raise ValueError('Unexpected R4B method list')
    times=sorted(float(v) for v in df.displacement_mm.unique())
    if len(times)<2:
        raise ValueError('Need at least two loading states')
    xref=np.sort(df.x_mm.unique())
    if len(xref)!=144:
        raise ValueError('Expected nx144 144 axial columns, got '+str(len(xref)))
    for method in METHODS:
        for t in times:
            g=df[(df.method==method)&(np.isclose(df.displacement_mm,t))].sort_values('x_mm')
            if len(g)!=len(xref) or not np.allclose(g.x_mm.to_numpy(float),xref,atol=1e-5):
                raise ValueError('Missing or reordered columns for '+method+' '+str(t))
            if not g.FE.isin([0,1]).all():
                raise ValueError('FE labels must be binary')
            if method != 'original' and ((g.mandatory.astype(bool)) & (~g.FE.astype(bool))).any():
                raise ValueError('Protected R4B mandatory columns not in FE')
    return times,xref


def test():
    x=np.arange(6)+0.5
    e=grid_edges(x)
    m=np.array([0,1,1,0,1,0],bool)
    runs=intervals(m,e)
    assert [r['kind'] for r in runs]==['NO','FE','NO','FE','NO']
    assert len(runs)==5
    assert runs[1]['x_start_mm']==1 and runs[1]['x_end_mm']==3
    assert [e[i] for i in range(1,6) if m[i]!=m[i-1]]==[1.,3.,4.,5.]
    print('D10P-R4C SELFTEST PASS: grid, regions and interfaces')


def process(project: Path):
    input_csv = project/'results'/SOURCE/'csv'/'D10P_R4B_partition_columns.csv'
    if not input_csv.is_file():
        raise FileNotFoundError('Missing R4B output: '+str(input_csv))
    df=pd.read_csv(input_csv)
    times,x=check_masks(df)
    edges=grid_edges(x)
    if abs(edges[0])>1e-4 or abs(edges[-1]-24)>1e-4:
        raise ValueError('Unexpected beam length or offset: '+str((edges[0],edges[-1])))
    masks={}
    for method in METHODS:
        for t in times:
            g=df[(df.method==method)&(np.isclose(df.displacement_mm,t))].sort_values('x_mm')
            masks[(method,t)]=g.FE.astype(int).to_numpy().astype(bool)
    changes=[];segments=[];boundaries=[]
    for method in METHODS:
        for t in times:
            mask=masks[(method,t)]
            for ri,run in enumerate(intervals(mask,edges),start=1):
                segments.append(dict(method=method,displacement_mm=t,region_id=ri,**run))
            for i in range(1,len(mask)):
                if mask[i]!=mask[i-1]:
                    boundaries.append(dict(method=method,displacement_mm=t,
                                           boundary_id=sum(mask[j]!=mask[j-1] for j in range(1,i+1)),
                                           x_mm=float(edges[i]),left='FE' if mask[i-1] else 'NO',
                                           right='FE' if mask[i] else 'NO',
                                           y_min_mm=0.,y_max_mm=4.,z_min_mm=0.,z_max_mm=8.))
        for a,b in zip(times[:-1],times[1:]):
            ma=masks[(method,a)];mb=masks[(method,b)]
            changes.append(dict(method=method,from_displacement_mm=a,to_displacement_mm=b,
                                columns_switched=int(np.sum(ma!=mb)),
                                NO_to_FE=int(np.sum(~ma & mb)),
                                FE_to_NO=int(np.sum(ma & ~mb)),
                                percent_columns_switched=float(100*np.mean(ma!=mb)),
                                FE_columns_before=int(ma.sum()),FE_columns_after=int(mb.sum())))
    out=project/'results'/STEP
    (out/'summaries').mkdir(parents=True,exist_ok=True)
    (out/'plots').mkdir(exist_ok=True)
    (out/'csv').mkdir(exist_ok=True)
    pd.DataFrame(changes).to_csv(out/'summaries'/'D10P_R4C_switching.csv',index=False)
    pd.DataFrame(segments).to_csv(out/'csv'/'D10P_R4C_regions.csv',index=False)
    pd.DataFrame(boundaries).to_csv(out/'csv'/'D10P_R4C_interfaces.csv',index=False)
    preferred='compact_50percent_cap'
    adaptive='peak_safe_same_budget'
    selected = {m:{str(t): {'FE_fraction':float(masks[(m,t)].mean()),
                           'boundary_locations_x_mm': [float(row['x_mm']) for row in boundaries
                                                    if row['method']==m and row['displacement_mm']==t]}
                   for t in times} for m in (preferred,adaptive)}
    audit={
        'step':STEP,
        'scope':'Offline geometry and load-step switching audit; no FE-NO solve or speed measurement',
        'source':str(input_csv),
        'recommendation':{
            'first_coupling_baseline':preferred,
            'adaptive_comparison':adaptive,
            'reason':'Fixed 3 FE regions and 6 interfaces for first coupling; peak-safe provides a monotonic growing adaptive alternative.'},
        'methods':selected,
        'switches':changes,
        'mesh':{'nx':144,'domain_x_mm':[0,24],'domain_y_mm':[0,4],'domain_z_mm':[0,8]},
        'caveats':['R4B selection uses full-domain Abaqus ground truth; not online.',
                   'Geometric allocation is not equivalent to runtime saving.',
                   'No FE or NO subdomain boundary-value problem has been solved.',
                   'No width-edge mesh convergence yet.',
                   'No calibrated glass-epoxy interface strengths.',
                   'A full 3D FE/NO interface needs field transfer at matching physical surfaces.',
                   'An NO prediction and an error estimator are required before online adaptive switching.']}
    (out/'summaries'/'D10P_R4C_handoff_audit.json').write_text(json.dumps(audit,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(3,1,figsize=(11,5.4),sharex=True,layout='constrained')
    for ax,method in zip(axes,METHODS):
        grid=np.stack([masks[(method,t)].astype(float) for t in times])
        ax.imshow(grid,aspect='auto',interpolation='nearest',cmap='Greys',vmin=0,vmax=1,
                  extent=[float(edges[0]),float(edges[-1]),len(times)-.5,-.5])
        ax.set_yticks(range(len(times)),[str(t) for t in times]);ax.set_ylabel('Load δ (mm)')
        ax.set_title(method.replace('_',' '),fontsize=10)
        for point in [4.,12.,20.]:ax.axvline(point,linestyle=':',color='tab:blue',alpha=.6)
    axes[-1].set_xlabel('Beam length x (mm); dark = FEM, white = NO')
    fig.savefig(out/'plots'/'D10P_R4C_01_partitions_across_load.png',dpi=180)
    plt.close(fig)
    ch=pd.DataFrame(changes)
    fig,ax=plt.subplots(figsize=(9.2,4.8),layout='constrained')
    labels=[f'{a:.3f}→{b:.3f} mm' for a,b in zip(times[:-1],times[1:])]
    w=.25;xs=np.arange(len(labels))
    for i,m in enumerate(METHODS):
        d=ch[ch.method==m].sort_values('from_displacement_mm')
        ax.bar(xs+(i-1)*w,d.columns_switched,width=w,label=m.replace('_',' '))
    ax.set_xticks(xs,labels);ax.set_ylabel('Axial columns whose FE/NO assignment changes')
    ax.set_title('Cost proxy: partition reconfiguration (not measured runtime)')
    ax.legend(fontsize=8)
    fig.savefig(out/'plots'/'D10P_R4C_02_partition_switching.png',dpi=180)
    plt.close(fig)
    print('D10P-R4C RUN PASS:',out)
    print('Switches:')
    print(ch.to_string(index=False))
    print('Compact interfaces at final state:',selected[preferred][str(times[-1])]['boundary_locations_x_mm'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',required=True,choices=('selftest','run'))
    parser.add_argument('--project',default='.')
    args=parser.parse_args()
    if args.stage=='selftest':test()
    else:process(Path(args.project).expanduser().resolve())

if __name__=='__main__':main()
