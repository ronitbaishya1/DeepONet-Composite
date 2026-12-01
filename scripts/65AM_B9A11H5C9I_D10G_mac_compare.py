import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TAG='H5C9I_D10G'
MESHES=(96,144)
METHODS=('faceted','analytic','patch')
COLORS={'faceted':'C0','analytic':'C1','patch':'C2'}


def read_csv(fp):
    with fp.open(newline='') as f:
        rows=list(csv.DictReader(f))
    return rows


def load_history(fp,method):
    rows=read_csv(fp)
    if len(rows)<2:raise RuntimeError('Insufficient history rows '+str(fp))
    if method=='faceted':
        cols=('RP_LOAD_U2_mm','RP_LOAD_RF2_N','RP_LEFT_RF2_N','RP_RIGHT_RF2_N','max_CPRESS_MPa','max_abs_U3_beam_mm')
    else:
        cols=('U2_load_mm','RF2_load_N','RF2_left_N','RF2_right_N','max_CPRESS_MPa','max_abs_U3_beam_mm')
    vals={}
    for col in cols:
        vals[col]=np.asarray([float(r[col]) if r.get(col,'') not in ('','None') else np.nan for r in rows])
    vals['time']=np.asarray([float(r['step_time']) for r in rows])
    vals['u']=np.abs(vals[cols[0]]); vals['signed_load']=vals[cols[1]]; vals['f']=np.abs(vals[cols[1]])
    vals['l']=vals[cols[2]]; vals['r']=vals[cols[3]]
    vals['p']=vals[cols[4]]; vals['u3']=vals[cols[5]]
    if not np.all(np.isfinite(vals['u'])) or not np.all(np.isfinite(vals['f'])):raise RuntimeError('Invalid force/displacement in '+str(fp))
    if abs(vals['u'][-1]-.05)>5e-4 or vals['f'][-1]<=1e-3:
        raise RuntimeError('Unvalidated final displacement or force in '+str(fp))
    if np.any(np.diff(vals['u'])< -1.e-4):raise RuntimeError('Strongly nonmonotone load displacement in '+str(fp))
    return vals


def savefig(fig,where):
    fig.tight_layout();fig.savefig(where,dpi=180);plt.close(fig);print('PLOT:',where)


def curve_rms(ref,model):
    xmin=max(float(np.min(ref['u'])),float(np.min(model['u'])),.005)
    xmax=min(float(np.max(ref['u'])),float(np.max(model['u'])))
    if xmax<=xmin:return None
    x=np.linspace(xmin,xmax,120)
    q=np.interp(x,ref['u'],ref['f']);p=np.interp(x,model['u'],model['f'])
    return 100*float(np.sqrt(np.mean((q-p)**2))/max(np.sqrt(np.mean(q*q)),1e-12))


def run(root):
    base=root/'results'/TAG
    plotdir=base/'plots';outdir=base/'summaries';csvdir=base/'csv';refdir=base/'reference'
    plotdir.mkdir(parents=True,exist_ok=True);outdir.mkdir(parents=True,exist_ok=True)
    cases={}; summaries={}
    for nx in (96,144,192):
        fp=refdir/('D10F_nx%d_history.csv'%nx)
        if fp.exists():cases[('faceted',nx)]=load_history(fp,'faceted')
    for nx in MESHES:
        for method in ('analytic','patch'):
            job='%s_nx%d_%s_050'%(TAG,nx,method)
            fp=csvdir/(job+'_history.csv')
            if fp.exists():cases[(method,nx)]=load_history(fp,method)
            else:print('NOT YET EXPORTED:',job)
    if not cases:raise RuntimeError('No D10F reference or D10G simulation histories found')
    for (method,nx),d in cases.items():
        ff=float(d['f'][-1]);uu=float(d['u'][-1])
        # Balance uses signed load RF; 'f' is absolute by design.
        summaries['%s_nx%d'%(method,nx)]={
            'model':method,'nx':nx,'final_load_N':ff,'final_displacement_mm':uu,
            'endpoint_secant_N_per_mm':ff/uu,'max_CPRESS_MPa':(float(np.nanmax(d['p'])) if np.any(np.isfinite(d['p'])) else None),
            'max_abs_U3_mm':float(d['u3'][-1]) if np.isfinite(d['u3'][-1]) else None,
            'physical_note':'Patch loading is NOT equivalent to roller contact' if method=='patch' else 'Rigid roller contact'}
    fig,ax=plt.subplots(figsize=(9,5.6))
    for method,nx in sorted(cases):
        d=cases[(method,nx)]
        ax.plot(d['u'],d['f'],label='%s nx%d'%(method,nx),color=COLORS[method],linestyle='-' if nx==96 else ('--' if nx==144 else ':'))
    ax.set(xlabel='Prescribed displacement magnitude (mm)',ylabel='Loading reaction magnitude (N)',title='D10G — distinguish roller-contact and beam-mesh effects')
    ax.grid(alpha=.25);ax.legend(ncol=2,fontsize=8)
    savefig(fig,plotdir/'D10G_01_force_displacement.png')
    fig,ax=plt.subplots(figsize=(8,5))
    for method in METHODS:
        pairs=sorted((nx,summaries['%s_nx%d'%(method,nx)]['endpoint_secant_N_per_mm'])
                     for nx in (96,144,192) if '%s_nx%d'%(method,nx) in summaries)
        if pairs:ax.plot([p[0] for p in pairs],[p[1] for p in pairs],'-o',label=method,color=COLORS[method])
    ax.set(xlabel='Axial divisions',ylabel='Endpoint secant stiffness (N/mm)',title='D10G — stiffness across controlled methods')
    ax.grid(alpha=.25);ax.legend()
    savefig(fig,plotdir/'D10G_02_stiffness_by_method.png')
    fig,ax=plt.subplots(figsize=(8,5))
    comparisons={}
    for method in METHODS:
        if (method,96) in cases and (method,144) in cases:
            coarse=cases[(method,96)];fine=cases[(method,144)]
            gap=100*abs(coarse['f'][-1]-fine['f'][-1])/max(fine['f'][-1],1e-9)
            rms=curve_rms(fine,coarse)
            comparisons[method]={'endpoint_gap_percent':float(gap),'force_curve_RMS_percent':rms}
    if comparisons:
        names=list(comparisons);x=np.arange(len(names));w=.35
        ax.bar(x-w/2,[comparisons[m]['endpoint_gap_percent'] for m in names],w,label='Endpoint force')
        ax.bar(x+w/2,[comparisons[m]['force_curve_RMS_percent'] for m in names],w,label='Full curve RMS')
        ax.set_xticks(x,names)
        ax.legend()
    ax.set(ylabel='Relative mesh difference (%)',title='D10G — nx96 versus nx144 (diagnostic only)')
    ax.grid(axis='y',alpha=.25)
    if comparisons:
        savefig(fig,plotdir/'D10G_03_mesh_gap_comparison.png')
    else:
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for method,nx in sorted(cases):
        d=cases[(method,nx)]
        balance=d['l']+d['r']+d['signed_load']
        ax.plot(d['u'],np.abs(balance),label='%s nx%d'%(method,nx),color=COLORS[method],linestyle='-' if nx==96 else ('--' if nx==144 else ':'))
    ax.set(xlabel='Prescribed displacement (mm)',ylabel='Approximate vertical reaction residual (N)',title='D10G — force balance diagnostic')
    ax.grid(alpha=.25);ax.legend(ncol=2,fontsize=8)
    savefig(fig,plotdir/'D10G_04_force_balance.png')
    fig,axs=plt.subplots(1,3,figsize=(13,4.1),sharey=True)
    any_pressure=False
    for k,roller in enumerate(('left','load','right')):
        ax=axs[k]
        for nx in MESHES:
            fp=csvdir/('%s_nx%d_analytic_050_contact_nodes.csv'%(TAG,nx))
            if not fp.exists():continue
            groups=defaultdict(list)
            for r in read_csv(fp):
                if r['roller']==roller:
                    groups[round(float(r['x_mm'])-({'left':4,'load':12,'right':20}[roller]),7)].append(float(r['CPRESS_MPa']))
            if not groups:continue
            vals=sorted((x,np.mean(p)) for x,p in groups.items());any_pressure=True
            ax.plot([x for x,v in vals],[v for x,v in vals],'-o',label='nx%d'%nx)
        ax.set(xlabel='Axial offset from roller centre (mm)',title=roller)
        ax.grid(alpha=.25)
        if ax.lines:ax.legend()
    axs[0].set_ylabel('Mean positive nodal CPRESS (MPa)')
    fig.suptitle('D10G — analytical roller contact-pressure profiles (nodal diagnostic)')
    if any_pressure:savefig(fig,plotdir/'D10G_05_spatial_CPRESS.png')
    else:plt.close(fig)
    summary={'source':'Actual Abaqus CSVs. No fabricated run values.',
             'cases':summaries,'mesh_comparisons':comparisons,
             'limitations':['Analytical roller infinite along width; verify CPRESS distribution and edge behavior.',
                            'Dirichlet patch is a contact-independent diagnostic, not a three-point roller replacement.',
                            'Only nx96 vs nx144 does not constitute full convergence verification.',
                            'Do not use nodal peak CPRESS as a delamination initiation stress.']}
    f=outdir/'D10G_mechanism_comparison.json';f.write_text(json.dumps(summary,indent=2));print('SUMMARY:',f)
    print('Available models:',', '.join('%s nx%d'%(m,n) for m,n in sorted(cases)))
    for method,dat in comparisons.items():print('%s nx96 to nx144 endpoint gap %.3f%%; curve RMS %.3f%%'%(method,dat['endpoint_gap_percent'],dat['force_curve_RMS_percent']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',default='.')
    ap.add_argument('--stage',choices=['selftest','run'],required=True)
    a=ap.parse_args();root=Path(a.project).expanduser().resolve()
    if a.stage=='selftest':
        for nx in (96,144,192):
            fp=root/'results'/TAG/'reference'/('D10F_nx%d_history.csv'%nx)
            if not fp.exists():raise RuntimeError('Missing reference '+str(fp))
            data=load_history(fp,'faceted')
            print('SELFTEST PASS: D10F nx%d, final reaction %.6f N'%(nx,data['f'][-1]))
        return
    run(root)

if __name__=='__main__':main()
