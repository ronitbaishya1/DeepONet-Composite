#!/usr/bin/env python3
"""D10P-R4B: audit and compare offline graph FE/NO partitions from actual R4 CSVs.

This is not a coupled solver and cannot measure runtime speedup or validate NO error.
Only consumes existing D10P-R4 graph data; does not invoke Abaqus.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R4B'
LOADS=(0.035,0.045,0.050)
CONTACT_X=(4.,12.,20.)


def case_path(root,load):
    return root/'results'/'H5C9I_D10P_R4'/'csv'/('D10P_R4_graph_nodes_%.3fmm.csv'%load)


def parse_case(path):
    if not path.is_file(): raise FileNotFoundError(str(path))
    d=pd.read_csv(path)
    expected={'element','x','z','q','grad','perturbation_response','risk','FEM_assigned','displacement_mm'}
    if not expected.issubset(d.columns):raise ValueError('Missing columns: '+str(expected-set(d.columns)))
    if len(d)!=576 or d.element.nunique()!=576 or d.isnull().any().any():
        raise ValueError('Expected 576 unique, finite cohesive-element rows')
    vals=d[['x','z','q','risk','FEM_assigned']].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or np.min(vals[:,2])<0:raise ValueError('Invalid graph values')
    g=d.groupby('x',sort=True).agg(qmax=('q','max'),riskmax=('risk','max'),fe=('FEM_assigned','max'),n=('element','count'))
    x=g.index.to_numpy(float);q=g.qmax.to_numpy(float);risk=g.riskmax.to_numpy(float)
    orig=g.fe.to_numpy(int).astype(bool)
    if len(x)!=144 or not np.all(g.n.to_numpy()==4) or not np.all(np.diff(x)>0):
        raise ValueError('Expected 144 columns with 4 cohesive elements each')
    if np.any((d.FEM_assigned.to_numpy()!=0)&(d.FEM_assigned.to_numpy()!=1)):
        raise ValueError('Invalid FE labels')
    if not np.all(d.groupby('x').FEM_assigned.nunique().to_numpy()==1):
        raise ValueError('FE allocation is not consistent across the four width rows')
    return d,x,q,risk,orig


def mandatory_columns(x,q,halfwidth=.5,q_gate=.85):
    if len(x)!=len(q):raise ValueError('Mesh mismatch')
    m=np.zeros(len(x),bool)
    peaks=[]
    for a,b in ((5.,11.),(13.,19.)):
        ii=np.flatnonzero((x>=a)&(x<=b))
        if not len(ii):raise ValueError('Missing one initiation region')
        k=int(ii[np.argmax(q[ii])]);peaks.append((float(x[k]),float(q[k])))
        m|=(np.abs(x-x[k])<=halfwidth+1e-6)
    for center in CONTACT_X:m|=(np.abs(x-center)<=halfwidth+1e-6)
    # Absolute pre-onset near-threshold gate (not a physical damage test).
    m|=(q>=q_gate)
    if m[0] or m[-1]: raise ValueError('Unexpected FE anchors at beam endpoints')
    return m,peaks


def optimize_mask(x,q,risk,cap,mandatory,edge_penalty=.25,column_cost=.20):
    """Exact 1D graph-path dynamic program with FE budget and boundary penalty.

    Maximizes sum over FE columns of 0.5*normalised Q + 0.5*R4 risk,
    minus a per-FE cost and a per-internal-boundary penalty.
    All mandatory columns are always FE. End columns are NO.
    """
    n=len(x);cap=int(cap)
    if cap<mandatory.sum():
        raise ValueError('Required FE columns %d exceed budget %d'%(mandatory.sum(),cap))
    if cap>=n:cap=n-2
    utility=.5*risk+.5*q/max(float(q.max()),1e-12)
    neg=-1.e100
    prev=np.full((cap+1,2),neg,float);prev[0,0]=0.
    traces=[]
    for i in range(n):
        cur=np.full_like(prev,neg)
        trace=np.full((cap+1,2,2),-1,np.int16)
        for used in range(cap+1):
            for old in (0,1):
                val=prev[used,old]
                if val < -1e90:continue
                for new in (0,1):
                    if mandatory[i] and new==0: continue
                    if (i==0 or i==n-1) and new==1:continue
                    nu=used+new
                    if nu>cap:continue
                    value=val+new*(utility[i]-column_cost)
                    if i>0 and new!=old:value-=edge_penalty
                    if value>cur[nu,new]:
                        cur[nu,new]=value;trace[nu,new]=used,old
        traces.append(trace);prev=cur
    used=int(np.argmax(prev[:,0]));state=0
    if prev[used,0]<-1e90:raise RuntimeError('No feasible region mask')
    mask=np.zeros(n,bool)
    for i in range(n-1,-1,-1):
        mask[i]=bool(state)
        used,state=map(int,traces[i][used,state])
        if used<0 or state<0:raise RuntimeError('Invalid optimizer traceback')
    if mask.sum()>cap or not np.all(mask[mandatory]):
        raise RuntimeError('Invalid optimized mask')
    return mask


def metrics(x,q,mask,peaks,method,load,mandatory):
    hi=(q>=.85)
    npeak=(q>=.95*max(q))
    def covered(a):return float(np.mean(mask[a])) if a.any() else None
    pindices=[int(np.argmin(abs(x-p[0]))) for p in peaks]
    return dict(displacement_mm=load,method=method,FEM_columns=int(mask.sum()),
        FEM_fraction=float(mask.mean()),NO_fraction=float((~mask).mean()),
        FE_NO_boundaries=int(np.count_nonzero(mask[1:]!=mask[:-1])),
        FE_regions=int(np.count_nonzero(mask&~np.r_[False,mask[:-1]])),
        max_Q=float(q.max()),max_Q_in_NO=float(q[~mask].max()),
        left_peak_x_mm=float(peaks[0][0]),right_peak_x_mm=float(peaks[1][0]),
        left_peak_in_FE=bool(mask[pindices[0]]),right_peak_in_FE=bool(mask[pindices[1]]),
        Q_at_or_above_085_unprotected_columns=int(np.count_nonzero(hi&~mask)),
        top_5pct_Q_columns_in_FE_fraction=covered(npeak),
        mandatory_protected=bool(np.all(mask[mandatory])))


def plot_comparison(out,load,x,q,base,cor,comp,peaks):
    fig,axes=plt.subplots(3,1,figsize=(11,7.4),sharex=True)
    for ax,method,mask in zip(axes,('Original R4','Peak-safe, matched FE budget','Compact, up to 50% FE'),(base,cor,comp)):
        ax.plot(x,q,color='#1D4F91',lw=1.8,label='max Q over width')
        ax.axhline(.85,color='gray',ls='--',lw=.8,label='Q=0.85 screening gate')
        ax.fill_between(x,0,1.02,where=mask,step='mid',color='#F1AC73',alpha=.3,label='FEM allocation')
        for p,v in peaks:ax.plot(p,v,marker='o',color='#B92828',markersize=5)
        ax.set_ylim(0,1.02);ax.set_ylabel('Max Q');ax.set_title('%s | FE %.1f%% | boundaries %d'%(method,100*mask.mean(),np.sum(mask[1:]!=mask[:-1])),fontsize=11)
        ax.grid(alpha=.12)
    axes[-1].set_xlabel('Beam length X (mm)')
    axes[0].legend(loc='upper left',fontsize=8,ncol=3)
    fig.suptitle('D10P-R4B partition comparison at %.3f mm (offline oracle)'%load,fontsize=13)
    fig.tight_layout(rect=[0,0,1,.965])
    fig.savefig(out/'plots'/('D10P_R4B_partition_%.3fmm.png'%load),dpi=180)
    plt.close(fig)


def check_graph(root):
    src=root/'results'/'H5C9I_D10P_R4'/'csv'/'D10P_R4_interface_graph.npz'
    if not src.is_file():raise FileNotFoundError(str(src))
    with np.load(src,allow_pickle=False) as npz:
        if (int(npz['nx']),int(npz['nz']))!=(144,4):raise ValueError('Wrong graph dimensions')
        ed=np.asarray(npz['edges_undirected'],int)
        if ed.shape!=(1004,2) or ed.min()<0 or ed.max()>=576:
            raise ValueError('Unexpected edge inventory')


def do_run(root):
    check_graph(root)
    out=root/'results'/TAG
    for folder in ('plots','csv','summaries'):(out/folder).mkdir(parents=True,exist_ok=True)
    rows=[];diagnostics=[]
    for load in LOADS:
        d,x,q,risk,original=parse_case(case_path(root,load))
        mandatory,peaks=mandatory_columns(x,q,halfwidth=.5,q_gate=.85)
        fair_cap=int(original.sum())
        fair=optimize_mask(x,q,risk,fair_cap,mandatory,edge_penalty=.25,column_cost=.20)
        compact=optimize_mask(x,q,risk,int(np.floor(.50*len(x))),mandatory,edge_penalty=1.25,column_cost=.20)
        rows.extend([metrics(x,q,m,peaks,n,load,mandatory) for n,m in (
            ('original',original),('peak_safe_same_budget',fair),('compact_50percent_cap',compact))])
        for method,m in (('original',original),('peak_safe_same_budget',fair),('compact_50percent_cap',compact)):
            diagnostics.extend([dict(displacement_mm=load,x_mm=float(xx),method=method,
                                     FE=int(mm),column_max_Q=float(qq),mandatory=bool(re))
                                for xx,mm,qq,re in zip(x,m,q,mandatory)])
        plot_comparison(out,load,x,q,original,fair,compact,peaks)
    tab=pd.DataFrame(rows)
    tab.to_csv(out/'summaries'/'D10P_R4B_methods_comparison.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/'csv'/'D10P_R4B_partition_columns.csv',index=False)
    report={'step':TAG,'status':'OFFLINE audit and alternative graph allocations; no FEM/NO solve',
            'sources':'Existing D10P-R4 element risk and trial-Q fields from full Abaqus/Explicit results',
            'methods':{
                'original':'Original R4 masks from submitted files',
                'peak_safe_same_budget':'Enforces both local maxima, roller contact and Q >= 0.85 with exactly the original max FE-column count',
                'compact_50percent_cap':'Allows up to 50% FE to penalize FE/NO boundary count; does not prove better runtime'},
            'limitations':[
                'Risk uses full-domain Abaqus ground-truth stress; cannot serve as an online selector.',
                'Q uses trial strengths, not calibrated glass-epoxy interfacial strengths.',
                'Enforcing peak coverage is a design heuristic; trained NO error may be large elsewhere.',
                'Graph nodes represent cohesive elements but 3D FE slabs and interface constraints have NOT been solved.',
                'No actual time or memory reduction has been measured.',
                'The current four-element width mesh is not a free-edge convergence study.',
                'Partition changes across loads are not coupled through hysteresis or mapping cost.'],
            'rows':tab.to_dict(orient='records')}
    (out/'summaries'/'D10P_R4B_audit.json').write_text(json.dumps(report,indent=2))
    print('\nD10P-R4B PARTITION AUDIT:')
    print(tab[['displacement_mm','method','FEM_fraction','FE_NO_boundaries','left_peak_in_FE','right_peak_in_FE','Q_at_or_above_085_unprotected_columns']].to_string(index=False))
    print('OUTPUT:',out)


def selftest():
    n=144;x=(np.arange(n)+.5)*24./n
    q=np.maximum(np.exp(-((x-7.3)/2)**2),.99*np.exp(-((x-16.6)/2)**2))*.88
    risk=q.copy()
    anchor,peaks=mandatory_columns(x,q)
    for cap in (64,72):
        m=optimize_mask(x,q,risk,cap,anchor)
        assert len(m)==n and m.sum()<=cap and np.all(m[anchor])
        assert all(m[np.argmin(abs(x-p[0]))] for p in peaks)
    e=metrics(x,q,m,peaks,'test',.05,anchor)
    assert e['Q_at_or_above_085_unprotected_columns']==0
    print('D10P-R4B SELFTEST PASS: dual-hotspot protection, FE budget, Q gate, graph-path optimization')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['selftest','run'],required=True)
    ap.add_argument('--project',default='.')
    args=ap.parse_args()
    if args.stage=='selftest':selftest()
    else:do_run(Path(args.project).expanduser().resolve())
