#!/usr/bin/env python3
"""D10P-R4: offline graph-based adaptive FE/NO domain-selection prototype.

Reads completed D10P-R1 healthy Abaqus/Explicit CSV fields. It is an oracle
partition analysis; it does NOT train a graph NO, run coupled FEM, or estimate
speedup. In deployment, true Abaqus tractions must be replaced by NO-predicted
tractions with calibrated error/uncertainty indicators.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R4'
CASES={'CENTER':1.0,'E1_LOW':0.95,'E1_HIGH':1.05,'G13_LOW':0.95,'G13_HIGH':1.05}
STRENGTHS=(20.0,8.0,8.0)
LOADS=(0.035,0.045,0.050)
ROLLER_X=(4.0,12.0,20.0)

def csv_file(root,case):
    return root/'results'/'H5C9I_D10P_R1'/'csv'/('H5C9I_D10P_R1_nx144_'+case+'_080_cohesive_fields.csv')

def read_case(root,case):
    src=csv_file(root,case)
    if not src.is_file():
        raise FileNotFoundError('Missing case: '+str(src))
    cols=['frame','displacement_mm','element','integration_point','x_mm','z_mm',
          't_normal_MPa','t_shear1_MPa','t_shear2_MPa']
    df=pd.read_csv(src,usecols=cols)
    if df[cols].isnull().any().any():raise ValueError('Null field(s): '+case)
    frames=[]
    for fid,g in df.groupby('frame',sort=True):
        g=g.sort_values(['element','integration_point'])
        ids=g[['element','integration_point']].to_numpy(np.int64)
        if not frames:base_ids=ids.copy()
        elif not np.array_equal(base_ids,ids):raise ValueError('Inconsistent element/IP inventory in '+case)
        frames.append((int(fid),float(g.displacement_mm.mean()),g))
    ids=frames[0][2][['element','integration_point']].to_numpy(np.int64)
    elems=frames[0][2].element.to_numpy(np.int64)
    xyz=frames[0][2][['x_mm','z_mm']].to_numpy(float)
    coords={}
    for e,p in zip(elems,xyz):
        if int(e) in coords and not np.allclose(coords[int(e)],p,atol=1e-8):
            raise ValueError('Inconsistent element coordinates')
        coords[int(e)]=p
    if len(coords)!=576: raise ValueError('Expected 576 cohesive elements at nx144, got '+str(len(coords)))
    disp=np.array([f[1] for f in frames],float)
    arr=np.stack([f[2][['t_normal_MPa','t_shear1_MPa','t_shear2_MPa']].to_numpy(float)
                  for f in frames])
    return dict(disp=disp,traction=arr,element_labels=elems,ip_labels=ids[:,1],coords=coords)

def tractions_at(d,displacement):
    disp=d['disp'];X=d['traction']
    # Hold frames are near-duplicate values; use only rising loading branch.
    idx=np.flatnonzero(np.diff(disp)>1e-6)
    good=np.r_[0,idx+1]
    xx=disp[good]; vv=X[good]
    if displacement<xx[0] or displacement>xx[-1]:
        raise ValueError('Requested displacement %.6g outside loading branch %.6g..%.6g'%(displacement,xx[0],xx[-1]))
    hi=int(np.searchsorted(xx,displacement,side='left'))
    if hi==0:return vv[0]
    if hi==len(xx):return vv[-1]
    lo=hi-1;w=(displacement-xx[lo])/(xx[hi]-xx[lo])
    return (1-w)*vv[lo]+w*vv[hi]

def element_q(d,displacement):
    t=tractions_at(d,displacement)
    q=(np.maximum(t[:,0],0)/STRENGTHS[0])**2+(t[:,1]/STRENGTHS[1])**2+(t[:,2]/STRENGTHS[2])**2
    elements=d['element_labels'];out={}
    for e,qv in zip(elements,q):out[int(e)]=max(float(qv),out.get(int(e),0.))
    return out

def arrays_baseline(d,values):
    # Ascending z, then ascending x. 4 x 144 structured cohesive element centers.
    pos=d['coords'];order=sorted(pos,key=lambda e:(round(pos[e][1],8),round(pos[e][0],8)))
    x=np.array([pos[e][0] for e in order]);z=np.array([pos[e][1] for e in order])
    ux=np.unique(np.round(x,7));uz=np.unique(np.round(z,7))
    if len(ux)!=144 or len(uz)!=4:raise ValueError('Unexpected cohesive interface mesh grid')
    return order,x,z,ux,uz,np.array([values[e] for e in order],float)

def graph_edges(nx,nz):
    edges=[]
    for j in range(nz):
        for i in range(nx):
            u=j*nx+i
            if i+1<nx:edges.append((u,u+1))
            if j+1<nz:edges.append((u,u+nx))
    return np.array(edges,dtype=np.int32)

def normal(a):
    a=np.asarray(a,float)
    if np.ptp(a)<1e-12:return np.zeros_like(a)
    return (a-np.min(a))/(np.ptp(a))

def make_graph_and_scores(data,disp):
    base=data['CENTER'];qq={k:element_q(d,disp) for k,d in data.items()}
    order,x,z,ux,uz,q=arrays_baseline(base,qq['CENTER'])
    nx,nz=len(ux),len(uz)
    qmat=q.reshape(nz,nx)
    dQdx=np.gradient(qmat,ux,axis=1)
    dQdz=np.gradient(qmat,uz,axis=0)
    gradient=np.sqrt(dQdx**2+dQdz**2)
    sens=[]
    for prop in ('E1','G13'):
        lo=np.array([qq[prop+'_LOW'][e] for e in order])
        hi=np.array([qq[prop+'_HIGH'][e] for e in order])
        sens.append(abs(hi-lo)/0.10) # derivative wrt fractional property change
    material_sensitivity=np.mean(sens,axis=0)
    edge_indicator=(np.isclose(z,uz[0])|np.isclose(z,uz[-1])).astype(float)
    risk=0.55*normal(q)+0.20*normal(gradient.ravel())+0.20*normal(material_sensitivity)+0.05*edge_indicator*normal(q)
    cols=dict(element=np.asarray(order),x=x,z=z,q=q,grad=gradient.ravel(),
              perturbation_response=material_sensitivity,risk=risk)
    return cols,ux,uz,graph_edges(nx,nz)

def select_column_fe(cols,ux,hard_fraction=.45,contact_halfwidth=.5,near_q=.85):
    nx=len(ux);nz=len(cols['x'])//nx
    if nx*nz!=len(cols['risk']):raise ValueError('Graph coordinate mismatch')
    score=cols['risk'].reshape(nz,nx).max(axis=0)
    q=cols['q'].reshape(nz,nx).max(axis=0)
    anchors=np.zeros(nx,bool)
    for rx in ROLLER_X:anchors|=(abs(ux-rx)<=contact_halfwidth)
    # Mandatory high-risk columns before threshold. No need to know post-onset deformation.
    anchors|=(q>=near_q)
    mandatory=anchors.copy()
    # Include one neighbor on both sides of each mandatory block.
    anchors[1:]|=mandatory[:-1];anchors[:-1]|=mandatory[1:]
    limit=int(np.floor(hard_fraction*nx))
    target=int(np.floor(min(hard_fraction, max(float(anchors.mean()), 0.20+0.26*float(q.max())))*nx))
    if anchors.sum()>limit:
        raise ValueError('Mandatory FE coverage %.1f%% exceeds budget %.1f%%; increase budget, do not discard mandatory regions'%(100*anchors.mean(),100*hard_fraction))
    mask=anchors.copy()
    # Graph-smooth prioritization: add highest-score x-neighbors in contiguous slabs.
    while mask.sum()<target:
        candidate=np.zeros(nx,bool)
        candidate[1:] |=mask[:-1]
        candidate[:-1]|=mask[1:]
        candidate &=~mask
        if not candidate.any():candidate=~mask
        choices=np.flatnonzero(candidate)
        pick=int(choices[np.argmax(score[choices])])
        mask[pick]=True
    return mask,score,q,anchors

def regions(mask,ux):
    groups=[];i=0
    while i<len(mask):
        b=bool(mask[i]);j=i
        while j+1<len(mask) and bool(mask[j+1])==b:j+=1
        groups.append({'method':'FEM' if b else 'NO','x_center_min_mm':float(ux[i]),
                       'x_center_max_mm':float(ux[j]),'number_of_axial_columns':int(j-i+1)})
        i=j+1
    return groups

def do_run(root,budget,loads):
    data={k:read_case(root,k) for k in CASES}
    out=root/'results'/TAG
    plots=out/'plots';csvs=out/'csv';summ=out/'summaries'
    for p in (plots,csvs,summ):p.mkdir(parents=True,exist_ok=True)
    rows=[];refs=None;changes=[]
    for disp in loads:
        cols,ux,uz,edges=make_graph_and_scores(data,disp)
        mask,score,qcol,anchors=select_column_fe(cols,ux,budget)
        mask_cells=np.tile(mask,len(uz))
        rows.append({'displacement_mm':disp,'max_Q':float(np.max(cols['q'])),
            'number_of_graph_nodes':len(cols['x']),'undirected_graph_edges':len(edges),
            'FEM_fraction_axial':float(mask.mean()),'NO_fraction_axial':float((~mask).mean()),
            'mandatory_FEM_fraction':float(anchors.mean()),'FE_NO_boundaries':int(np.sum(mask[1:]!=mask[:-1])),
            'FE_slab_count':len([g for g in regions(mask,ux) if g['method']=='FEM']),
            'above_Q_1':bool(np.max(cols['q'])>=1),
            'x_FEM_columns':','.join(str(round(v,6)) for v in ux[mask])})
        if refs is not None:changes.append(float(np.mean(refs!=mask)))
        refs=mask.copy()
        for c in ('element','x','z','q','grad','perturbation_response','risk'):
            if c not in cols:raise KeyError(c)
        pd.DataFrame({**cols,'FEM_assigned':mask_cells.astype(int),
               'displacement_mm':np.full(len(cols['x']),disp)}).to_csv(
              csvs/('D10P_R4_graph_nodes_%0.3fmm.csv'%disp),index=False)
        if disp==loads[0]:
            np.savez_compressed(csvs/'D10P_R4_interface_graph.npz',
                element=cols['element'],x_mm=cols['x'],z_mm=cols['z'],
                edges_undirected=edges,edge_index_directed=np.concatenate([edges,edges[:,::-1]],axis=0).T,
                nx=len(ux),nz=len(uz))
        # Plot map. This is an oracle graph partition from FULL Abaqus fields.
        fig,ax=plt.subplots(figsize=(11,3.7))
        qm=cols['q'].reshape(len(uz),len(ux))
        im=ax.imshow(qm,origin='lower',interpolation='nearest',aspect='auto',extent=[0,24,0,8])
        v=np.diff(mask.astype(int))
        for k in np.flatnonzero(v):ax.axvline((ux[k]+ux[k+1])/2,color='black',alpha=.30,lw=.6)
        for k,flag in enumerate(mask):
            if flag:ax.axvspan(ux[k]-(ux[1]-ux[0])/2,ux[k]+(ux[1]-ux[0])/2,color='red',alpha=.17,lw=0)
        ax.set(xlim=(0,24),ylim=(0,8),xlabel='Beam length X (mm)',ylabel='Width Z (mm)',
               title='Pre-onset oracle partition at %.3f mm | colored: Q | red shade: FE columns'%disp)
        fig.colorbar(im,ax=ax,label='Trial initiation index Q')
        fig.tight_layout();fig.savefig(plots/('D10P_R4_01_partition_%0.3fmm.png'%disp),dpi=170);plt.close(fig)
    tab=pd.DataFrame(rows);tab.to_csv(summ/'D10P_R4_partition_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4))
    for disp in loads:
        col,ux,uz,_=make_graph_and_scores(data,disp)
        ax.plot(ux,col['q'].reshape(len(uz),len(ux)).max(axis=0),label='%.3f mm'%disp)
    ax.axhline(1,color='black',ls='--',alpha=.7,label='trial Q=1')
    ax.set(xlabel='Beam length X (mm)',ylabel='max Q over width',title='Healthy initiation-risk evolution')
    ax.legend();fig.tight_layout();fig.savefig(plots/'D10P_R4_02_risk_evolution.png',dpi=170);plt.close(fig)
    report={'step':TAG,'stage':'offline oracle graph-domain allocation',
      'input_cases':list(data),'loads_mm':list(loads),'FE_budget_fraction':budget,
      'graph':'cohesive interface element-adjacency graph; FE allocation in whole-cross-section x-slabs',
      'fixed_FEM_x_mm':list(ROLLER_X),'mandatory_Q_threshold':0.85,
      'risk_components':{'Q':0.55,'Q_gradient':0.20,'parametric_response_E1_G13':0.20,'width_edge_flag_x_Q':0.05},
      'important_limits':[
        'Partition uses full healthy Abaqus fields: it is an ORACLE, not a deployable inference selector.',
        'E1/G13 +/-5% response variation is NOT neural-operator predictive uncertainty.',
        'Graph nodes are cohesive elements; selecting axial columns maps to full 3D FEM slabs only conceptually.',
        'No graph neural network training or FE/NO interface solver is performed.',
        'FEM fraction is a geometric proxy, not measured compute or wall-time savings.',
        'Healthy Q crossing with assumed strengths is NOT physical crack initiation or propagation.',
        'Only axial mesh resolution has been tested; free-edge z-resolution is not converged.'
      ],'partitions':[{k:v for k,v in r.items() if k!='x_FEM_columns'} for r in rows],
      'changed_column_fraction_between_loads':changes}
    (summ/'D10P_R4_partition_audit.json').write_text(json.dumps(report,indent=2))
    print(tab[['displacement_mm','max_Q','FEM_fraction_axial','FE_NO_boundaries','FE_slab_count']].to_string(index=False))
    print('OUTPUT:',out)

def selftest():
    for nx,nz in ((5,2),(144,4)):
        e=graph_edges(nx,nz)
        assert len(e)==(nx-1)*nz+nx*(nz-1)
        assert (e[:,1]>e[:,0]).all()
    assert abs(sum((np.array([0.,7.5,0.])/np.array(STRENGTHS))**2)-.87890625)<1e-6
    x=np.tile(np.arange(144),4)/6
    z=np.repeat([1.,3.,5.,7.],144)
    cols={'x':x,'z':z,'risk':np.tile(np.exp(-((np.arange(144)-40)/15)**2),4),
          'q':np.tile(.85*np.exp(-((np.arange(144)-40)/15)**2),4)}
    ux=np.arange(144)/6
    mask,score,q,anchors=select_column_fe(cols,ux,.45)
    assert mask.shape==(144,) and mask.mean()<=.45 and np.all(mask[anchors])
    print('D10P-R4 SELFTEST PASS: graph topology, initiation-screen math, budgeted connected FE selection')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','run'],required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--budget',type=float,default=.45)
    p.add_argument('--loads',default='0.035,0.045,0.050')
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:
        loads=tuple(float(x) for x in a.loads.split(','))
        if not 0.15<=a.budget<=1:raise ValueError('budget must be in [0.15,1]')
        if not loads or any(l<=0 or l>=.052 for l in loads):
            raise ValueError('Choose pre-onset loads less than 0.052mm')
        do_run(Path(a.project).expanduser().resolve(),a.budget,loads)
