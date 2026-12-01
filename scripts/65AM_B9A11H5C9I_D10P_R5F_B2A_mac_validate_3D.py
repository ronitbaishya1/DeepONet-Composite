#!/usr/bin/env python3
"""R5F-B2A - validate healthy 3D displacement arrays & FE-NO cut histories.
Do not train with Q>=1 or use reconstructed cut forces as verified targets.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SRC='H5C9I_D10P_R5F_B1'
TAG='H5C9I_D10P_R5F_B2A'
XS=[3.5,9.0,11.5,12.5,15.0,20.5]
NODES=13050
TRIAL_CUTOFF=0.045

def die(msg):raise RuntimeError(msg)
def read_csv(p):
    if not p.is_file():die('Missing '+str(p))
    with p.open(newline='') as f:return list(csv.DictReader(f))
def csv_write(p,cols,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def audit_data(project,cases,preview=False):
    b1=project/'results'/SRC
    out=project/'results'/TAG
    mapfile=out/'csv'/'R5F_B2A_cut_node_map.csv'
    cutmap=read_csv(mapfile)
    if len(cutmap)!=710:die('Cut membership map should have 710 entries')
    counts={}
    for r in cutmap:counts[r['cut_id']]=counts.get(r['cut_id'],0)+1
    if len(counts)!=7 or sorted(counts.values())!=[90]*6+[170]:
        die('Incorrect cut map membership counts '+str(counts))
    mapping={}
    for row in cutmap:
        key=(row['cut_id'],int(row['node_label']))
        if key in mapping:die('Duplicate cut membership '+str(key))
        mapping[key]=int(row['global_index'])
    metrics=[];train=[];plots=[];baseline_labels=None;baseline_coords=None
    for case in cases:
        p=out/'npz'/('R5F_B2A_'+case+'_full3D_U.npz')
        auditfile=out/'summaries'/('R5F_B2A_'+case+'_audit.json')
        if not p.is_file() or not auditfile.is_file():die('Missing NPZ/audit for '+case)
        audit=json.loads(auditfile.read_text())
        if hashlib.sha256(p.read_bytes()).hexdigest()!=audit['U_npz_sha256']:
            die('Checksum mismatch in '+p.name)
        with np.load(p,allow_pickle=False) as data:
            labels=data['node_labels'];coords=data['coordinates_mm'];u=data['U_mm']
            cutu=data['cut_U_mm'];cutlab=data['cut_node_labels']
            fi=data['frame_indices'];times=data['times_s'];disp=data['imposed_displacement_mm'];load=data['load_force_N']
            if labels.shape!=(NODES,) or coords.shape!=(NODES,3):die('Bad mesh shape for '+case)
            if u.shape!=(len(times),NODES,3) or cutu.shape!=(len(times),700,3):
                die('Bad U array shape for '+case)
            if len(times)<80 or abs(float(times[-1])-.054)>.0002:die('Incomplete times for '+case)
            if np.any(np.diff(times)<=0) or np.any(np.diff(fi)<=0):die('Non-increasing times/frames')
            if not np.isfinite(u).all() or not np.isfinite(cutu).all():die('Non-finite U values for '+case)
            if len(np.unique(labels))!=NODES or len(np.unique(cutlab))!=700:die('Label duplicate error')
            if baseline_labels is None:baseline_labels=labels.copy();baseline_coords=coords.copy()
            elif not (np.array_equal(labels,baseline_labels) and np.array_equal(coords,baseline_coords)):
                die('Mesh coordinate/order differs from other case '+case)
            lookup={int(n):i for i,n in enumerate(labels)}
            indices=np.array([lookup[int(n)] for n in cutlab],dtype=int)
            if np.max(np.abs(u[:,indices,:]-cutu))>1e-8:
                die('Cut U is not consistent with full 3D U in '+case)
            # Cohesive twin coordinates must remain distinct DOF identifiers.
            if len(set(map(tuple,coords)))!=12325:die('Unexpected number of distinct node coordinates')
            for (_,label),j in mapping.items():
                if int(labels[j])!=label:die('Cut node map/order mismatch '+case)
            hist=read_csv(b1/'csv'/('%s_nx144_%s_080_history.csv'%(SRC,case)))
            by_fi={int(h['frame']):h for h in hist}
            if len(by_fi)<len(fi):die('B1 history incomplete')
            maxq=np.empty(len(fi),dtype=float)
            for k,n in enumerate(fi):
                h=by_fi.get(int(n))
                if not h:die('No matching B1 history frame '+str(n))
                if abs(float(h['time_s'])-float(times[k]))>2e-7:die('History time mismatch')
                if abs(float(h['displacement_mm'])-float(disp[k]))>1e-6:die('History displacement mismatch')
                if abs(float(h['force_N'])-float(load[k]))>2e-3:die('History force mismatch')
                maxq[k]=float(h['max_Q'])
            mask=(disp<=TRIAL_CUTOFF+1e-8)&(maxq<1.0)
            nmask=int(np.sum(mask))
            if nmask<20:die('Unexpectedly few pre-initiation frames for '+case)
            for k in np.flatnonzero(mask):
                train.append({'case':case,'frame':int(fi[k]),'time_s':float(times[k]),
                     'displacement_mm':float(disp[k]),'force_N':float(load[k]),
                     'max_Q':float(maxq[k]),'U_npz':p.name,'U_array_row':int(k),
                     'training_eligible':'yes','target_type':'healthy_3D_displacements'})
            # Choose a shared pre-initiation visualization at about 0.044 mm.
            cut_ix=int(np.argmin(np.abs(disp-.044)))
            if disp[cut_ix]>TRIAL_CUTOFF or maxq[cut_ix]>=1:
                cut_ix=int(np.flatnonzero(mask)[-1])
            means={}
            for x in XS:
                c='X_%04.1f'%x
                locs=np.array([v for (a,n),v in mapping.items() if a==c],dtype=int)
                means[x]=float(u[cut_ix,locs,1].mean())
            metrics.append({'case':case,'frames':len(fi),'beam_nodes':NODES,
                'cut_unique_nodes':len(cutlab),'preinit_eligible_frames':nmask,
                'max_abs_U_mm':float(np.max(np.abs(u))),
                'preinit_last_displacement_mm':float(np.max(disp[mask])),
                'first_saved_onset_mm':float(next((disp[k] for k in range(len(fi)) if maxq[k]>=1),np.nan)),
                'end_displacement_mm':float(disp[-1]),'last_Q':float(maxq[-1]),
                'full_3D_U_complete':'yes','source_fields':'U only - NO force tractions'})
            if case in (cases[0],cases[-1]):
                # Copy only small slices for plots, not whole 4D training array.
                slice_ids=np.flatnonzero(np.abs(coords[:,2]-4.)<1e-6)
                plots.append({'case':case,'x':coords[slice_ids,0].copy(),
                    'y':coords[slice_ids,1].copy(),'u2':u[cut_ix,slice_ids,1].astype(float).copy(),
                    'cross_x':np.array(XS),'cross_u2':np.array([means[x] for x in XS]),
                    'visual_displacement_mm':float(disp[cut_ix])})
        print('CHECK PASS',case,'frames',len(fi),'pre-initiation eligible',nmask,
              'cut unique nodes',len(cutlab))
    return metrics,train,plots,{'cut_counts':counts,'all_cases_same_mesh':True,
         'trial_Q_threshold_only':True,'force_transfer_verified':False,
         'preinitiation_max_load_mm':TRIAL_CUTOFF}

def render(root,metrics,plots):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'results'/TAG/'plots';out.mkdir(parents=True,exist_ok=True)
    if plots:
        p=plots[0];fig,ax=plt.subplots(figsize=(10.5,3.5))
        points=ax.scatter(p['x'],p['y'],c=p['u2'],s=9,cmap='viridis',edgecolors='none')
        fig.colorbar(points,ax=ax,label='Vertical displacement U2 (mm)')
        ax.axhline(2,linestyle='--',linewidth=1,label='cohesive interface Y=2')
        ax.set(xlabel='Beam length X (mm)',ylabel='Thickness Y (mm)',
               title='%s healthy U2 at %.4f mm imposed displacement (Z=4 mm)'%(p['case'],p['visual_displacement_mm']))
        ax.legend(loc='upper right');fig.tight_layout()
        fig.savefig(out/'R5F_B2A_01_midwidth_U2.png',dpi=165);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4))
        for pp in plots:
            ax.plot(pp['cross_x'],pp['cross_u2'],marker='o',label=pp['case'])
        ax.set(xlabel='X cut position (mm)',ylabel='Mean vertical U2 on plane (mm)',
               title='Displacement profiles at six proposed FE–NO cuts')
        ax.grid(alpha=.25);ax.legend();fig.tight_layout()
        fig.savefig(out/'R5F_B2A_02_six_cut_U2.png',dpi=165);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    nm=[m['case'] for m in metrics];valid=[m['preinit_eligible_frames'] for m in metrics]
    total=[m['frames'] for m in metrics]
    loc=np.arange(len(nm));ax.bar(loc,total,label='All saved frames',alpha=.55)
    ax.bar(loc,valid,label='Healthy pre-initiation training eligible')
    ax.set_xticks(loc,nm);ax.set(ylabel='Field frames',title='Usable pre-initiation frames vs complete elastic histories')
    ax.legend();fig.tight_layout();fig.savefig(out/'R5F_B2A_03_data_coverage.png',dpi=165);plt.close(fig)

def selftest():
    # No Abaqus or source dataset required for the lightweight local numeric test.
    nodes=np.arange(1,12,dtype=np.int32)
    a=np.arange(2*11*3,dtype=np.float32).reshape(2,11,3)
    cuts=np.array([0,3,5])
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        q=Path(tmp)/'x.npz'
        np.savez_compressed(q,node_labels=nodes,U_mm=a,cut_U_mm=a[:,cuts,:])
        with np.load(q,allow_pickle=False) as z:
            assert np.array_equal(z['U_mm'][:,cuts,:],z['cut_U_mm'])
    print('SELFTEST PASS: compressed arrays preserve exact cut values')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--cases',default='J01,J02,J03,J04,J05,J06')
    a=p.parse_args();cases=[x.strip().upper() for x in a.cases.split(',') if x.strip()]
    if not cases or any(x not in ['J0%d'%n for n in range(1,7)] for x in cases):die('Invalid --cases')
    if a.stage=='selftest':selftest();return
    root=Path(a.project).resolve();metrics,train,plots,audit=audit_data(root,cases)
    if a.stage=='check':return
    result=root/'results'/TAG
    csv_write(result/'summaries'/'R5F_B2A_case_quality.csv',list(metrics[0]),metrics)
    csv_write(result/'csv'/'R5F_B2A_preinitiation_sample_index.csv',list(train[0]),train)
    audit.update({'cases':cases,'case_count':len(cases),'training_eligible_frames':len(train),
      'disclaimer':'Train/test split MUST be by full material case; no cross-case claims from this six-case pilot.',
      'status':'Ready for controlled dataset expansion, not yet full coupled FE-NO training'})
    (result/'summaries'/'R5F_B2A_readiness.json').write_text(json.dumps(audit,indent=2))
    render(root,metrics,plots)
    print('R5F-B2A RUN PASS',len(train),'pre-initiation case-frame indices; plots and summaries created')

if __name__=='__main__':main()
