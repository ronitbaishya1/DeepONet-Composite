#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R5F-C2: read-only Mac/VS Code DeepONet component and hotspot audit.

Uses the original C1 model definition, C0 dataset lock, C1 best checkpoint,
and existing R5F-B2B 3D Abaqus NPZ files. Never trains or changes checkpoints.
All physical initiation values refer to an assumed elastic cohesive threshold,
not modeled crack initiation or propagation.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C1_FILE='65AM_B9A11H5C9I_D10P_R5F_C1_deeponet_pilot.py'
STRESS_NAMES=('S33','S13','S23')
NEAR_TARGETS=(0.30,0.55,0.72,0.85,0.94)
CASE_SET={'val':('K11','K12'),'test':('K07','K08')}

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read_c1(root):
    path=root/'scripts'/C1_FILE
    if not path.is_file():raise FileNotFoundError('Missing original C1 script: '+str(path))
    spec=importlib.util.spec_from_file_location('R5F_C1_original_for_R5F_C2',str(path))
    c1=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c1)
    return c1

def selected_cases(lock,cohort):
    allowed=('val','test') if cohort=='all' else (cohort,)
    found=[r for r in lock['cases'] if r['split'] in allowed]
    if not found:raise RuntimeError('No %s cases found in C0 lock'%cohort)
    for r in found:
        if r['case'] not in CASE_SET[r['split']]:
            raise RuntimeError('Unexpected held-out case; verify locked split: '+str(r))
    return found

def verify_source(root,cohort):
    c1=read_c1(root)
    lock,fu,fs=c1.load_lock(root)
    if lock['stress_channel_order']!=list(STRESS_NAMES):
        raise RuntimeError('Stress channel order changed: '+str(lock['stress_channel_order']))
    src=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'
    ckpath=root/'results'/'H5C9I_D10P_R5F_C1'/'checkpoints'/'best.pt'
    if not ckpath.is_file():raise FileNotFoundError('C1 best checkpoint missing: '+str(ckpath))
    ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    if ck['split']!=lock['splits']:
        raise RuntimeError('C1 checkpoint split does not match C0 locked split')
    if ck.get('stress_order')!=list(STRESS_NAMES):
        raise RuntimeError('Checkpoint stress channel order mismatch')
    records=selected_cases(lock,cohort)
    curvesfile=root/'results'/'H5C9I_D10P_R5F_C1'/'summaries'/'R5F_C1_heldout_Q_curves.json'
    if not curvesfile.is_file():
        raise FileNotFoundError('Missing C1 held-out Q curves used for onset comparison: '+str(curvesfile))
    savedcurves=json.loads(curvesfile.read_text())
    if any(r['case'] not in savedcurves for r in records):
        raise RuntimeError('C1 onset curves do not include all requested held-out cases')
    for r in records:
        p=src/r['file']
        if not p.is_file():raise FileNotFoundError('Missing full 3D NPZ: '+str(p))
        if r.get('sha256') and sha256(p)!=r['sha256']:
            raise RuntimeError('NPZ checksum differs from locked C0 manifest: '+r['case'])
    if fs.shape!=(2304,6) or fu.shape!=(13050,4):
        raise RuntimeError('Unexpected mesh/trunk feature shapes')
    return c1,lock,fu,fs,src,ck,ckpath,records

def q_from_stress(physical_s):
    s=np.asarray(physical_s,dtype=np.float64)
    return (np.maximum(s[...,0],0.)/20.)**2+(s[...,1]/8.)**2+(s[...,2]/8.)**2

def q_element(q):
    return np.asarray(q).reshape(576,4).max(axis=1)

def pick_frames(case):
    ids=np.asarray(case.eligible,dtype=int)
    qs=case.q[ids]
    result=[]
    for target in NEAR_TARGETS:
        cand=int(ids[np.argmin(np.abs(qs-target))])
        if cand not in result:result.append(cand)
    return sorted(result)

def component_row(case,frame,region,reference,predicted,refq):
    err=predicted-reference
    mae=np.mean(np.abs(err),axis=0)
    rms=np.sqrt(np.mean(err**2,axis=0))
    ref_rms=np.sqrt(np.mean(reference**2,axis=0))
    rows=[]
    for k,name in enumerate(STRESS_NAMES):
        rows.append(dict(case=case.case,split=case.params['split'],frame=frame,
                         displacement_mm=float(case.disp[frame]),reference_maxQ=float(refq),
                         region=region,component=name,MAE_MPa=float(mae[k]),
                         RMSE_MPa=float(rms[k]),reference_RMS_MPa=float(ref_rms[k]),
                         relative_RMS_pct=float(100*rms[k]/ref_rms[k]) if ref_rms[k]>1e-4 else '',
                         signed_bias_MPa=float(err[:,k].mean()),
                         n_integration_points=len(reference)))
    return rows

def hotspot_diagnostics(case,frame,xz,refq,hatq):
    qe=q_element(refq);qp=q_element(hatq)
    xx=xz[:,0]; zz=xz[:,1]
    left=(xx>=6.)&(xx<=9.)
    right=(xx>=15.)&(xx<=18.)
    topk=max(1,int(math.ceil(.10*len(qe))))
    rtop=set(np.argsort(qe)[-topk:].tolist());ptop=set(np.argsort(qp)[-topk:].tolist())
    result={'case':case.case,'split':case.params['split'],'frame':frame,
            'displacement_mm':float(case.disp[frame]),
            'reference_maxQ':float(np.max(qe)), 'predicted_maxQ':float(np.max(qp)),
            'maxQ_bias':float(np.max(qp)-np.max(qe)),
            'element_Q_MAE':float(np.mean(np.abs(qp-qe))),
            'top10pct_overlap_recall':float(len(rtop & ptop)/len(rtop))}
    ii=int(np.argmax(qe));jj=int(np.argmax(qp))
    result['global_peak_distance_mm']=float(np.linalg.norm(xz[ii]-xz[jj]))
    result['reference_peak_X_mm']=float(xz[ii,0]); result['reference_peak_Z_mm']=float(xz[ii,1])
    result['predicted_peak_X_mm']=float(xz[jj,0]);result['predicted_peak_Z_mm']=float(xz[jj,1])
    for name,mask in [('left',left),('right',right)]:
        valid=np.flatnonzero(mask)
        if not len(valid):raise RuntimeError('Hotspot patch empty for '+name)
        ir=int(valid[np.argmax(qe[valid])]); ip=int(valid[np.argmax(qp[valid])])
        result[name+'_reference_maxQ']=float(qe[ir]);result[name+'_predicted_maxQ']=float(qp[ip])
        result[name+'_Q_bias']=float(qp[ip]-qe[ir])
        result[name+'_local_peak_distance_mm']=float(np.linalg.norm(xz[ir]-xz[ip]))
        result[name+'_reference_X_mm']=float(xz[ir,0]);result[name+'_reference_Z_mm']=float(xz[ir,1])
        result[name+'_predicted_X_mm']=float(xz[ip,0]);result[name+'_predicted_Z_mm']=float(xz[ip,1])
        d=np.sqrt(np.sum((xz[list(ptop)]-xz[ir])**2,axis=1))
        result[name+'_top10_within_1mm']=int(np.min(d)<=1.)
    result['both_hotspots_in_predicted_top10_neighborhood']=int(
        result['left_top10_within_1mm'] and result['right_top10_within_1mm'])
    return result

def ablation_rows(case,frame,reference,predicted):
    qref=q_from_stress(reference);qpred=q_from_stress(predicted)
    refmax=float(qref.max());baseerr=abs(float(qpred.max())-refmax)
    data=[]
    for ch,name in enumerate(STRESS_NAMES):
        altered=predicted.copy(); altered[:,ch]=reference[:,ch]
        newmax=float(q_from_stress(altered).max())
        data.append(dict(case=case.case,split=case.params['split'],frame=frame,
                         reference_maxQ=refmax,predicted_maxQ=float(qpred.max()),
                         component_replaced=name,
                         original_absolute_maxQ_error=baseerr,
                         after_replacement_absolute_maxQ_error=abs(newmax-refmax),
                         error_change_when_replaced=baseerr-abs(newmax-refmax)))
    return data

def csv_write(path,rows):
    if not rows:raise ValueError('Empty table '+str(path))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)

def make_plots(plots,comps,hot,abl,maps,curves):
    import matplotlib.pyplot as plt
    # 1. Component error, absolute units, and normalized reference RMS
    near=[r for r in comps if r['region']=='all' and .8<=r['reference_maxQ']<.98]
    if not near:near=[r for r in comps if r['region']=='all']
    names=list(STRESS_NAMES)
    fig,axes=plt.subplots(1,2,figsize=(11,4.1))
    mean_mae=[np.mean([r['MAE_MPa'] for r in near if r['component']==n]) for n in names]
    mean_ref=[np.mean([r['reference_RMS_MPa'] for r in near if r['component']==n]) for n in names]
    xx=np.arange(3)
    axes[0].bar(xx,mean_mae);axes[0].set_xticks(xx,names);axes[0].set_ylabel('Mean absolute error [MPa]')
    axes[0].set_title('Near-threshold component error')
    axes[1].bar(xx,mean_ref);axes[1].set_xticks(xx,names);axes[1].set_ylabel('Reference RMS magnitude [MPa]')
    axes[1].set_title('Reference component scale')
    fig.suptitle('C2: cohesive-stress components (not force equilibrium)');fig.tight_layout()
    fig.savefig(plots/'R5F_C2_01_component_errors.png',dpi=170);plt.close(fig)
    # 2. Pre-init Q vs Qhat
    fig,ax=plt.subplots(figsize=(6.5,5))
    for split,marker in [('val','o'),('test','s')]:
        rows=[r for r in hot if r['split']==split]
        ax.scatter([r['reference_maxQ'] for r in rows],[r['predicted_maxQ'] for r in rows],
                   s=38,marker=marker,alpha=.8,label=split)
    ax.plot([0,1.5],[0,1.5],'--',color='gray',linewidth=1)
    ax.axhline(1,ls=':',color='gray');ax.set_xlim(0,1.5);ax.set_ylim(0,1.5)
    ax.set_xlabel('Abaqus max Q');ax.set_ylabel('DeepONet max Q')
    ax.set_title('C2: selected healthy frames; diagonal = exact agreement');ax.legend()
    fig.tight_layout();fig.savefig(plots/'R5F_C2_02_preinit_Q_bias.png',dpi=170);plt.close(fig)
    # 3. Map; choose held-out K08 if available, else case with strongest ref
    chosen=next((x for x in maps if x['case']=='K08'),None)
    if chosen is None:chosen=max(maps,key=lambda x:x['ref_maxQ'])
    vmax=max(float(chosen['qref'].max()),float(chosen['qpred'].max()),.2)
    xz=chosen['xz'];ref=chosen['qref'];pred=chosen['qpred']
    fig,axs=plt.subplots(1,3,figsize=(13,3.8),sharex=True,sharey=True)
    for ax,c,title in zip(axs,[ref,pred,np.abs(pred-ref)],['Abaqus Q','DeepONet Q','Absolute element Q error']):
        sc=ax.scatter(xz[:,0],xz[:,1],c=c,cmap='viridis',s=15,vmin=0,vmax=(vmax if title!='Absolute element Q error' else None))
        ax.set_title(title);ax.set_xlabel('X [mm]')
        fig.colorbar(sc,ax=ax,shrink=.75)
    axs[0].set_ylabel('Z [mm]')
    fig.suptitle('%s at healthy Q ≈ %.3f (not full fracture)'%(chosen['case'],chosen['ref_maxQ']))
    fig.tight_layout();fig.savefig(plots/'R5F_C2_03_hotspot_Q_maps.png',dpi=160);plt.close(fig)
    # 4. Counterfactual one-component replacement
    near_abl=[]
    for case in sorted(set(r['case'] for r in abl)):
        group=[r for r in abl if r['case']==case]
        target=min(group,key=lambda r:abs(r['reference_maxQ']-.9))['frame']
        near_abl.extend(r for r in group if r['frame']==target)
    contributions=[np.mean([r['error_change_when_replaced'] for r in near_abl if r['component_replaced']==name]) for name in names]
    fig,ax=plt.subplots(figsize=(6.7,4.3));ax.bar(names,contributions)
    ax.axhline(0,color='gray',lw=.8);ax.set_ylabel('Decrease in absolute max-Q error')
    ax.set_title('C2: replace one predicted stress by Abaqus stress\n(positive = error reduced; not additive attribution)')
    fig.tight_layout();fig.savefig(plots/'R5F_C2_04_stress_component_replacement.png',dpi=170);plt.close(fig)
    # 5. Left and right hotspot tracking near the threshold
    use='K08' if any(r['case']=='K08' for r in hot) else hot[0]['case']
    rows=sorted([r for r in hot if r['case']==use],key=lambda r:r['displacement_mm'])
    fig,ax=plt.subplots(figsize=(7.6,4.3))
    for side in ('left','right'):
        x=[r['displacement_mm'] for r in rows]
        ax.plot(x,[r[side+'_reference_maxQ'] for r in rows],marker='o',label=side+' Abaqus')
        ax.plot(x,[r[side+'_predicted_maxQ'] for r in rows],marker='x',ls='--',label=side+' DeepONet')
    ax.axhline(1,ls=':',color='gray',label='trial threshold')
    ax.set_xlabel('Imposed displacement [mm]');ax.set_ylabel('Patch maximum Q')
    ax.set_title(use+': two hotspot patches (X=6–9 and 15–18 mm)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(plots/'R5F_C2_05_two_hotspot_tracking.png',dpi=170);plt.close(fig)
    return chosen['case']

def run(a):
    root=Path(a.project).expanduser().resolve()
    c1,lock,fu,fs,source,ck,ckpath,records=verify_source(root,a.cohort)
    device=c1.get_device(a.device)
    torch.set_num_threads(a.threads)
    mu,ms=c1.create_models(int(ck['rank']),int(ck['hidden']),device)
    mu.load_state_dict(ck['u']);ms.load_state_dict(ck['s']);mu.eval();ms.eval()
    out=root/'results'/'H5C9I_D10P_R5F_C2'; plots=out/'plots'; summary=out/'summaries'; data=out/'csv'
    for p in (plots,summary,data):p.mkdir(parents=True,exist_ok=True)
    comp=[];hot=[];abl=[];maps=[]
    for rec in records:
        case=c1.CaseData(rec,source)
        frames=pick_frames(case)
        xz=np.asarray(case.xz,dtype=np.float64)
        maskleft=(xz[:,0]>=6)&(xz[:,0]<=9)
        maskright=(xz[:,0]>=15)&(xz[:,0]<=18)
        maskhot=(maskleft|maskright)
        for f in frames:
            delta=float(case.disp[f]);br=c1.branch_vector(rec['E1_MPa'],rec['G13_MPa'],delta)
            predicted=c1.predict(ms,br,fs,c1.S_SCALE,delta,device,chunk=a.chunk)
            reference=case.s[f].astype(np.float64)
            refq=q_from_stress(reference);predq=q_from_stress(predicted)
            if abs(float(refq.max())-float(case.q[f]))>1e-4:raise RuntimeError(case.case+' saved Q inconsistent with stress')
            for region,mask in [('all',np.ones(576,dtype=bool)),('left_patch',maskleft),('right_patch',maskright),('outside_patches',~maskhot)]:
                ext=np.repeat(mask,4)
                comp+=component_row(case,f,region,reference[ext],predicted[ext],float(refq.max()))
            hd=hotspot_diagnostics(case,f,xz,refq,predq)
            hot.append(hd);abl+=ablation_rows(case,f,reference,predicted)
            if not any(m['case']==case.case for m in maps):
                maps.append({'case':case.case,'frame':f,'ref_maxQ':float(refq.max()),'xz':xz.copy(),
                             'qref':q_element(refq).copy(),'qpred':q_element(predq).copy()})
            # Keep map nearest to 0.90, not the earliest frame.
            if abs(float(refq.max())-.9)<abs(maps[-1]['ref_maxQ']-.9) and maps[-1]['case']==case.case:
                maps[-1].update(frame=f,ref_maxQ=float(refq.max()),qref=q_element(refq).copy(),qpred=q_element(predq).copy())
        print('%s (%s) | analyzed %d healthy frames; near-threshold true Q %.3f'%(case.case,rec['split'],len(frames),max(r['reference_maxQ'] for r in hot if r['case']==case.case)),flush=True)
    csv_write(data/'R5F_C2_stress_component_errors.csv',comp)
    csv_write(data/'R5F_C2_hotspot_coverage.csv',hot)
    csv_write(data/'R5F_C2_component_replacement.csv',abl)
    curvesfile=root/'results'/'H5C9I_D10P_R5F_C1'/'summaries'/'R5F_C1_heldout_Q_curves.json'
    onset=[];curves={}
    if curvesfile.exists():
        curves=json.loads(curvesfile.read_text())
        for rec in records:
            if rec['case'] not in curves:continue
            cv=curves[rec['case']]
            x=np.asarray(cv['x']);y=np.asarray(cv['reference']);pred=np.asarray(cv['predicted'])
            truth=c1.interp_onset(x,y);estim=c1.interp_onset(x,pred)
            onset.append(dict(case=rec['case'],split=rec['split'],reference_onset_mm=truth,
                              predicted_onset_mm=estim,absolute_error_mm=abs(estim-truth) if truth is not None and estim is not None else '',
                              relative_error_pct=100*abs(estim-truth)/truth if truth is not None and estim is not None else '',
                              onset_bias_mm=estim-truth if truth is not None and estim is not None else '',
                              source='R5F-C1 existing heldout Q curves; no retraining'))
    if onset:csv_write(data/'R5F_C2_existing_onset_bias.csv',onset)
    figure_case=make_plots(plots,comp,hot,abl,maps,curves)
    valhot=[r for r in hot if r['split']=='val' and .8<=r['reference_maxQ']<.98]
    testhot=[r for r in hot if r['split']=='test' and .8<=r['reference_maxQ']<.98]
    nearcomps=[r for r in comp if r['region']=='all' and .8<=r['reference_maxQ']<.98]
    metrics={split:{'mean_signed_maxQ_bias':float(np.mean([r['maxQ_bias'] for r in cohort])) if cohort else None,
                    'mean_top10pct_overlap_recall':float(np.mean([r['top10pct_overlap_recall'] for r in cohort])) if cohort else None,
                    'fraction_both_hotspots_covered':float(np.mean([r['both_hotspots_in_predicted_top10_neighborhood'] for r in cohort])) if cohort else None}
             for split,cohort in [('validation',valhot),('test',testhot)]}
    metrics['near_threshold_component_MAE_MPa']={ch:(float(np.mean([r['MAE_MPa'] for r in nearcomps if r['component']==ch])) if any(r['component']==ch for r in nearcomps) else None) for ch in STRESS_NAMES}
    audit={'stage':'R5F-C2','type':'read_only_heldout_diagnostics','device':str(device),'cohort':a.cohort,
           'cases_analyzed':[r['case'] for r in records], 'checkpoint_SHA256':sha256(ckpath),
           'C1_best_epoch':int(ck['best_epoch']), 'stress_order':list(STRESS_NAMES),
           'trial_strength_MPa':[20,8,8],'frame_targets_in_reference_Q':list(NEAR_TARGETS),
           'patches_X_mm':{'left':[6,9],'right':[15,18]}, 'hotspot_tolerance_mm':1,
           'maps_case':figure_case,'metrics':metrics,
           'notes':['No checkpoint updated, no training, no new Abaqus run.',
                    'Near-threshold comparisons require reference Q<0.98. All selected frames pre-initiation.',
                    'Test results are descriptive only; do not select a new architecture using the corner test cases.',
                    'Cohesive S are element integration-point stresses; these are not consistent boundary nodal forces.',
                    'Ablation changes one stress at a time; contributions are not additive.',
                    'Onset bias is imported from previous C1 evaluation, including intact elastic continuation to Q=1.',
                    'True free-edge convergence in width Z is still unverified.']}
    (summary/'R5F_C2_audit.json').write_text(json.dumps(audit,indent=2))
    print('R5F-C2 COMPLETE | outputs:',out)
    print('Validation diagnostic:',metrics['validation'])
    if a.cohort!='val':print('Test diagnostic (do not tune on test):',metrics['test'])

def selftest():
    ref=np.zeros((2304,3),dtype=np.float32);ref[:,1]=4.0
    q=q_from_stress(ref)
    assert q.shape==(2304,) and np.allclose(q,.25)
    # Shape: 576 elements x 4 integration points, with two X-separated peaks.
    centers=np.array([[i/24.,0.] for i in range(576)],float)
    # Direct simple hotspot test with synthetic grid centers
    z=np.zeros(2304);z[15*4:15*4+4]=.9;z[400*4:400*4+4]=1.1
    assert np.isclose(q_element(z).max(),1.1)
    fake=type('Case',(),{'case':'demo','params':{'split':'val'},'disp':[.04]})()
    xz=np.column_stack([np.linspace(0,24,576),np.tile(np.array([1.,3.,5.,7.]),144)])
    report=hotspot_diagnostics(fake,0,xz,z,z)
    assert report['top10pct_overlap_recall']==1.
    assert report['global_peak_distance_mm']==0.
    assert len(ablation_rows(fake,0,ref,ref))==3
    print('R5F-C2 SELFTEST PASS: Q definition, two-patch mapping, component-ablation math')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','check','run'],default='check')
    p.add_argument('--project',default='.')
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--cohort',choices=['val','test','all'],default='val')
    p.add_argument('--chunk',type=int,default=2048)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.chunk<1 or a.threads<1:p.error('chunk and threads must be >=1')
    if a.stage=='selftest':selftest();return
    root=Path(a.project).expanduser().resolve()
    _,lock,fu,fs,src,ck,cp,records=verify_source(root,a.cohort)
    print('R5F-C2 INPUT PASS | checkpoint best epoch %d | %s | cases: %s'%(int(ck['best_epoch']),sha256(cp)[:12],','.join(r['case'] for r in records)))
    if a.stage=='run':run(a)

if __name__=='__main__':main()
