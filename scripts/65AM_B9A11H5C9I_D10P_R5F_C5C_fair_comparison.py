#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R5F-C5C: leakage-aware pre-initiation material-affine vs C3 vs L-BFGS comparison.

Read-only. Intended for local Mac/VS Code, with MPS or CPU.
Uses the fixed C0 case splits. The affine fit sees ONLY Q<0.98 training frames;
held-out targets are never used for fitting, selection, or normalization.
Onset Q=1 is a LIMITED healthy-elastic extrapolation for every method.
This is NOT fracture progression, FE-NO coupling, or a mesh-independent benchmark.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, time
from pathlib import Path
import numpy as np
import torch

NAME='H5C9I_D10P_R5F_C5C'
C1='65AM_B9A11H5C9I_D10P_R5F_C1_deeponet_pilot.py'
EPS=1e-10


def die(msg):
    raise RuntimeError(msg)


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def loadmod(path):
    spec=importlib.util.spec_from_file_location('r5fc5c_existing_c1',str(path))
    if not path.is_file() or spec is None or spec.loader is None:die('C1 source missing '+str(path))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def emitcsv(path,rows):
    if not rows:die('Refusing empty output '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def q_from_s(stress):
    s=np.asarray(stress,dtype=np.float64)
    return (np.maximum(s[...,0],0.)/20.)**2+(s[...,1]/8.)**2+(s[...,2]/8.)**2


def crossing(x,q):
    for j in range(1,len(q)):
        if q[j-1]<1.<=q[j] and x[j]>x[j-1]:
            return float(x[j-1]+(1.-q[j-1])*(x[j]-x[j-1])/max(q[j]-q[j-1],EPS))
    return None


def mat_features(rec):
    return np.array([1.,(float(rec['E1_MPa'])-22620.)/1131.,
                     (float(rec['G13_MPa'])-3100.)/155.],dtype=np.float64)


def mat_weights(train,recreq,ridge):
    X=np.stack([mat_features(x.rec) for x in train]);p=mat_features(recreq)
    # Intercept unpenalized. Scaling fixed from input design, not validation data.
    return p @ np.linalg.solve(X.T@X+np.diag([0.,ridge,ridge]),X.T)


class Case:
    def __init__(self,root,rec,verify=True):
        self.rec=rec; self.case=rec['case']
        path=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/rec['file']
        if not path.is_file():raise FileNotFoundError(str(path))
        if verify and rec.get('sha256') and sha256(path)!=rec['sha256']:
            die('Original C0 hash mismatch for '+self.case)
        with np.load(path,allow_pickle=False) as z:
            self.d=z['imposed_displacement_mm'].astype(np.float64)
            self.s=z['cohesive_S_MPa'].astype(np.float32).reshape(109,2304,3)
            self.u=z['U_mm'].astype(np.float32)
            self.q=z['max_Q'].astype(np.float64)
            self.nl=z['node_labels'].copy()
            self.el=z['cohesive_element_labels'].copy()
        if self.u.shape!=(109,13050,3) or self.s.shape!=(109,2304,3):
            die('Field shape mismatch '+self.case)
        if not np.isfinite(self.s).all() or not np.isfinite(self.u).all():die('NaNs '+self.case)
        if np.max(np.abs(q_from_s(self.s).max(axis=1)-self.q))>1e-3:
            die('Cohesive Q mismatch '+self.case)
        good=np.array(rec['eligible_frames'],dtype=np.int64)
        good=good[(good>=0)&(good<len(self.d))]
        good=good[(self.q[good]<.9800001)&(self.d[good]>=0)]
        # Remove repeated frames in load plateau, preserve ramp order only.
        uniq=[]
        for k in good:
            if not uniq or self.d[k]>self.d[uniq[-1]]+1e-9:uniq.append(int(k))
        if len(uniq)<5:die('Too few eligible training frames '+self.case)
        self.eligible=np.array(uniq,dtype=np.int64)
        self.max_delta=float(self.d[self.eligible[-1]])

    def healthy_at(self,field,delta,max_extrap):
        """Interpolation/extrapolation using ONLY eligible (<0.98) training frames."""
        idx=self.eligible; x=self.d[idx]; ar=getattr(self,field)
        if delta>x[-1]+max_extrap+1e-10:
            die('Unacceptable load extrapolation '+self.case+' delta '+str(delta)+
                ' limit '+str(x[-1]+max_extrap))
        if delta<=x[0]:return ar[idx[0]].astype(np.float64),False
        pos=int(np.searchsorted(x,delta,'left'))
        if pos>=len(x):lo,hi=len(x)-2,len(x)-1
        else:lo,hi=pos-1,pos
        alpha=(delta-x[lo])/max(x[hi]-x[lo],EPS)
        return ((1.-alpha)*ar[idx[lo]].astype(np.float64)+
                alpha*ar[idx[hi]].astype(np.float64)),bool(delta>x[-1]+1e-9)


def predict_affine(train,w,delta,field,max_extrap):
    out=None;extr=0
    for ci,wi in zip(train,w):
        a,ex=ci.healthy_at(field,delta,max_extrap)
        if out is None:out=np.zeros_like(a,dtype=np.float64)
        out+=float(wi)*a;extr+=int(ex)
    return out,extr


def scorer(ref,pred,region=None):
    r=ref if region is None else ref[region]
    p=pred if region is None else pred[region]
    return np.abs(np.asarray(p,dtype=np.float64)-np.asarray(r,dtype=np.float64)).mean(axis=0)


def load_models(root,c1,lock,device,allow_no_lbfgs=False):
    base=root/'results'
    p1=base/'H5C9I_D10P_R5F_C1'/'checkpoints'/'best.pt'
    p3=base/'H5C9I_D10P_R5F_C3'/'checkpoints'/'best.pt'
    pb=base/'H5C9I_D10P_R5F_C5B'/'checkpoints'/'lbfgs_candidate.pt'
    if not (p1.is_file() and p3.is_file()):die('Missing original C1/C3 checkpoints')
    if not pb.is_file() and not allow_no_lbfgs:die('Missing C5B lbfgs_candidate.pt')
    ck1=torch.load(p1,map_location='cpu',weights_only=False)
    ck3=torch.load(p3,map_location='cpu',weights_only=False)
    if ck1['split']!=lock['splits'] or ck3['splits']!=lock['splits']:
        die('C0 case split and checkpoint provenance differ')
    if ck3['provenance'].get('C1_best_sha256')!=sha256(p1):
        die('C3 source C1 checkpoint SHA mismatch')
    if ck3['provenance'].get('C0_lock_sha256')!=sha256(base/'H5C9I_D10P_R5F_C0'/'dataset_lock.json'):
        die('C3 source C0 lock mismatch')
    if ck3.get('stress_order')!=['S33','S13','S23']:
        die('Unexpected cohesive stress channel ordering')
    out={}; provenance={'C1_best_SHA256':sha256(p1),'C3_best_SHA256':sha256(p3),
                        'C0_lock_SHA256':sha256(base/'H5C9I_D10P_R5F_C0'/'dataset_lock.json')}
    m=c1.FactorDeepONet(6,ck3['rank'],ck3['hidden']).to(device)
    m.load_state_dict(ck3['model']);m.eval();out['C3']=m
    m=c1.FactorDeepONet(4,ck1['rank'],ck1['hidden']).to(device)
    m.load_state_dict(ck1['u']);m.eval();out['C1_displacement']=m
    if pb.exists():
        ck=torch.load(pb,map_location='cpu',weights_only=False)
        if ck.get('optimizer')!='lbfgs' or ck.get('provenance',{}).get('C3_sha')!=sha256(p3):
            die('C5B L-BFGS candidate provenance mismatch')
        m=c1.FactorDeepONet(6,ck3['rank'],ck3['hidden']).to(device)
        m.load_state_dict(ck['model']);m.eval();out['LBFGS']=m
        provenance['C5B_LBFGS_SHA256']=sha256(pb)
    return out,provenance


def run(root,a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tic=time.perf_counter()
    c1=loadmod(root/'scripts'/C1)
    lock,nf,fs=c1.load_lock(root)
    if lock['splits']!={'train':['J01','J02','J03','J04','J05','J06','K09','K10'],
                        'val':['K11','K12'],'test':['K07','K08']}:
        die('Unexpected case split; do not silently replace training/validation/test cohorts')
    if lock.get('stress_channel_order') not in (['S33','S13','S23'],None):die('Stress order mismatch')
    records={r['case']:r for r in lock['cases']}
    train=[Case(root,records[k],verify=not a.skip_hash) for k in lock['splits']['train']]
    if any(not np.array_equal(c.nl,train[0].nl) or not np.array_equal(c.el,train[0].el) for c in train):
        die('Full-grid affine comparison requires identical mesh label ordering')
    device=c1.get_device(a.device); torch.set_num_threads(a.threads)
    models,prov=load_models(root,c1,lock,device)
    left=(fs[:,0]*24.>=6)&(fs[:,0]*24.<=9)
    right=(fs[:,0]*24.>=15)&(fs[:,0]*24.<=18)
    edge=(fs[:,1]*8.<=2.01)|(fs[:,1]*8.>=5.99)
    hot=(left|right)&edge
    if not np.any(hot):die('Empty hotspot region')
    out=root/'results'/NAME/a.cohort
    crows=[];curve=[];onrows=[];coverage=[];sample_map=None
    for name in lock['splits'][a.cohort]:
        target=Case(root,records[name],verify=not a.skip_hash)
        if not np.array_equal(target.nl,train[0].nl) or not np.array_equal(target.el,train[0].el):
            die('Different field mesh in '+name)
        w=mat_weights(train,target.rec,a.ridge)
        fsel=[]
        for level in (.30,.55,.72,.85,.94):
            chosen=int(target.eligible[np.argmin(abs(target.q[target.eligible]-level))])
            if chosen not in fsel:fsel.append(chosen)
        # Primary fair metrics: TRUE Q<0.98 evaluation frames, all fit cases limited to Q<0.98.
        for k in fsel:
            d=float(target.d[k]);actual=target.s[k].astype(np.float64)
            affine,ne=predict_affine(train,w,d,'s',a.max_extrap_mm)
            b=c1.branch_vector(target.rec['E1_MPa'],target.rec['G13_MPa'],d)
            pred={'Affine_Qlt098':affine}
            for mlabel,model in models.items():
                if mlabel=='C1_displacement':continue
                pred[mlabel]=c1.predict(model,b,fs,c1.S_SCALE,d,device,chunk=a.chunk)
            qr=float(q_from_s(actual).max())
            for label,s in pred.items():
                err=scorer(actual,s);herr=scorer(actual,s,hot)
                qp=q_from_s(s)
                it=np.argpartition(q_from_s(actual),-max(1,int(.1*len(actual))))[-max(1,int(.1*len(actual))):]
                ip=np.argpartition(qp,-max(1,int(.1*len(qp))))[-max(1,int(.1*len(qp))):]
                overlap=len(set(it)&set(ip))/max(1,len(it))
                crows.append(dict(case=name,split=a.cohort,model=label,frame=int(k),
                    imposed_displacement_mm=d,reference_Qmax=qr,predicted_Qmax=float(qp.max()),
                    max_Q_signed_error=float(qp.max()-qr),max_Q_abs_error=float(abs(qp.max()-qr)),
                    S33_MAE_MPa=float(err[0]),S13_MAE_MPa=float(err[1]),S23_MAE_MPa=float(err[2]),
                    hotspot_S13_MAE_MPa=float(herr[1]),hotspot_S33_MAE_MPa=float(herr[0]),
                    top10pct_Q_overlap=float(overlap),
                    affine_training_cases_extrapolated=int(ne) if label=='Affine_Qlt098' else 0))
            if sample_map is None or (name==lock['splits'][a.cohort][0] and abs(qr-.94)<abs(sample_map['q']-.94)):
                sample_map=dict(case=name,q=qr,ref=q_from_s(actual).reshape(576,4).max(axis=1),
                    af=q_from_s(pred['Affine_Qlt098']).reshape(576,4).max(axis=1),
                    c3=q_from_s(pred['C3']).reshape(576,4).max(axis=1),
                    lb=q_from_s(pred['LBFGS']).reshape(576,4).max(axis=1),
                    xs=target.rec,frame=int(k))
        # Secondary extrapolation metric: prediction can use reference load GRID but no target field input.
        onset_id=int(np.flatnonzero(target.q>=1.)[0]) if (target.q>=1.).any() else None
        if onset_id is None:die('Reference Q never crosses threshold '+name)
        upper=min(onset_id+1,len(target.d)-1)
        labels=['Affine_Qlt098','C3','LBFGS']
        traj={key:[] for key in labels};refq=[];deltas=[];stats=[]
        for k in range(upper+1):
            d=float(target.d[k]);
            if deltas and d<=deltas[-1]+1e-9:continue
            if d>a.max_onset_displacement_mm:break
            deltas.append(d);refq.append(float(target.q[k]))
            aff,ne=predict_affine(train,w,d,'s',a.max_extrap_mm)
            traj['Affine_Qlt098'].append(float(q_from_s(aff).max()))
            b=c1.branch_vector(target.rec['E1_MPa'],target.rec['G13_MPa'],d)
            for key in ('C3','LBFGS'):
                p=c1.predict(models[key],b,fs,c1.S_SCALE,d,device,chunk=a.chunk)
                traj[key].append(float(q_from_s(p).max()))
            stats.append(ne)
            for key in labels:
                curve.append(dict(case=name,split=a.cohort,frame=int(k),displacement_mm=d,model=key,
                    Abaqus_Qmax=refq[-1],predicted_Qmax=traj[key][-1],
                    affine_training_cases_extrapolated=int(ne) if key=='Affine_Qlt098' else 0))
        ref_on=crossing(deltas,refq)
        if ref_on is None:die('Reference threshold not covered by evaluation grid '+name)
        for key in labels:
            pred_on=crossing(deltas,traj[key])
            onrows.append(dict(case=name,split=a.cohort,model=key,
                reference_onset_mm=ref_on,predicted_onset_mm=pred_on,
                onset_abs_error_pct=(100*abs(pred_on/ref_on-1) if pred_on else None),
                prediction_crossed_threshold=bool(pred_on is not None)))
        coverage.append(dict(case=name,fit_cases=','.join(lock['splits']['train']),
            train_healthy_min_max_mm=';'.join('%.6f'%x.max_delta for x in train),
            number_training_cases_ever_extrapolated=max(stats),
            max_eval_displacement_mm=max(deltas),reference_onset_mm=ref_on,
            affine_fit_uses_Q_ge_098=False,cohort=a.cohort))
        print('C5C',name,'reference_onset',round(ref_on,7),
              '|',', '.join(k+':'+str(None if crossing(deltas,traj[k]) is None else round(crossing(deltas,traj[k]),7)) for k in labels),flush=True)
    emitcsv(out/'csv'/'R5F_C5C_preinit_metrics.csv',crows)
    emitcsv(out/'csv'/'R5F_C5C_Q_curves.csv',curve)
    emitcsv(out/'csv'/'R5F_C5C_onset.csv',onrows)
    emitcsv(out/'csv'/'R5F_C5C_fit_coverage.csv',coverage)
    outplot=out/'plots';outplot.mkdir(parents=True,exist_ok=True)
    # Figure 1: Q histories, careful that beyond 0.98 is evaluation extrapolation.
    fig,axes=plt.subplots(1,len(lock['splits'][a.cohort]),figsize=(6*len(lock['splits'][a.cohort]),4),squeeze=False)
    for ax,name in zip(axes[0],lock['splits'][a.cohort]):
        rr=[z for z in curve if z['case']==name]
        t=[r for r in rr if r['model']=='C3']
        ax.plot([x['displacement_mm'] for x in t],[x['Abaqus_Qmax'] for x in t],label='Abaqus',lw=2)
        for lab in ['Affine_Qlt098','C3','LBFGS']:
            ss=[x for x in rr if x['model']==lab]
            ax.plot([x['displacement_mm'] for x in ss],[x['predicted_Qmax'] for x in ss],label=lab)
        ax.axhline(1.,color='gray',linestyle='--');ax.set(xlabel='Imposed displacement [mm]',ylabel='Max Q',title=name+' | Q=1 threshold');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(outplot/'R5F_C5C_01_Q_curves.png',dpi=160);plt.close(fig)
    # Figure 2: cohesive component MAE
    models_show=['Affine_Qlt098','C3','LBFGS']; categories=['S33_MAE_MPa','S13_MAE_MPa','hotspot_S13_MAE_MPa','max_Q_abs_error']
    fig,axes=plt.subplots(1,4,figsize=(14,3.5))
    for ax,metric in zip(axes,categories):
        values=[float(np.mean([r[metric] for r in crows if r['model']==v])) for v in models_show]
        ax.bar(range(len(values)),values);ax.set_xticks(range(3),['Affine','C3','L-BFGS'],rotation=15)
        ax.set(ylabel=('Q error' if metric=='max_Q_abs_error' else 'MAE [MPa]'),title=metric.replace('_MAE_MPa','').replace('_',' '))
    fig.tight_layout();fig.savefig(outplot/'R5F_C5C_02_stress_Q_errors.png',dpi=160);plt.close(fig)
    # Figure 3: onset error; null remains NaN, do not fabricate threshold
    fig,ax=plt.subplots(figsize=(7,4));names=lock['splits'][a.cohort];xx=np.arange(len(names))
    for j,v in enumerate(models_show):
        vals=[next((r['onset_abs_error_pct'] for r in onrows if r['case']==n and r['model']==v),None) for n in names]
        ax.bar(xx+(j-1)*.25,[np.nan if z is None else z for z in vals],width=.23,label=v)
    ax.set(xticks=xx,xticklabels=names,ylabel='Absolute onset error [%]',title='Threshold crossing — extrapolation diagnostic')
    ax.legend();fig.tight_layout();fig.savefig(outplot/'R5F_C5C_03_onset_error.png',dpi=160);plt.close(fig)
    # Figure 4: spatial Q fields at same target frame
    if sample_map is not None:
        fig,axes=plt.subplots(1,4,figsize=(14,3.2))
        vals=[sample_map[t] for t in ['ref','af','c3','lb']]
        lo=min(float(np.min(t)) for t in vals);hi=max(float(np.max(t)) for t in vals)
        for ax,img,title in zip(axes,vals,['Abaqus','Affine healthy-only','C3','L-BFGS']):
            # Plot mesh array by cohesive element index; no assumed physical x/z orientation
            sc=ax.imshow(np.asarray(img).reshape(144,4),aspect='auto',vmin=lo,vmax=hi,origin='lower')
            ax.set(xlabel='Width element index',ylabel='Length element index',title=title)
        fig.colorbar(sc,ax=list(axes),label='Initiation index Q',shrink=.7)
        fig.suptitle(sample_map['case']+' near reference Q='+format(sample_map['q'],'.3f'))
        fig.subplots_adjust(left=.05,right=.93,top=.82,bottom=.15,wspace=.33)
        fig.savefig(outplot/'R5F_C5C_04_Q_maps.png',dpi=160);plt.close(fig)
    # Summary, with no claims before numerical outcomes are inspected.
    summ={}
    for lab in models_show:
        r=[x for x in crows if x['model']==lab];o=[x for x in onrows if x['model']==lab]
        summ[lab]={key:float(np.mean([z[key] for z in r])) for key in categories}
        valid=[z['onset_abs_error_pct'] for z in o if z['onset_abs_error_pct'] is not None]
        summ[lab]['mean_onset_abs_error_pct']=(float(np.mean(valid)) if valid else None)
        summ[lab]['onset_crossed_count']=len(valid)
    summary=dict(stage='R5F-C5C',cohort=a.cohort,fit_cases=lock['splits']['train'],
        heldout_cases=lock['splits'][a.cohort],model_summary=summ,
        source_SHA256=prov,ridge=a.ridge,max_allowed_affine_extrapolation_mm=a.max_extrap_mm,
        fit_restriction='Only train-case C0 eligible frames with Q < 0.98',
        primary_metrics='All methods evaluated at exact same held-out pre-initiation frames/positions',
        secondary_metric='Healthy elastic Q=1 extrapolation using withheld labels for scoring only',
        capacity_caveat='Affine is dense per-mesh-output surrogate, not parameter-count matched with DeepONet',
        test_cohort_is_descriptive_only=True,
        original_checkpoints_unchanged=True,
        no_real_FE_NO_coupling=True,
        elapsed_seconds=time.perf_counter()-tic)
    (out/'summaries').mkdir(parents=True,exist_ok=True)
    (out/'summaries'/'R5F_C5C_comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('C5C COMPLETED |',out,flush=True)


def selftest():
    # A small closed-form check for interpolation, quadratic initiation and onset.
    assert abs(q_from_s(np.array([[0.,8.,0.]]))[0]-1.)<1e-9
    assert abs(q_from_s(np.array([[-20.,0.,0.]]))[0])<1e-9
    assert abs(crossing([0.,1.,2.],[0.,.5,1.5])-1.5)<1e-9
    tr=[type('C',(),{'rec':{'E1_MPa':22620+1131*a,'G13_MPa':3100+155*b}}) for a,b in [(0,0),(1,0),(0,1),(-1,-1)]]
    weights=mat_weights(tr,{'E1_MPa':22620+1131*.3,'G13_MPa':3100+155*.2},1e-10)
    assert abs(weights.sum()-1)<1e-8
    print('R5F-C5C SELFTEST PASS | stress order, Q, onset, affine material weights')


def check(root):
    c1=loadmod(root/'scripts'/C1);lock,nf,fs=c1.load_lock(root)
    if len(lock['splits']['train'])!=8 or len(lock['splits']['val'])!=2 or len(lock['splits']['test'])!=2:
        die('Expect 8/2/2 case split')
    if len(nf)!=13050 or len(fs)!=2304:die('Wrong mesh geometry')
    for r in lock['cases']:
        p=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/r['file']
        if not p.exists():raise FileNotFoundError(str(p))
    for p in [root/'results'/'H5C9I_D10P_R5F_C1'/'checkpoints'/'best.pt',
              root/'results'/'H5C9I_D10P_R5F_C3'/'checkpoints'/'best.pt',
              root/'results'/'H5C9I_D10P_R5F_C5B'/'checkpoints'/'lbfgs_candidate.pt']:
        if not p.is_file():raise FileNotFoundError(str(p))
    print('R5F-C5C CHECK PASS | 12 files, 8/2/2 lock, C1/C3/L-BFGS checkpoints')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['selftest','check','run'],default='check')
    ap.add_argument('--project',default='.')
    ap.add_argument('--cohort',choices=['val','test'],default='val')
    ap.add_argument('--device',choices=['mps','cpu','auto'],default='mps')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--ridge',type=float,default=.1)
    ap.add_argument('--max-extrap-mm',type=float,default=.012)
    ap.add_argument('--max-onset-displacement-mm',type=float,default=.060)
    ap.add_argument('--chunk',type=int,default=4096)
    ap.add_argument('--skip-hash',action='store_true',help='Dev smoke only; NEVER use for research report')
    a=ap.parse_args()
    if a.ridge<0 or a.max_extrap_mm<0 or a.chunk<64:die('Invalid numerical options')
    if a.stage=='selftest':selftest();return
    root=Path(a.project).expanduser().resolve()
    if a.stage=='check':check(root);return
    run(root,a)


if __name__=='__main__':main()
