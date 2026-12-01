# -*- coding: utf-8 -*-
"""R5F-C3: local Mac (PyTorch MPS) joint S33/S13 cohesive-stress refinement.

Uses unchanged C0 case split and unchanged C1 displacement head.
Only C1 stress head is fine-tuned. No K07/K08 read during training/selection.
All outputs written under results/H5C9I_D10P_R5F_C3; no C1/C2 writes.
This is a healthy stress surrogate, NOT an FE-NO coupled solver or crack propagation.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, random, time
from pathlib import Path

import numpy as np
import torch

PREFIX='R5F_C3'
S_NAMES=('S33','S13','S23')
C1_SCRIPT='65AM_B9A11H5C9I_D10P_R5F_C1_deeponet_pilot.py'


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()


def write_csv(path,rows):
    if not rows:raise RuntimeError('Refuse to write empty CSV '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_c1(root):
    path=root/'scripts'/C1_SCRIPT
    if not path.is_file():raise FileNotFoundError('Original C1 script missing: '+str(path))
    spec=importlib.util.spec_from_file_location('r5fc3_import_existing_c1',str(path))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def paths(root):
    base=root/'results'
    return (base/'H5C9I_D10P_R5F_B2B'/'npz',
            base/'H5C9I_D10P_R5F_C1'/'checkpoints'/'best.pt',
            base/'H5C9I_D10P_R5F_C3')


def load_base(root,a,cohort='val',verify_files=True):
    c1=load_c1(root)
    lock,fu,fs=c1.load_lock(root)
    source,old_ck,out=paths(root)
    if not old_ck.is_file():raise FileNotFoundError('C1 best.pt missing: '+str(old_ck))
    ck=torch.load(old_ck,map_location='cpu',weights_only=False)
    if ck['split']!=lock['splits'] or ck.get('stress_order')!=list(S_NAMES):
        raise RuntimeError('C1 checkpoint and C0 case split / stress order do not match')
    if tuple(fs.shape)!=(2304,6) or tuple(fu.shape)!=(13050,4):
        raise RuntimeError('Unexpected fixed nx144 geometry')
    records=[r for r in lock['cases'] if (r['split'] in ('train','val') if cohort=='train' else r['split']==cohort)]
    if cohort=='train' and (not any(r['split']=='train' for r in records) or not any(r['split']=='val' for r in records)):
        raise RuntimeError('Training requires train and val case records')
    if not records:raise RuntimeError('No cases in requested cohort '+cohort)
    if verify_files:
        for r in records:
            p=source/r['file']
            if not p.is_file():raise FileNotFoundError('Missing required case: '+str(p))
            if r.get('sha256') and sha256(p)!=r['sha256']:
                raise RuntimeError('Locked NPZ hash mismatch: '+r['case'])
    # Independent C2 provenance, when available.
    c2=root/'results'/'H5C9I_D10P_R5F_C2'/'summaries'/'R5F_C2_audit.json'
    if c2.exists():
        d=json.loads(c2.read_text())
        if d.get('checkpoint_SHA256') and sha256(old_ck)!=d['checkpoint_SHA256']:
            raise RuntimeError('Original C1 checkpoint differs from checkpoint examined in C2')
    return c1,lock,fu,fs,source,old_ck,ck,out,records


def region_masks(fs):
    x=fs[:,0]*24.
    z=fs[:,1]*8.
    left=(x>=6.)&(x<=9.)
    right=(x>=15.)&(x<=18.)
    edge=(z<=2.01)|(z>=5.99)
    return left,right,edge


def pick_samples(case,frame,fs,n,rng):
    s=case.s[frame]
    q=(np.maximum(s[:,0],0.)/20.)**2+(s[:,1]/8.)**2+(s[:,2]/8.)**2
    left,right,edge=region_masks(fs)
    left_ids=np.flatnonzero(left & edge);right_ids=np.flatnonzero(right & edge)
    if not len(left_ids) or not len(right_ids):raise RuntimeError('Empty 3D hotspot/width-edge selection')
    # Target both major hotspots, rather than selecting one global maximum.
    def high_q(ids):
        num=max(1,len(ids)//3)
        return ids[np.argpartition(q[ids],-num)[-num:]]
    L=high_q(left_ids);R=high_q(right_ids)
    # Preserve signed S33 in the loss. This extra pool emphasizes tensile-opening
    # information even though positive S33 contributes little to current shear-driven Q.
    positive=np.flatnonzero(s[:,0]>0.)
    if not len(positive):positive=np.arange(len(q))
    positive=positive[np.argsort(s[positive,0])[-max(1,len(positive)//3):]]
    sizes=[n//4,n//4,n//4,n-3*(n//4)]
    pools=[L,R,positive,np.arange(len(q))]
    ii=np.concatenate([rng.choice(pool,size=k,replace=len(pool)<k) for pool,k in zip(pools,sizes)])
    rng.shuffle(ii)
    return ii


def loss_parts(model,case,frame,idx,fs,device,c1,a):
    delta=float(case.disp[frame])
    b=c1.tensor(c1.branch_vector(case.params['E1_MPa'],case.params['G13_MPa'],delta),device)
    true=c1.tensor(case.s[frame,idx]/c1.S_SCALE,device)
    pred=model(b,c1.tensor(fs[idx],device))*(delta/0.055)
    sq=(pred-true).square()
    qr=c1.tq(true)
    qp=c1.tq(pred)
    # Material and loading remain unchanged; only stress-head weights are trained.
    wt=(1.+a.high_q_weight*torch.clamp(qr,0.,1.)).detach()
    comps=[(sq[:,k]*wt).mean()/wt.mean() for k in range(3)]
    base=a.w_s33*comps[0]+a.w_s13*comps[1]+a.w_s23*comps[2]
    # Both signed compression and tension in base loss; explicit positive S33 term
    # stops shear-dominant Q from hiding opening-stress errors.
    opening=(torch.relu(pred[:,0])-torch.relu(true[:,0])).square().mean()
    qerr=((qp-qr).square()*wt).mean()/wt.mean()
    x=fs[idx,0]*24.;z=fs[idx,1]*8.
    hot=((x>=6.)&(x<=9.))|((x>=15.)&(x<=18.))
    edge=(z<=2.01)|(z>=5.99)
    mark=torch.as_tensor(hot & edge,device=device,dtype=torch.bool)
    local=(a.w_s33*sq[mark,0]+a.w_s13*sq[mark,1]).mean() if bool(mark.any()) else base*0.
    peak=pred.sum()*0.
    for mask in (torch.as_tensor((x>=6.)&(x<=9.),device=device,dtype=torch.bool),
                 torch.as_tensor((x>=15.)&(x<=18.),device=device,dtype=torch.bool)):
        if bool(mask.any()):
            k=min(5,int(mask.sum().item()))
            peak=peak+(torch.topk(qp[mask],k).values.mean()-torch.topk(qr[mask],k).values.mean()).square()/2.
    total=base+a.w_open*opening+a.w_q*qerr+a.w_hot*local+a.w_peak*peak
    return total,torch.stack([comps[0],comps[1],comps[2],qerr,opening,local,peak]).detach()


def validation(model,cases,fs,device,c1,a):
    model.eval();rng=np.random.default_rng(1103)
    scores=[];components=[]
    with torch.no_grad():
        for case in cases:
            frames=np.asarray(case.eligible,dtype=int)
            ix=np.unique(np.linspace(0,len(frames)-1,min(6,len(frames)),dtype=int))
            selected=frames[ix].tolist()+list(case.near[-2:])
            for frame in selected:
                idx=pick_samples(case,int(frame),fs,a.val_queries,rng)
                loss,terms=loss_parts(model,case,int(frame),idx,fs,device,c1,a)
                scores.append(float(loss.detach().cpu()))
                components.append(terms.cpu().numpy())
    model.train()
    return float(np.mean(scores)),np.mean(components,axis=0)


def checkpoint_save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp);os.replace(tmp,path)


def option_fingerprint(a):
    keys=('seed','steps_per_epoch','queries','val_queries','lr','w_s33','w_s13','w_s23','w_q','w_open','w_hot','w_peak','high_q_weight','near_prob')
    return {k:getattr(a,k) for k in keys}


def train(root,a):
    c1,lock,fu,fs,source,old_ck,ck,out,records=load_base(root,a,'train')
    best=out/'checkpoints'/'best.pt';last=out/'checkpoints'/'last.pt'
    if not a.resume and (best.exists() or last.exists()):
        raise RuntimeError('C3 checkpoint exists; use --resume, do not overwrite a completed run')
    device=c1.get_device(a.device)
    if device.type=='mps':
        trial=torch.nn.Linear(3,3).to(device)
        (trial(torch.ones(2,3,device=device)).square().mean()).backward()
        del trial
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);random.seed(a.seed)
    rng=np.random.default_rng(a.seed)
    cases=[c1.CaseData(r,source) for r in records]
    trains=[v for v in cases if v.params['split']=='train'];vals=[v for v in cases if v.params['split']=='val']
    # Never load K07/K08 here. The displacement head is not instantiated or trained.
    ms=c1.FactorDeepONet(6,ck['rank'],ck['hidden']).to(device)
    ms.load_state_dict(ck['s']);ms.train()
    opt=torch.optim.AdamW(ms.parameters(),lr=a.lr,weight_decay=1e-6)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=a.lr_patience,min_lr=1e-6)
    start=1;history=[];best_loss=float('inf');best_epoch=0;stalled=0
    provenance={'C1_best_sha256':sha256(old_ck),'C0_lock_sha256':sha256(root/'results'/'H5C9I_D10P_R5F_C0'/'dataset_lock.json')}
    if a.resume:
        if not last.is_file() or not best.is_file():raise RuntimeError('Both C3 checkpoints required to resume')
        st=torch.load(last,map_location='cpu',weights_only=False)
        if st['provenance']!=provenance or st['options']!=option_fingerprint(a) or st['splits']!=lock['splits']:
            raise RuntimeError('Resume mismatch: original checkpoint, case split or training settings changed')
        ms.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);scheduler.load_state_dict(st['scheduler'])
        rng.bit_generator.state=st['rng_state']
        history=st['history'];best_loss=st['best_val'];best_epoch=st['best_epoch'];stalled=st['stalled'];start=st['epoch']+1
    print('C3 joint S33 + S13 | device',device,'| train',len(trains),'val',len(vals),'| C1 U head FROZEN',flush=True)
    for epoch in range(start,a.epochs+1):
        t0=time.perf_counter();ms.train();step_losses=[]
        for _ in range(a.steps_per_epoch):
            case=trains[int(rng.integers(len(trains)))]
            frame=c1.choose_frame(case,rng,a.near_prob)
            idx=pick_samples(case,frame,fs,a.queries,rng)
            opt.zero_grad(set_to_none=True)
            l,_=loss_parts(ms,case,frame,idx,fs,device,c1,a)
            if not bool(torch.isfinite(l).item()):raise RuntimeError('Nonfinite loss at epoch %d'%epoch)
            l.backward();torch.nn.utils.clip_grad_norm_(ms.parameters(),2.)
            opt.step();step_losses.append(float(l.detach().cpu()))
        v,parts=validation(ms,vals,fs,device,c1,a)
        if not math.isfinite(v):raise RuntimeError('Nonfinite validation loss')
        scheduler.step(v)
        history.append(dict(epoch=epoch,train_loss=float(np.mean(step_losses)),validation_loss=v,
                            val_S33_norm_mse=float(parts[0]),val_S13_norm_mse=float(parts[1]),
                            val_S23_norm_mse=float(parts[2]),val_Q_mse=float(parts[3]),
                            lr=float(opt.param_groups[0]['lr']),wall_seconds=float(time.perf_counter()-t0)))
        if v<best_loss-1.e-7:
            best_loss=v;best_epoch=epoch;stalled=0
            checkpoint_save(best,dict(model=ms.state_dict(),rank=ck['rank'],hidden=ck['hidden'],
                                      best_epoch=epoch,validation_loss=v,provenance=provenance,
                                      splits=lock['splits'],stress_order=list(S_NAMES),
                                      note='S-head only; original C1 U-head remains unchanged'))
        else:stalled+=1
        if epoch%a.save_every==0 or epoch==a.epochs or stalled>=a.patience:
            checkpoint_save(last,dict(model=ms.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                                      epoch=epoch,history=history,rng_state=rng.bit_generator.state,
                                      best_val=best_loss,best_epoch=best_epoch,stalled=stalled,
                                      options=option_fingerprint(a),provenance=provenance,splits=lock['splits']))
        write_csv(out/'summaries'/'R5F_C3_learning_curve.csv',history)
        if epoch==1 or epoch%a.print_every==0 or epoch==a.epochs:
            print('epoch %3d | train %.5g | val %.5g | best %d %.5g | %.1fs'%(epoch,np.mean(step_losses),v,best_epoch,best_loss,time.perf_counter()-t0),flush=True)
        if stalled>=a.patience:
            print('EARLY STOP at epoch',epoch,flush=True);break
    (out/'summaries').mkdir(parents=True,exist_ok=True)
    if sha256(old_ck)!=provenance['C1_best_sha256']:
        raise RuntimeError('Original C1 checkpoint was modified during C3; STOP')
    (out/'summaries'/'R5F_C3_train_audit.json').write_text(json.dumps({
        'stage':'R5F-C3','device':str(device),'train_cases':[x.case for x in trains],
        'validation_cases':[x.case for x in vals],'test_cases_not_loaded':lock['splits']['test'],
        'best_epoch':best_epoch,'best_val_loss':best_loss,'completed_epochs':history[-1]['epoch'],
        'frozen_C1_displacement_head':True,'C1_checkpoint_unmodified':True,
        'provenance':provenance,'settings':option_fingerprint(a),'stress_order':list(S_NAMES),
        'limitations':['No FE-NO force equilibrium yet','Trial cohesive strengths assumed','No mesh-width convergence']},indent=2))
    print('C3 TRAIN FINISHED. Original C1 best.pt unchanged. Evaluate validation first.',flush=True)


def onset(x,q):
    for j in range(1,len(q)):
        if q[j-1]<1<=q[j] and x[j]>x[j-1]:
            t=(1-q[j-1])/max(1e-12,q[j]-q[j-1]);return float(x[j-1]+t*(x[j]-x[j-1]))
    return None


def do_evaluate(root,a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c1,lock,fu,fs,source,old_ck,ck,out,records=load_base(root,a,a.cohort)
    path=out/'checkpoints'/'best.pt'
    if not path.is_file():raise FileNotFoundError('Train C3 before evaluation; missing '+str(path))
    tuned_ck=torch.load(path,map_location='cpu',weights_only=False)
    if tuned_ck.get('C1_best_sha256') and tuned_ck['C1_best_sha256']!=sha256(old_ck):
        raise RuntimeError('C1 checkpoint changed')
    if tuned_ck['provenance']['C1_best_sha256']!=sha256(old_ck) or tuned_ck['splits']!=lock['splits']:
        raise RuntimeError('C3 checkpoint no longer matches original C1 or locked split')
    device=c1.get_device(a.device);torch.set_num_threads(a.threads)
    original=c1.FactorDeepONet(6,ck['rank'],ck['hidden']).to(device)
    original.load_state_dict(ck['s']);original.eval()
    tuned=c1.FactorDeepONet(6,tuned_ck['rank'],tuned_ck['hidden']).to(device)
    tuned.load_state_dict(tuned_ck['model']);tuned.eval()
    L,R,edge=region_masks(fs)
    rows=[];maps=None;hotcurves=[];qcurves=[];onsets=[]
    for rec in records:
        case=c1.CaseData(rec,source)
        q_orig=[];q_new=[];q_true=[]
        # For onset evaluate through first reference threshold and one following frame.
        first=int(np.flatnonzero(case.q>=1.)[0]) if (case.q>=1.).any() else len(case.q)-1
        # Tiny elastic continuation for threshold interpolation only, not damage training.
        end=min(len(case.q)-1,first+1)
        for j in range(end+1):
            delta=float(case.disp[j]);b=c1.branch_vector(rec['E1_MPa'],rec['G13_MPa'],delta)
            o=c1.predict(original,b,fs,c1.S_SCALE,delta,device,chunk=a.infer_chunk)
            n=c1.predict(tuned,b,fs,c1.S_SCALE,delta,device,chunk=a.infer_chunk)
            ref=case.s[j];q0=c1.true_q(ref/c1.S_SCALE);q1=c1.true_q(o/c1.S_SCALE);q2=c1.true_q(n/c1.S_SCALE)
            q_true.append(float(q0.max()));q_orig.append(float(q1.max()));q_new.append(float(q2.max()))
            if j not in case.eligible:continue
            # Record a compact set of pre-initiation stages, using Q levels.
            desired=(.30,.55,.72,.85,.94)
            selected=set(int(np.argmin(np.abs(case.q[np.asarray(case.eligible)]-val))) for val in desired)
            # Map selected indices back to actual frame numbers.
            selected={int(case.eligible[k]) for k in selected}
            if j not in selected:continue
            for name,mask in [('all',np.ones(len(fs),bool)),('left_edge',L&edge),('right_edge',R&edge)]:
                for k,ch in enumerate(S_NAMES):
                    for variant,pred in [('C1_original',o),('C3_joint',n)]:
                        e=(pred[mask,k]-ref[mask,k]).astype(np.float64)
                        rows.append(dict(case=case.case,split=a.cohort,displacement_mm=delta,reference_maxQ=float(q0.max()),
                                         area=name,model=variant,component=ch,
                                         MAE_MPa=float(np.abs(e).mean()),RMSE_MPa=float(np.sqrt(np.mean(e**2))),
                                         signed_bias_MPa=float(e.mean()),reference_RMS_MPa=float(np.sqrt(np.mean(ref[mask,k]**2)))))
            for label,mask in [('left',L),('right',R)]:
                hotcurves.append(dict(case=case.case,split=a.cohort,displacement_mm=delta,area=label,
                                      Abaqus_Q=float(q0[mask].max()),C1_Q=float(q1[mask].max()),C3_Q=float(q2[mask].max())))
            qcurves.append(dict(case=case.case,split=a.cohort,displacement_mm=delta,
                                Abaqus_Q=float(q0.max()),C1_Q=float(q1.max()),C3_Q=float(q2.max())))
            if maps is None or ((case.case=='K11' or maps['case']!='K11') and abs(float(q0.max())-.94)<abs(maps['q']-.94)):
                maps=dict(case=case.case,q=float(q0.max()),xz=case.xz.copy(),qref=q0.reshape(576,4).max(axis=1),
                          qold=q1.reshape(576,4).max(axis=1),qnew=q2.reshape(576,4).max(axis=1),
                          s33ref=ref[:,0].reshape(576,4).mean(axis=1),s33old=o[:,0].reshape(576,4).mean(axis=1),
                          s33new=n[:,0].reshape(576,4).mean(axis=1))
        disp=np.asarray(case.disp[:end+1],np.float64)
        t0=onset(disp,q_true);t1=onset(disp,q_orig);t2=onset(disp,q_new)
        onsets.append(dict(case=case.case,split=a.cohort,Abaqus_onset_mm=t0,C1_onset_mm=t1,C3_onset_mm=t2,
                           C1_abs_error_mm=(abs(t1-t0) if t1 is not None and t0 is not None else ''),
                           C3_abs_error_mm=(abs(t2-t0) if t2 is not None and t0 is not None else ''),
                           C1_early_pct=((t1/t0-1)*100 if t1 is not None and t0 is not None else ''),
                           C3_early_pct=((t2/t0-1)*100 if t2 is not None and t0 is not None else '')))
        print(case.case,'reference onset',t0,'C1',t1,'C3',t2,flush=True)
    outdir=out/a.cohort
    (outdir/'csv').mkdir(parents=True,exist_ok=True);(outdir/'plots').mkdir(exist_ok=True);(outdir/'summaries').mkdir(exist_ok=True)
    write_csv(outdir/'csv'/'R5F_C3_component_metrics.csv',rows)
    write_csv(outdir/'csv'/'R5F_C3_hotspot_tracking.csv',hotcurves)
    write_csv(outdir/'csv'/'R5F_C3_Q_bias.csv',qcurves)
    write_csv(outdir/'csv'/'R5F_C3_onset_metrics.csv',onsets)
    # 1: training history
    hist=out/'summaries'/'R5F_C3_learning_curve.csv'
    if hist.exists():
        with hist.open() as f:h=list(csv.DictReader(f))
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot([int(r['epoch']) for r in h],[float(r['train_loss']) for r in h],label='train')
        ax.plot([int(r['epoch']) for r in h],[float(r['validation_loss']) for r in h],label='validation')
        ax.set_yscale('log');ax.legend();ax.set_xlabel('epoch');ax.set_ylabel('weighted normalized loss')
        ax.set_title('C3 joint traction-head learning')
        fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C3_01_learning.png',dpi=150);plt.close(fig)
    # 2: errors for signed S33 and S13 separately, both baseline and C3.
    fig,ax=plt.subplots(figsize=(8,4))
    from matplotlib import pyplot as plt2
    near=[r for r in rows if .80<=r['reference_maxQ']<.98 and r['area']=='all']
    if not near:near=[r for r in rows if r['area']=='all']
    vals=lambda variant,ch:np.mean([r['MAE_MPa'] for r in near if r['model']==variant and r['component']==ch])
    xx=np.arange(3)
    ax.bar(xx-.19,[vals('C1_original',ch) for ch in S_NAMES],width=.38,label='C1')
    ax.bar(xx+.19,[vals('C3_joint',ch) for ch in S_NAMES],width=.38,label='C3')
    ax.set_xticks(xx,list(S_NAMES));ax.set_ylabel('MAE [MPa]');ax.set_title('Near-initiation signed stress: C1 vs C3');ax.legend()
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C3_02_component_MAE.png',dpi=150);plt.close(fig)
    # 3: point plot Q near threshold
    fig,ax=plt.subplots(figsize=(6,5))
    ax.scatter([r['Abaqus_Q'] for r in qcurves],[r['C1_Q'] for r in qcurves],label='C1',marker='o')
    ax.scatter([r['Abaqus_Q'] for r in qcurves],[r['C3_Q'] for r in qcurves],label='C3',marker='s')
    ax.plot([0,1.5],[0,1.5],'--',color='gray');ax.axhline(1,ls=':',color='gray')
    ax.set_xlim(0,1.5);ax.set_ylim(0,1.5);ax.set_xlabel('Abaqus max Q');ax.set_ylabel('Predicted max Q')
    ax.set_title('Pre-initiation Q bias');ax.legend()
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C3_03_maxQ_bias.png',dpi=150);plt.close(fig)
    # 4: maps both Q and S33 in addition to S13-driven Q
    if maps is not None:
        fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,constrained_layout=True)
        for i,(names,fields) in enumerate([(('Abaqus Q','C1 Q','C3 Q'),(maps['qref'],maps['qold'],maps['qnew'])),
                                          (('Abaqus S33','C1 S33','C3 S33'),(maps['s33ref'],maps['s33old'],maps['s33new']))]):
            lim=max(np.max(abs(v)) for v in fields) if i else max(np.max(v) for v in fields)
            for j,(name,field) in enumerate(zip(names,fields)):
                ax=axs[i,j]
                z=ax.scatter(maps['xz'][:,0],maps['xz'][:,1],c=field,s=13,cmap='coolwarm' if i else 'viridis',
                             vmin=(-lim if i else 0),vmax=lim)
                ax.set_title(name);ax.set_xlabel('X [mm]');ax.set_ylabel('Z [mm]')
            fig.colorbar(z,ax=axs[i,:].tolist(),shrink=.78,pad=.02)
        fig.suptitle('%s at reference Q %.3f | upper: initiation, lower: normal traction'%(maps['case'],maps['q']))
        fig.savefig(outdir/'plots'/'R5F_C3_04_Q_S33_maps.png',dpi=150);plt.close(fig)
    # 5: two hotspot trajectories
    fig,axs=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
    for ax,region in zip(axs,('left','right')):
        for case in {r['case'] for r in hotcurves}:
            sub=sorted([r for r in hotcurves if r['area']==region and r['case']==case],key=lambda r:r['displacement_mm'])
            ax.plot([r['displacement_mm'] for r in sub],[r['Abaqus_Q'] for r in sub],label=case+' FEM')
            ax.plot([r['displacement_mm'] for r in sub],[r['C1_Q'] for r in sub],':',label=case+' C1')
            ax.plot([r['displacement_mm'] for r in sub],[r['C3_Q'] for r in sub],'--',label=case+' C3')
        ax.set_title(region+' X hotspot');ax.set_xlabel('Displacement [mm]');ax.axhline(1,color='gray',ls=':')
    axs[0].set_ylabel('Max initiation Q');axs[1].legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C3_05_two_hotspots.png',dpi=150);plt.close(fig)
    # 6: onset comparison (no invented prediction if threshold not crossed)
    fig,ax=plt.subplots(figsize=(7,4))
    xpos=np.arange(len(onsets))
    for i,key in enumerate(('Abaqus_onset_mm','C1_onset_mm','C3_onset_mm')):
        vv=[float(r[key]) if r[key] not in ('',None) else np.nan for r in onsets]
        ax.scatter(xpos+(i-1)*.18,vv,label=['Abaqus','C1','C3'][i],s=55)
    ax.set_xticks(xpos,[r['case'] for r in onsets]);ax.set_ylabel('Trial onset [mm]');ax.set_title('Predicted first Q=1 crossing, if detected');ax.legend()
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C3_06_onset.png',dpi=150);plt.close(fig)
    # Aggregate key metrics only on this selected cohort.
    def avg(name,variant):
        vv=[r['MAE_MPa'] for r in near if r['component']==name and r['model']==variant]
        return float(np.mean(vv)) if vv else None
    def abs_q(key):return float(np.mean([abs(r[key]-r['Abaqus_Q']) for r in qcurves]))
    audit=dict(stage='R5F-C3',cohort=a.cohort,cases=[r['case'] for r in onsets],
               best_epoch=tuned_ck['best_epoch'],C1_original_hash=sha256(old_ck),
               stress_order=list(S_NAMES),trial_strengths_MPa=[20,8,8],
               S33_MAE_MPa_C1=avg('S33','C1_original'),S33_MAE_MPa_C3=avg('S33','C3_joint'),
               S13_MAE_MPa_C1=avg('S13','C1_original'),S13_MAE_MPa_C3=avg('S13','C3_joint'),
               mean_maxQ_MAE_C1=abs_q('C1_Q'),mean_maxQ_MAE_C3=abs_q('C3_Q'),
               test_used_for_selection=False,
               original_U_head_unchanged=True,solver_coupling_not_yet_performed=True,
               notes=['Stress-based Q is an assumed initiation screen, no propagation','Test cohort descriptive only','S33 accuracy supports future inverse studies but does not guarantee identifiability'])
    (outdir/'summaries'/'R5F_C3_evaluation_audit.json').write_text(json.dumps(audit,indent=2))
    print('C3',a.cohort,'S33 MAE',audit['S33_MAE_MPa_C1'],'->',audit['S33_MAE_MPa_C3'],
          '| S13 MAE',audit['S13_MAE_MPa_C1'],'->',audit['S13_MAE_MPa_C3'],flush=True)
    print('RESULTS',outdir,flush=True)


def selftest(root):
    c1=load_c1(root)
    dev=torch.device('cpu');m=c1.FactorDeepONet(6,8,24).to(dev)
    data=np.array([[2.,4.,0.],[-3.,0.,2.]],dtype=np.float32)
    q=c1.true_q(data/c1.S_SCALE)
    assert np.isclose(q[0],.26) and np.isclose(q[1],.0625)
    rng=np.random.default_rng(4)
    fake=type('Fake',(object,),{})()
    fake.s=np.ones((1,2304,3),dtype=np.float32)
    fs=np.zeros((2304,6),dtype=np.float32)
    fs[:,0]=np.tile(np.repeat([7.3,16.7],1152),1)/24.
    fs[:,1]=np.tile([1.,7.],1152)/8.
    idx=pick_samples(fake,0,fs,100,rng)
    assert len(idx)==100
    t=m(torch.ones(3),torch.ones(25,6));(t.square().mean()).backward()
    assert t.shape==(25,3)
    print('R5F-C3 SELFTEST PASS | signed S33, S13 Q, hotspot sampling, gradients')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','check','train','evaluate'],default='selftest')
    p.add_argument('--project',default='.')
    p.add_argument('--cohort',choices=['val','test'],default='val',help='evaluation only; NEVER use test for training')
    p.add_argument('--device',choices=['mps','auto','cpu'],default='mps')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=20261114)
    p.add_argument('--epochs',type=int,default=120)
    p.add_argument('--steps-per-epoch',type=int,default=100)
    p.add_argument('--queries',type=int,default=768)
    p.add_argument('--val-queries',type=int,default=1024)
    p.add_argument('--near-prob',type=float,default=.55)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--patience',type=int,default=30)
    p.add_argument('--lr-patience',type=int,default=12)
    p.add_argument('--save-every',type=int,default=5)
    p.add_argument('--print-every',type=int,default=5)
    p.add_argument('--infer-chunk',type=int,default=4096)
    p.add_argument('--w-s33',type=float,default=1.8)
    p.add_argument('--w-s13',type=float,default=2.2)
    p.add_argument('--w-s23',type=float,default=.35)
    p.add_argument('--w-q',type=float,default=.45)
    p.add_argument('--w-open',type=float,default=.5)
    p.add_argument('--w-hot',type=float,default=.6)
    p.add_argument('--w-peak',type=float,default=.35)
    p.add_argument('--high-q-weight',type=float,default=1.)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.epochs<1 or a.steps_per_epoch<1 or a.queries<64 or a.val_queries<64 or a.threads<1 or a.lr<=0 or a.infer_chunk<128:
        p.error('Invalid training parameters')
    if any(getattr(a,k)<0 for k in ('w_s33','w_s13','w_s23','w_q','w_open','w_hot','w_peak')):
        p.error('Loss weights must be nonnegative')
    root=Path(a.project).expanduser().resolve()
    if a.stage=='selftest':selftest(root);return
    if a.stage=='check':
        c1,lock,fu,fs,source,old_ck,ck,out,recs=load_base(root,a,'train',verify_files=True)
        print('CHECK PASS | verified',len(recs),'train/val NPZ cases; test not read | C1 checkpoint hash',sha256(old_ck));return
    if a.stage=='train':train(root,a);return
    do_evaluate(root,a)


if __name__=='__main__':main()
