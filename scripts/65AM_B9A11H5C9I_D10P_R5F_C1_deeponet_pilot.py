# -*- coding: utf-8 -*-
"""R5F-C1 Mac M1 Max: local two-head DeepONet pilot for healthy 3D FE data.
Run from VS Code terminal on macOS using PyTorch MPS (or explicit CPU).
Fits only whole-case training; val selects checkpoint; test untouched until evaluate.
Not a coupled FE-NO solver. No Abaqus or Colab needed for training.
"""
import argparse
import os
import time
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

U_SCALE=np.array([0.025,0.060,0.010],dtype=np.float32)
S_SCALE=np.array([20.0,8.0,8.0],dtype=np.float32)  # order S33,S13,S23


def branch_vector(E1,G13,delta):
    return np.array([(E1-22620.)/1131.,(G13-3100.)/155.,delta/0.055],dtype=np.float32)


def get_device(value):
    # Match the MPS-first pattern in the project's GitHub DeepONet trainers.
    mps = bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())
    if value == 'mps':
        if not mps:
            raise RuntimeError('MPS requested but not available. Check native arm64 Python / PyTorch installation.')
        return torch.device('mps')
    if value == 'cpu':return torch.device('cpu')
    if value == 'auto':return torch.device('mps' if mps else 'cpu')
    raise ValueError('Only auto, mps and cpu are supported in this Mac package')


class FactorDeepONet(nn.Module):
    """Branch on material/load parameters, trunk on 3D/spatial IP coordinates."""
    def __init__(self,trunk_features,rank=64,hidden=128):
        super().__init__(); self.rank=rank
        self.branch=nn.Sequential(nn.Linear(3,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,3*rank))
        self.trunk=nn.Sequential(nn.Linear(trunk_features,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,3*rank))
        self.bias=nn.Parameter(torch.zeros(3))
    def forward(self, b, x):
        # b is ONE case/load vector; trunk x is N arbitrary spatial queries.
        bb=self.branch(b.reshape(1,3)).reshape(3,self.rank)
        tt=self.trunk(x).reshape(-1,3,self.rank)
        return (tt*bb[None]).sum(-1)/math.sqrt(self.rank)+self.bias[None]


class CaseData:
    def __init__(self,record,source):
        self.case=record['case']; self.params=record
        p=source/record['file']
        if not p.is_file():raise RuntimeError('Missing NPZ '+str(p))
        with np.load(p,allow_pickle=False) as f:
            for key in ('U_mm','cohesive_S_MPa','max_Q','imposed_displacement_mm','cohesive_xz_mm'):
                if key not in f:raise RuntimeError(self.case+' missing '+key)
            self.u=np.asarray(f['U_mm'],dtype=np.float32)
            self.s=np.asarray(f['cohesive_S_MPa'],dtype=np.float32).reshape(109,2304,3)
            self.q=np.asarray(f['max_Q'],dtype=np.float32)
            self.disp=np.asarray(f['imposed_displacement_mm'],dtype=np.float32)
            self.xz=f['cohesive_xz_mm'].copy()
        if self.u.shape!=(109,13050,3) or self.s.shape!=(109,2304,3):raise RuntimeError(self.case+' wrong shape')
        self.eligible=record['eligible_frames']; self.near=record['near_frames']
        if not len(self.eligible):raise RuntimeError(self.case+' has no eligible frames')


def load_lock(project):
    base=project/'results'/'H5C9I_D10P_R5F_C0'
    with (base/'dataset_lock.json').open() as f: lock=json.load(f)
    nf=np.load(base/'node_features.npy',allow_pickle=False)
    sf=np.load(base/'cohesive_ip_features.npy',allow_pickle=False)
    if nf.shape!=(13050,4) or sf.shape!=(2304,6):raise RuntimeError('Incorrect trunk feature shape')
    return lock,nf,sf


def true_q(s):
    # scaled arrays, so the quadratic initiation index is dimensionless
    return np.maximum(s[...,0],0)**2+s[...,1]**2+s[...,2]**2


def tq(q):
    return torch.relu(q[:,0])**2+q[:,1]**2+q[:,2]**2


def tensor(v,device):return torch.as_tensor(v,device=device,dtype=torch.float32)


def choose_frame(case,rng,prob_near=.40):
    return int(rng.choice(case.near if len(case.near) and rng.random()<prob_near else case.eligible))


def indices_for_queries(case,frame,n_u,n_s,nf,rng):
    # U: 30% of queries on known FE-NO cut planes, plus other bulk/ply points.
    # C0's node order is stable across all 12 cases.
    ncut=min(int(0.3*n_u),700)
    # derive cut indices from file's node labels once, stored by runner
    cut_idx=case.cut_idx
    part1=rng.choice(cut_idx,size=ncut,replace=ncut>len(cut_idx))
    part2=rng.choice(nf.shape[0],size=n_u-ncut,replace=(n_u-ncut)>nf.shape[0])
    ui=np.concatenate((part1,part2))
    # S: 40% selected from the highest 15% of Q at this frame.
    ss=case.s[frame]/S_SCALE
    q=true_q(ss)
    top_count=max(1,int(0.15*len(q)))
    hot=np.argpartition(q,-top_count)[-top_count:]
    nh=int(n_s*.4)
    si=np.concatenate((rng.choice(hot,nh,replace=nh>len(hot)),rng.integers(0,len(q),size=n_s-nh)))
    return ui,si


def attach_cuts(cases,source):
    for v in cases:
        with np.load(source/v.params['file'],allow_pickle=False) as f:
            labels=f['node_labels']; cuts=f['cut_node_labels']
        idx=np.searchsorted(labels,cuts)
        if len(idx)!=700 or not np.array_equal(labels[idx],cuts):raise RuntimeError(v.case+' cut labels mismatch')
        v.cut_idx=idx


def predict(model,b,locations,scale,delta,device,chunk=4096):
    b=tensor(b,device)
    out=[]
    for i in range(0,len(locations),chunk):
        c=tensor(locations[i:i+chunk],device)
        with torch.no_grad(): q=model(b,c)*(delta/0.055)
        out.append(q.detach().cpu().numpy())
    return np.concatenate(out,axis=0)*scale


def loss_one(model_u,model_s,case,frame,iu,iss,features_u,features_s,device):
    delta=float(case.disp[frame]); b=tensor(branch_vector(case.params['E1_MPa'],case.params['G13_MPa'],delta),device)
    u_true=tensor(case.u[frame,iu]/U_SCALE,device)
    s_true=tensor(case.s[frame,iss]/S_SCALE,device)
    u_pred=model_u(b,tensor(features_u[iu],device))*(delta/0.055)
    s_pred=model_s(b,tensor(features_s[iss],device))*(delta/0.055)
    loss_u=(u_pred-u_true).square().mean()
    q0=tq(s_true)
    weight=(1.+2.*q0).detach()
    loss_s=((s_pred-s_true).square()*weight[:,None]).mean()/weight.mean()
    loss_q=(tq(s_pred)-q0).square().mean()
    # Avoid three unnecessary GPU-to-CPU synchronizations per training step on MPS.
    return loss_u+loss_s+0.25*loss_q, None


def validation(mu,ms,cases,fu,fs,device,seed=41,nframes=6,n_u=192,n_s=320):
    mu.eval();ms.eval();rng=np.random.default_rng(seed)
    losses=[]
    with torch.no_grad():
        for case in cases:
            selections=np.linspace(0,len(case.eligible)-1,min(nframes,len(case.eligible)),dtype=int)
            choices=[case.eligible[i] for i in selections]
            if case.near:choices+=list(case.near[-2:])
            for f in choices:
                ui,si=indices_for_queries(case,f,n_u,n_s,fu,rng)
                lv,_=loss_one(mu,ms,case,f,ui,si,fu,fs,device)
                losses.append(float(lv.detach().cpu()))
    mu.train();ms.train()
    return float(np.mean(losses))


def create_models(rank,hidden,device):
    return FactorDeepONet(4,rank,hidden).to(device),FactorDeepONet(6,rank,hidden).to(device)


def atomic_save(payload, dest):
    # Save first to a sibling file, then atomically replace checkpoint.
    tmp=dest.with_suffix('.tmp')
    torch.save(payload,tmp)
    os.replace(tmp,dest)


def train(a):
    root=Path(a.project).resolve()
    lock,fu,fs=load_lock(root)
    source=(Path(a.data_dir).resolve() if a.data_dir else root/'results'/'H5C9I_D10P_R5F_B2B'/'npz')
    output=root/'results'/'H5C9I_D10P_R5F_C1'
    (output/'checkpoints').mkdir(parents=True,exist_ok=True)
    (output/'summaries').mkdir(parents=True,exist_ok=True)
    bestpath=output/'checkpoints'/'best.pt'
    lastpath=output/'checkpoints'/'last.pt'
    if not a.resume and (bestpath.exists() or lastpath.exists()):
        raise RuntimeError('Existing training checkpoint found. Use --resume to continue; do not silently overwrite it.')
    rng=np.random.default_rng(a.seed)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device=get_device(a.device)
    if device.type=='mps':
        # Actual MPS forward/backward rather than merely checking its availability.
        m=torch.nn.Linear(3,3).to(device)
        x=torch.ones(2,3,device=device); (m(x).square().mean()).backward()
        del m,x
    traincases=[CaseData(d,source) for d in lock['cases'] if d['split']=='train']
    valcases=[CaseData(d,source) for d in lock['cases'] if d['split']=='val']
    if not traincases or not valcases:raise RuntimeError('No train/val cases in dataset lock')
    attach_cuts(traincases+valcases,source)
    mu,ms=create_models(a.rank,a.hidden,device)
    params=list(mu.parameters())+list(ms.parameters())
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=a.lr_factor,
                                                         patience=a.lr_patience,min_lr=a.min_lr)
    history=[];best=float('inf');best_epoch=0;stalled=0;first_epoch=1
    if a.resume:
        if not lastpath.is_file():raise RuntimeError('Cannot resume: last.pt missing in '+str(lastpath.parent))
        ck=torch.load(lastpath,map_location='cpu',weights_only=False)
        if ck['split']!=lock['splits'] or ck['rank']!=a.rank or ck['hidden']!=a.hidden or ck['seed']!=a.seed:
            raise RuntimeError('Resume checkpoint split/model/seed mismatch; do not alter training definition')
        mu.load_state_dict(ck['u']);ms.load_state_dict(ck['s']);opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        rng.bit_generator.state=ck['numpy_rng_state']
        best=float(ck['best_loss']);best_epoch=int(ck['best_epoch']);stalled=int(ck['stalled'])
        history=ck['history'];first_epoch=int(ck['epoch'])+1
        if not bestpath.is_file():raise RuntimeError('Missing best.pt while resuming')
        print('RESUME from epoch',first_epoch-1,'best epoch',best_epoch,'best validation',best,flush=True)
    print('R5F-C1 local training | device',device,'torch',torch.__version__,
          '| 3D bulk nodes',len(fu),'cohesive IPs',len(fs),'train/val cases',len(traincases),len(valcases),flush=True)
    print('float32; host RAM for NPZ arrays; MPS only for sampled point mini-batches.',flush=True)
    for epoch in range(first_epoch,a.epochs+1):
        t0=time.perf_counter();mu.train();ms.train();steps=[]
        for step in range(a.steps_per_epoch):
            case=traincases[int(rng.integers(len(traincases)))];f=choose_frame(case,rng,a.near_prob)
            iu,si=indices_for_queries(case,f,a.u_queries,a.s_queries,fu,rng)
            opt.zero_grad(set_to_none=True)
            loss,_=loss_one(mu,ms,case,f,iu,si,fu,fs,device)
            if not bool(torch.isfinite(loss).item()):raise RuntimeError('Nonfinite training loss epoch %d'%epoch)
            loss.backward();torch.nn.utils.clip_grad_norm_(params,2.)
            opt.step();steps.append(float(loss.detach().cpu()))
        score=validation(mu,ms,valcases,fu,fs,device,seed=501,nframes=a.val_frames,
                         n_u=a.val_u_queries,n_s=a.val_s_queries)
        if not np.isfinite(score):raise RuntimeError('Nonfinite validation loss epoch %d'%epoch)
        scheduler.step(score)
        history.append({'epoch':epoch,'train_loss':float(np.mean(steps)),
                        'validation_loss':score,'lr':float(opt.param_groups[0]['lr']),
                        'wall_seconds':float(time.perf_counter()-t0)})
        if score<best-a.min_improvement:
            best=score;best_epoch=epoch;stalled=0
            atomic_save({'u':mu.state_dict(),'s':ms.state_dict(),'rank':a.rank,'hidden':a.hidden,
                         'best_epoch':best_epoch,'validation_loss':best,'split':lock['splits'],
                         'stress_order':['S33','S13','S23'],'seed':a.seed,'device_used':str(device)},bestpath)
        else:stalled+=1
        if epoch%a.save_every==0 or epoch==a.epochs or stalled>=a.patience:
            atomic_save({'u':mu.state_dict(),'s':ms.state_dict(),'rank':a.rank,'hidden':a.hidden,
                         'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                         'best_loss':best,'best_epoch':best_epoch,'stalled':stalled,
                         'numpy_rng_state':rng.bit_generator.state,'history':history,
                         'epoch':epoch,'split':lock['splits'],'seed':a.seed},lastpath)
        out=output/'summaries'
        with (out/'R5F_C1_learning_curve.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['epoch','train_loss','validation_loss','lr','wall_seconds'])
            writer.writeheader();writer.writerows(history)
        if epoch==1 or epoch%max(1,a.print_every)==0 or epoch==a.epochs:
            note=(' | MPS allocated %.2f GB'%(torch.mps.current_allocated_memory()/1e9)
                  if device.type=='mps' and hasattr(torch.mps,'current_allocated_memory') else '')
            print('epoch %3d | train %.5g val %.5g best %d %.5g | lr %.2g | %.1f s%s'%(
                epoch,float(np.mean(steps)),score,best_epoch,best,opt.param_groups[0]['lr'],
                time.perf_counter()-t0,note),flush=True)
        if stalled>=a.patience:
            print('EARLY STOP: no validation improvement for',a.patience,'epochs',flush=True)
            break
    # Save final state even if training ends between periodic checkpoints.
    if history and (not lastpath.exists() or int(torch.load(lastpath,map_location='cpu',weights_only=False)['epoch'])!=history[-1]['epoch']):
        atomic_save({'u':mu.state_dict(),'s':ms.state_dict(),'rank':a.rank,'hidden':a.hidden,
                     'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                     'best_loss':best,'best_epoch':best_epoch,'stalled':stalled,
                     'numpy_rng_state':rng.bit_generator.state,'history':history,
                     'epoch':history[-1]['epoch'],'split':lock['splits'],'seed':a.seed},lastpath)
    (output/'summaries'/'R5F_C1_train_audit.json').write_text(json.dumps({
        'execution':'native_macos_vscode','device':str(device),'torch_version':str(torch.__version__),
        'train_cases':[c.case for c in traincases],'val_cases':[c.case for c in valcases],
        'test_cases_never_used_in_training':lock['splits']['test'],'best_epoch':best_epoch,
        'best_validation_loss':best,'completed_epochs':history[-1]['epoch'] if history else 0,
        'steps_per_epoch':a.steps_per_epoch,'training_float_dtype':'float32',
        'data_source':'R5F-B2B aligned healthy Abaqus/Explicit NPZ',
        'note':'This is a standalone DeepONet feasibility pilot, not coupled FE-NO.'},indent=2))
    print('TRAIN COMPLETE | best',bestpath,'| run --stage evaluate next',flush=True)


def interp_onset(displacements, q):
    for i in range(1,len(q)):
        if q[i]>=1. and q[i-1]<1. and displacements[i]>displacements[i-1]:
            fac=(1.-q[i-1])/max(1e-10,q[i]-q[i-1])
            return float(displacements[i-1]+fac*(displacements[i]-displacements[i-1]))
    return None


def evaluate(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(a.project).resolve();lock,fu,fs=load_lock(root)
    source=(Path(a.data_dir).resolve() if a.data_dir else root/'results'/'H5C9I_D10P_R5F_B2B'/'npz')
    output=root/'results'/'H5C9I_D10P_R5F_C1'; out=output/'summaries';plots=output/'plots'
    out.mkdir(parents=True,exist_ok=True);plots.mkdir(exist_ok=True)
    device=get_device(a.device)
    torch.set_num_threads(a.threads)
    ckpt=torch.load(output/'checkpoints'/'best.pt',map_location='cpu',weights_only=False)
    if ckpt['split']!=lock['splits']:raise RuntimeError('Checkpoint split does not match current lock')
    mu,ms=create_models(ckpt['rank'],ckpt['hidden'],device)
    mu.load_state_dict(ckpt['u']);ms.load_state_dict(ckpt['s']);mu.eval();ms.eval()
    rows=[]; curve={};map_sample=None; scatter_sample=None
    for rec in lock['cases']:
        if rec['split'] not in ('val','test'):continue
        case=CaseData(rec,source)
        qhat=[];qtrue=[];qspatial=[];snum=0.;sden=0.;unum=0.;uden=0.;qmax_abs=[];near_errors=[]
        for j in range(len(case.disp)):
            delta=float(case.disp[j]);b=branch_vector(rec['E1_MPa'],rec['G13_MPa'],delta)
            pred_s=predict(ms,b,fs,S_SCALE,delta,device,chunk=a.infer_chunk)
            qpred=true_q(pred_s/S_SCALE)
            qreal=true_q(case.s[j]/S_SCALE)
            qhat.append(float(np.max(qpred)));qtrue.append(float(np.max(qreal)))
            if j in case.eligible and j%max(1,a.eval_stride)==0:
                snum+=float(np.sum((pred_s-case.s[j])**2))
                sden+=float(np.sum(case.s[j]**2))
                qmax_abs.append(abs(float(qpred.max())-float(qreal.max())))
                if j in case.near:near_errors.append(abs(float(qpred.max())-float(qreal.max())))
                ids=np.random.default_rng(555+j).choice(len(fu),size=min(a.eval_u_nodes,len(fu)),replace=False)
                pred_u=predict(mu,b,fu[ids],U_SCALE,delta,device,chunk=a.infer_chunk)
                true_u=case.u[j,ids]
                unum+=float(np.sum((pred_u-true_u)**2))
                uden+=float(np.sum(true_u**2))
            if rec['split']=='test' and rec['case']=='K08' and map_sample is None and j in case.near[-1:]:
                map_sample=(case.case,case.xz.copy(),qpred.reshape(576,4).max(axis=1),qreal.reshape(576,4).max(axis=1))
                scatter_sample=(case.case,delta,case.u[j].copy(),b.copy())
        qhat=np.asarray(qhat);qtrue=np.asarray(qtrue)
        orig=interp_onset(case.disp,qtrue);pred=interp_onset(case.disp,qhat)
        idx_ref=int(np.flatnonzero(qtrue>=1.)[0]) if (qtrue>=1.).any() else int(np.argmax(qtrue))
        idx_pred=int(np.flatnonzero(qhat>=1.)[0]) if (qhat>=1.).any() else int(np.argmax(qhat))
        # Only the element centroid can be recovered from the fixed XZ mesh.
        sb=true_q(case.s[idx_ref]/S_SCALE).argmax()//4
        b=branch_vector(rec['E1_MPa'],rec['G13_MPa'],float(case.disp[idx_pred]))
        qp=true_q(predict(ms,b,fs,S_SCALE,float(case.disp[idx_pred]),device)/S_SCALE)
        pb=qp.argmax()//4
        loc_err=float(np.linalg.norm(case.xz[pb]-case.xz[sb]))
        row={'case':case.case,'split':rec['split'],'reference_onset_mm':orig,'predicted_onset_mm':pred,
             'abs_onset_error_mm':abs(pred-orig) if pred is not None and orig is not None else '',
             'onset_location_error_mm_XZ':loc_err,
             'U_rel_L2_sampled':math.sqrt(unum/max(uden,1e-16)),
             'S_rel_L2_evaluated':math.sqrt(snum/max(sden,1e-16)),
             'mean_abs_maxQ_error_preinit':float(np.mean(qmax_abs)) if qmax_abs else '',
             'near_frame_maxQ_MAE':float(np.mean(near_errors)) if near_errors else ''}
        rows.append(row)
        curve[case.case]={'x':case.disp.tolist(),'reference':qtrue.tolist(),'predicted':qhat.tolist(),'split':rec['split']}
        print('%s %s | U err %.3g S err %.3g Q err %s | onset ref %s pred %s'%(case.case,rec['split'],row['U_rel_L2_sampled'],row['S_rel_L2_evaluated'],str(row['mean_abs_maxQ_error_preinit']),str(orig),str(pred)),flush=True)
    with (out/'R5F_C1_heldout_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'R5F_C1_heldout_Q_curves.json').write_text(json.dumps(curve))
    fig,ax=plt.subplots(figsize=(7,4.3))
    history=out/'R5F_C1_learning_curve.csv'
    if history.exists():
        import csv as _csv
        with history.open() as f: h=list(_csv.DictReader(f))
        ax.plot([int(v['epoch']) for v in h],[float(v['train_loss']) for v in h],label='train')
        ax.plot([int(v['epoch']) for v in h],[float(v['validation_loss']) for v in h],label='validation')
        ax.set_yscale('log');ax.legend();ax.set_xlabel('Epoch');ax.set_ylabel('Sampled normalized loss');ax.set_title('Learning curves (case-level held-out)')
        fig.tight_layout();fig.savefig(plots/'R5F_C1_01_learning_curve.png',dpi=160)
    plt.close(fig)
    for split,filename in [('val','R5F_C1_02_validation_Q.png'),('test','R5F_C1_03_test_Q.png')]:
        fig,ax=plt.subplots(figsize=(7,4.3))
        for name,c in curve.items():
            if c['split']!=split:continue
            xx=np.asarray(c['x']);mask=xx<=0.061
            ax.plot(xx[mask],np.asarray(c['reference'])[mask],label=name+' Abaqus')
            ax.plot(xx[mask],np.asarray(c['predicted'])[mask],ls='--',label=name+' DeepONet')
        ax.axhline(1,color='gray',linestyle=':',label='trial Q=1');ax.set_xlabel('Imposed displacement [mm]');ax.set_ylabel('max cohesive Q');ax.set_title(split.upper()+' cases: threshold-screening prediction');ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(plots/filename,dpi=160);plt.close(fig)
    if map_sample is not None:
        case,xz,p,t=map_sample
        fig,axs=plt.subplots(1,2,figsize=(11,3.8),sharex=True,sharey=True)
        for ax,v,title in zip(axs,[t,p],['Abaqus Q','DeepONet Q']):
            sc=ax.scatter(xz[:,0],xz[:,1],c=v,s=18,cmap='viridis',vmin=0,vmax=max(float(t.max()),float(p.max()),0.2))
            ax.set_title(title);ax.set_xlabel('X [mm]');ax.set_ylabel('Z [mm]')
        fig.colorbar(sc,ax=list(axs),label='max Q per cohesive element',shrink=.8)
        fig.subplots_adjust(bottom=.2,right=.85,wspace=.1)
        fig.savefig(plots/'R5F_C1_04_K08_Q_map.png',dpi=160);plt.close(fig)
    if scatter_sample is not None:
        case,delta,utrue,b=scatter_sample
        pick=np.random.default_rng(13).choice(len(fu),size=min(2400,len(fu)),replace=False)
        upred=predict(mu,b,fu[pick],U_SCALE,delta,device)
        fig,ax=plt.subplots(figsize=(5.2,5))
        ax.scatter(utrue[pick,1],upred[:,1],s=5,alpha=.35)
        mi=min(utrue[pick,1].min(),upred[:,1].min());ma=max(utrue[pick,1].max(),upred[:,1].max())
        ax.plot([mi,ma],[mi,ma],color='gray',linestyle='--')
        ax.set_xlabel('Abaqus U2 [mm]');ax.set_ylabel('DeepONet U2 [mm]');ax.set_title('K08: held-out displacement at %.5f mm'%delta)
        fig.tight_layout();fig.savefig(plots/'R5F_C1_05_K08_U2_scatter.png',dpi=160);plt.close(fig)
    (out/'R5F_C1_decision.json').write_text(json.dumps({'evaluated_cases':[r['case'] for r in rows],
       'trial_initiation_only':True,'Q_after_one_is_undamaged_elastic_continuation':True,
       'stress_component_order':['S33','S13','S23'],
       'future_work':['Compare against material interpolation baseline','Improve accuracy by more cases','Consistent traction transfer','Width mesh refinement','Adaptive FE-NO coupling']},indent=2))
    print('Held-out metrics and plots saved to',output)


def selftest():
    device=torch.device('cpu');mu,ms=create_models(8,16,device)
    b=torch.randn(3);f=torch.randn(12,4);s=torch.randn(12,6)
    p=mu(b,f);q=ms(b,s)
    loss=(p**2).mean()+(q**2).mean();loss.backward()
    assert p.shape==(12,3) and q.shape==(12,3)
    a=np.array([[[-2.,4.,6.]]],dtype=np.float32)/S_SCALE
    assert abs(float(true_q(a).max())-0.8125)<1e-5
    print('R5F-C1 SELFTEST PASS: model shapes, gradient, S33/S13/S23 Q')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','train','evaluate'],default='selftest')
    p.add_argument('--project',default='.')
    p.add_argument('--data-dir',default=None,help='Optional directory containing aligned NPZ files')
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--resume',action='store_true',help='Continue from last.pt (existing best.pt protected)')
    p.add_argument('--save-every',type=int,default=5)
    p.add_argument('--patience',type=int,default=25)
    p.add_argument('--lr-patience',type=int,default=10)
    p.add_argument('--lr-factor',type=float,default=0.5)
    p.add_argument('--min-lr',type=float,default=1e-5)
    p.add_argument('--min-improvement',type=float,default=1e-6)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--steps-per-epoch',type=int,default=100)
    p.add_argument('--rank',type=int,default=64)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--near-prob',type=float,default=0.40)
    p.add_argument('--u-queries',type=int,default=256)
    p.add_argument('--s-queries',type=int,default=512)
    p.add_argument('--val-u-queries',type=int,default=192)
    p.add_argument('--val-s-queries',type=int,default=320)
    p.add_argument('--val-frames',type=int,default=6)
    p.add_argument('--print-every',type=int,default=5)
    p.add_argument('--eval-stride',type=int,default=2)
    p.add_argument('--eval-u-nodes',type=int,default=2000)
    p.add_argument('--infer-chunk',type=int,default=4096)
    a=p.parse_args()
    if a.threads<1 or a.save_every<1 or a.patience<1 or a.steps_per_epoch<1:
        p.error('threads, save-every, patience and steps-per-epoch must be positive')
    if a.stage=='selftest':
        selftest()
        d=get_device(a.device)
        if d.type=='mps':
            m=nn.Linear(3,3).to(d); z=torch.ones(2,3,device=d)
            m(z).square().mean().backward()
            print('MPS FORWARD/BACKWARD PASS: PASS',flush=True)
        print('DEVICE:',d,flush=True)
    elif a.stage=='train':train(a)
    else:evaluate(a)

if __name__=='__main__':main()
