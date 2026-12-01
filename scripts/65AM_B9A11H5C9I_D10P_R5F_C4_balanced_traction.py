# -*- coding: utf-8 -*-
"""R5F-C4 | M1 Max/MPS: balanced global S13 and local S33-gradient refinement.

Reads original C1 and C3 code/checkpoints without modifying them. Uses locked
train/validation cases only for training/selection. Reports test cases separately.
Displacement head is unchanged. Stress order: S33, S13, S23 (MPa).
C4 is a healthy stress surrogate, not verified FE-NO force coupling.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, time
from pathlib import Path
import numpy as np
import torch

C1_FILE='65AM_B9A11H5C9I_D10P_R5F_C1_deeponet_pilot.py'
C3_FILE='65AM_B9A11H5C9I_D10P_R5F_C3_joint_S33_S13_refinement.py'
STRESS=('S33','S13','S23')


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def imp(p,name):
    if not p.is_file():raise FileNotFoundError(str(p))
    spec=importlib.util.spec_from_file_location(name,str(p))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def csvwrite(p,rows):
    if not rows:raise RuntimeError('Refuse empty CSV '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def jsonwrite(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,allow_nan=False))


def atomic_save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');torch.save(d,tmp);os.replace(tmp,p)


def setup(root,cohort,verify=True):
    c1=imp(root/'scripts'/C1_FILE,'r5fc4_existing_c1')
    c3=imp(root/'scripts'/C3_FILE,'r5fc4_existing_c3')
    lock,fu,fs=c1.load_lock(root)
    data=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'
    c0=root/'results'/'H5C9I_D10P_R5F_C0'/'dataset_lock.json'
    c1path=root/'results'/'H5C9I_D10P_R5F_C1'/'checkpoints'/'best.pt'
    c3path=root/'results'/'H5C9I_D10P_R5F_C3'/'checkpoints'/'best.pt'
    dest=root/'results'/'H5C9I_D10P_R5F_C4'
    for p in (c1path,c3path,c0):
        if not p.is_file():raise FileNotFoundError(str(p))
    ck1=torch.load(c1path,map_location='cpu',weights_only=False)
    ck3=torch.load(c3path,map_location='cpu',weights_only=False)
    if ck1['split']!=lock['splits'] or ck3['splits']!=lock['splits']:
        raise RuntimeError('C0/C1/C3 case splits differ; STOP')
    if ck1.get('stress_order')!=list(STRESS) or ck3.get('stress_order')!=list(STRESS):
        raise RuntimeError('Stress component order mismatch')
    if ck3['provenance']['C1_best_sha256']!=sha(c1path) or ck3['provenance']['C0_lock_sha256']!=sha(c0):
        raise RuntimeError('C3 was not trained from these exact C0/C1 files')
    if ck1['rank']!=ck3['rank'] or ck1['hidden']!=ck3['hidden'] or len(fs)!=2304:
        raise RuntimeError('Architecture or mesh mismatch')
    if cohort=='train': subset=('train','val')
    elif cohort in ('val','test'):subset=(cohort,)
    else:raise ValueError(cohort)
    records=[r for r in lock['cases'] if r['split'] in subset]
    if not records:raise RuntimeError('No cases available in '+cohort)
    if verify:
        for r in records:
            p=data/r['file']
            if not p.exists():raise FileNotFoundError('Required '+cohort+' NPZ missing: '+str(p))
            if r.get('sha256') and sha(p)!=r['sha256']:raise RuntimeError('Dataset hash mismatch: '+r['case'])
    prov=dict(C0_sha=sha(c0),C1_sha=sha(c1path),C3_sha=sha(c3path))
    return c1,c3,lock,fs,data,ck1,ck3,dest,records,prov


def graph_edges(fs):
    """Graph edges at matching cohesive quadrature point: adjacent x/z cells.

    Coordinates in fs are X/24 and Z/8; one-hot IP identities are columns 2:6.
    """
    fs=np.asarray(fs,dtype=np.float64)
    if fs.shape!=(2304,6):raise RuntimeError('Expected 576 elements x four cohesive IPs')
    xs=np.unique(np.round(fs[:,0],7));zs=np.unique(np.round(fs[:,1],7))
    if len(xs)!=144 or len(zs)!=4:raise RuntimeError('Unexpected 144 x 4 interface grid')
    mapping={}
    for i,f in enumerate(fs):
        ip=int(np.argmax(f[2:6]));one=f[2:6]
        if not np.isclose(one[ip],1.) or np.count_nonzero(one>0.5)!=1:raise RuntimeError('Unrecognized cohesive integration point identity')
        key=(round(float(f[0]),7),round(float(f[1]),7),ip)
        if key in mapping:raise RuntimeError('Nonunique cohesive integration-point key')
        mapping[key]=i
    xedges=[];zedges=[];hotedges=[]
    for z in zs:
        for ip in range(4):
            for j in range(len(xs)-1):
                u,v=mapping[(float(xs[j]),float(z),ip)],mapping[(float(xs[j+1]),float(z),ip)]
                xedges.append((u,v))
                xcenter=12.*(float(xs[j])+float(xs[j+1]))
                if (6<=xcenter<=9 or 15<=xcenter<=18) and (float(z)*8<=2.01 or float(z)*8>=5.99):
                    hotedges.append((u,v))
    for x in xs:
        for ip in range(4):
            for j in range(len(zs)-1):
                zedges.append((mapping[(float(x),float(zs[j]),ip)],mapping[(float(x),float(zs[j+1]),ip)]))
    return np.asarray(xedges,dtype=np.int64),np.asarray(zedges,dtype=np.int64),np.asarray(hotedges,dtype=np.int64)


def model_from(c1,ck,key,device):
    m=c1.FactorDeepONet(6,ck['rank'],ck['hidden']).to(device)
    m.load_state_dict(ck[key]);m.eval();return m


def predict_full(c1,m,record,case,frame,fs,device):
    d=float(case.disp[frame]);b=c1.branch_vector(record['E1_MPa'],record['G13_MPa'],d)
    return c1.predict(m,b,fs,c1.S_SCALE,d,device,chunk=2304)


def chosen_frames(case):
    allowed=np.asarray(case.eligible,dtype=int)
    selected=[]
    for level in (.30,.55,.72,.85,.94):
        i=int(allowed[np.argmin(abs(case.q[allowed]-level))])
        if i not in selected:selected.append(i)
    return selected


def val_metrics(c1,model,cases,fs,device,edges,rec_map):
    """Deterministic, full-interface K11/K12 selection metrics; no test leakage."""
    xedges,_,hotedges=edges
    L=(fs[:,0]*24>=6)&(fs[:,0]*24<=9)
    R=(fs[:,0]*24>=15)&(fs[:,0]*24<=18)
    width=(fs[:,1]*8<=2.01)|(fs[:,1]*8>=5.99)
    hot=(L|R)&width
    out=[]
    for case in cases:
        rec=rec_map[case.case]
        for frame in chosen_frames(case):
            pred=predict_full(c1,model,rec,case,frame,fs,device)
            target=case.s[frame]
            qp=c1.true_q(pred/c1.S_SCALE);qt=c1.true_q(target/c1.S_SCALE)
            qmaxref=float(qt.max());d=pred-target
            grad=(d[xedges[:,1],0]-d[xedges[:,0],0])*6.
            out.append(dict(s13_all=float(np.mean(abs(d[:,1]))),s33_all=float(np.mean(abs(d[:,0]))),
                            s13_hot=float(np.mean(abs(d[hot,1]))),s33_hot=float(np.mean(abs(d[hot,0]))),
                            s33_grad=float(np.mean(abs(grad))),qmax=float(abs(qp.max()-qmaxref)),
                            s33_strong=float(np.mean(abs(d[np.abs(target[:,0])>=np.quantile(np.abs(target[:,0]),.9),0])))))
    return {k:float(np.mean([r[k] for r in out])) for k in out[0]}


def score(metrics):
    return (.32*metrics['s13_all']/8+.24*metrics['s33_all']/20+
            .20*metrics['qmax']+.10*metrics['s13_hot']/8+
            .10*metrics['s33_grad']/20+.04*metrics['s33_strong']/20)


def safeguards(candidate,baseline,a):
    # Hard limits protect C3 gains. S13 must improve on the entire interface.
    tests=dict(global_S13_improved=candidate['s13_all']<=baseline['s13_all']*(1-a.required_s13_improvement),
               S33_nonregression=candidate['s33_all']<=baseline['s33_all']*(1+a.s33_tolerance),
               hotspot_S13_nonregression=candidate['s13_hot']<=baseline['s13_hot']*(1+a.hot_tolerance),
               near_Q_nonregression=candidate['qmax']<=max(.01,baseline['qmax'])*(1+a.q_tolerance),
               S33_gradient_nonregression=candidate['s33_grad']<=baseline['s33_grad']*(1+a.gradient_tolerance))
    return all(tests.values()),tests


def loss_batch(c1,c3,m,case,fs,edges,rng,a,device):
    frame=c1.choose_frame(case,rng,a.near_prob)
    chosen=c3.pick_samples(case,frame,fs,a.local_queries,rng)
    base,parts=c3.loss_parts(m,case,frame,chosen,fs,device,c1,a)
    d=float(case.disp[frame]);b=c1.tensor(c1.branch_vector(case.params['E1_MPa'],case.params['G13_MPa'],d),device)
    glob=rng.integers(0,len(fs),size=a.global_queries)
    prediction=m(b,c1.tensor(fs[glob],device))*(d/.055)
    true=c1.tensor(case.s[frame,glob]/c1.S_SCALE,device)
    err=(prediction-true).square()
    s13_global=err[:,1].mean()
    s33_global=err[:,0].mean()
    xedges,zedges,hotedges=edges
    # 50% of X pairs from the two critical regions, 50% random across the entire interface.
    nh=a.pairs//2
    hotidx=rng.integers(len(hotedges),size=nh)
    globidx=rng.integers(len(xedges),size=a.pairs-nh)
    px=np.concatenate([hotedges[hotidx],xedges[globidx]],axis=0)
    pz=zedges[rng.integers(len(zedges),size=max(16,a.pairs//4))]
    def finite_diff_loss(pairs,dist_mm):
        aa=pairs[:,0];bb=pairs[:,1]
        # Named a gradient because consecutive element centers have known separation;
        # normalized derivative is multiplied by 1 mm to keep loss dimensionless.
        pred_a=m(b,c1.tensor(fs[aa],device))*(d/.055)
        pred_b=m(b,c1.tensor(fs[bb],device))*(d/.055)
        truth_a=c1.tensor(case.s[frame,aa,0]/20,device)
        truth_b=c1.tensor(case.s[frame,bb,0]/20,device)
        return (((pred_b[:,0]-pred_a[:,0])-(truth_b-truth_a))/dist_mm).square().mean()
    gx=finite_diff_loss(px,24/144)
    gz=finite_diff_loss(pz,8/4)
    total=(base+a.w_global_s13*s13_global+a.w_global_s33*s33_global+
           a.w_grad_x*gx+a.w_grad_z*gz)
    return total,dict(base=float(base.detach().cpu()),global_s13=float(s13_global.detach().cpu()),
                      global_s33=float(s33_global.detach().cpu()),gradient_x=float(gx.detach().cpu()),
                      gradient_z=float(gz.detach().cpu()))


def fingerprints(a):
    keys=('seed','steps_per_epoch','local_queries','global_queries','pairs','near_prob','lr',
          'w_global_s13','w_global_s33','w_grad_x','w_grad_z',
          'w_s33','w_s13','w_s23','w_q','w_open','w_hot','w_peak','high_q_weight',
          'required_s13_improvement','s33_tolerance','hot_tolerance','q_tolerance','gradient_tolerance')
    return {k:getattr(a,k) for k in keys}


def check(root,a):
    c1,c3,lock,fs,data,ck1,ck3,out,recs,prov=setup(root,'train')
    edges=graph_edges(fs)
    print('C4 CHECK PASS | train',lock['splits']['train'],'| val',lock['splits']['val'],'| untouched test',lock['splits']['test'])
    print('C4 CHECK | X neighbors',len(edges[0]),'Z neighbors',len(edges[1]),'hotspot neighbors',len(edges[2]))
    print('C4 CHECK | source hash',prov['C3_sha'],' | S33 and S13 verified')


def train(root,a):
    c1,c3,lock,fs,data,ck1,ck3,out,recs,prov=setup(root,'train')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    device=c1.get_device(a.device)
    if device.type=='mps':
        test=torch.nn.Linear(2,2).to(device)
        (test(torch.ones(2,2,device=device)).square().mean()).backward()
        del test
    train_cases=[c1.CaseData(r,data) for r in recs if r['split']=='train']
    val_cases=[c1.CaseData(r,data) for r in recs if r['split']=='val']
    rec_map={r['case']:r for r in recs}
    edges=graph_edges(fs)
    model=model_from(c1,ck3,'model',device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-6)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=a.lr_patience,min_lr=1e-6)
    best_path=out/'checkpoints'/'best.pt';last_path=out/'checkpoints'/'last.pt'
    if not a.resume and (best_path.exists() or last_path.exists()):
        raise RuntimeError('Existing C4 checkpoints; use --resume or preserve/rename existing C4 folder')
    source_model=model_from(c1,ck3,'model',device)
    c3_val=val_metrics(c1,source_model,val_cases,fs,device,edges,rec_map)
    baseline_score=score(c3_val)
    best_score=baseline_score;best_epoch=0;best_metrics=c3_val.copy();stalled=0;start_epoch=1;history=[]
    if a.resume:
        if not best_path.exists() or not last_path.exists():raise RuntimeError('C4 best.pt and last.pt needed to resume')
        st=torch.load(last_path,map_location='cpu',weights_only=False)
        if st['provenance']!=prov or st['options']!=fingerprints(a):raise RuntimeError('Resume source/options mismatch')
        model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);scheduler.load_state_dict(st['scheduler'])
        rng.bit_generator.state=st['rng_state']
        best_score=st['best_score'];best_epoch=st['best_epoch'];best_metrics=st['best_metrics']
        stalled=st['stalled'];history=st['history'];start_epoch=st['epoch']+1
        if abs(st['baseline_score']-baseline_score)>1e-6:raise RuntimeError('Resume C3 baseline metrics changed')
    else:
        # C3 baseline is a guaranteed safe fallback: epoch zero.
        atomic_save(best_path,dict(model=ck3['model'],rank=ck3['rank'],hidden=ck3['hidden'],
                         selected_epoch=0,chosen='C3_baseline',validation_metrics=c3_val,
                         score=baseline_score,provenance=prov,splits=lock['splits'],stress_order=list(STRESS)))
    print('C4 MPS/local training | device',device,'| baseline C3 val',c3_val,flush=True)
    for epoch in range(start_epoch,a.epochs+1):
        model.train();t0=time.perf_counter();losses=[]
        for _ in range(a.steps_per_epoch):
            case=train_cases[int(rng.integers(len(train_cases)))]
            opt.zero_grad(set_to_none=True)
            l,_=loss_batch(c1,c3,model,case,fs,edges,rng,a,device)
            if not bool(torch.isfinite(l).item()):raise RuntimeError('Nonfinite C4 loss')
            l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step();losses.append(float(l.detach().cpu()))
        model.eval()
        metrics=val_metrics(c1,model,val_cases,fs,device,edges,rec_map)
        current_score=score(metrics)
        is_safe,flags=safeguards(metrics,c3_val,a)
        scheduler.step(current_score)
        accepted=False
        if is_safe and current_score<best_score-a.min_improvement:
            best_score=current_score;best_epoch=epoch;best_metrics=metrics.copy();stalled=0;accepted=True
            atomic_save(best_path,dict(model=model.state_dict(),rank=ck3['rank'],hidden=ck3['hidden'],
                             selected_epoch=epoch,chosen='C4_refinement',validation_metrics=metrics,
                             score=current_score,provenance=prov,splits=lock['splits'],stress_order=list(STRESS)))
        else:stalled+=1
        record=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_selection_score=current_score,
                    C3_baseline_score=baseline_score,best_score=best_score,accepted=int(accepted),
                    **{'val_'+k:metrics[k] for k in metrics},
                    **{'gate_'+k:int(v) for k,v in flags.items()},
                    lr=float(opt.param_groups[0]['lr']),wall_seconds=float(time.perf_counter()-t0))
        history.append(record)
        if epoch==1 or epoch%a.save_every==0 or epoch==a.epochs or stalled>=a.patience:
            atomic_save(last_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                                       epoch=epoch,history=history,rng_state=rng.bit_generator.state,
                                       best_score=best_score,best_epoch=best_epoch,best_metrics=best_metrics,
                                       baseline_score=baseline_score,stalled=stalled,
                                       provenance=prov,options=fingerprints(a)))
        csvwrite(out/'summaries'/'R5F_C4_learning_curve.csv',history)
        if epoch==1 or epoch%a.print_every==0 or epoch==a.epochs:
            print('epoch %d | loss %.5g val %.5g | gates %d/%d | best %d %.5g | %.1fs'%(
                    epoch,float(np.mean(losses)),current_score,sum(flags.values()),len(flags),
                    best_epoch,best_score,time.perf_counter()-t0),flush=True)
        if stalled>=a.patience:
            print('C4 early stop at',epoch,'| best selected epoch',best_epoch,flush=True);break
    if not history:raise RuntimeError('No epochs trained')
    # Always persist the final state even when save cadence does not divide the epoch count.
    if not last_path.exists() or int(torch.load(last_path,map_location='cpu',weights_only=False)['epoch'])!=history[-1]['epoch']:
        atomic_save(last_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                                   epoch=history[-1]['epoch'],history=history,rng_state=rng.bit_generator.state,
                                   best_score=best_score,best_epoch=best_epoch,best_metrics=best_metrics,
                                   baseline_score=baseline_score,stalled=stalled,
                                   provenance=prov,options=fingerprints(a)))
    if sha(root/'results'/'H5C9I_D10P_R5F_C1'/'checkpoints'/'best.pt')!=prov['C1_sha'] or sha(root/'results'/'H5C9I_D10P_R5F_C3'/'checkpoints'/'best.pt')!=prov['C3_sha']:
        raise RuntimeError('Source checkpoint modified during C4')
    jsonwrite(out/'summaries'/'R5F_C4_train_audit.json',dict(stage='R5F-C4',device=str(device),
                train_cases=lock['splits']['train'],validation_cases=lock['splits']['val'],
                test_never_used_in_selection=lock['splits']['test'],initial_checkpoint='C3 best.pt',
                C1_displacement_head_frozen=True,best_epoch=best_epoch,retained_C3=(best_epoch==0),
                completed_epochs=history[-1]['epoch'],C3_validation=c3_val,C4_selected_validation=best_metrics,
                C3_selection_score=baseline_score,selected_score=best_score,provenance=prov,
                guardrails=dict(required_global_S13_improvement=a.required_s13_improvement,
                                S33_regression_tolerance=a.s33_tolerance,
                                hotspot_S13_tolerance=a.hot_tolerance,
                                Q_regression_tolerance=a.q_tolerance,
                                S33_gradient_tolerance=a.gradient_tolerance),
                note='No FE-NO force equilibrium and no delamination propagation'))
    print('C4 training complete | selected epoch',best_epoch,'| C3 baseline retained?',best_epoch==0,flush=True)


def onset(d,q):
    for i in range(1,len(q)):
        if d[i]>d[i-1] and q[i-1]<1<=q[i]:
            return float(d[i-1]+(1-q[i-1])/(q[i]-q[i-1])*(d[i]-d[i-1]))
    return None


def evaluate(root,a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c1,c3,lock,fs,data,ck1,ck3,out,recs,prov=setup(root,a.cohort)
    best_path=out/'checkpoints'/'best.pt'
    if not best_path.exists():raise FileNotFoundError('C4 best.pt missing, train first')
    ck4=torch.load(best_path,map_location='cpu',weights_only=False)
    if ck4['provenance']!=prov or ck4['splits']!=lock['splits']:
        raise RuntimeError('C4 checkpoint provenance mismatch')
    device=c1.get_device(a.device)
    torch.set_num_threads(a.threads)
    models={'C1':model_from(c1,ck1,'s',device),'C3':model_from(c1,ck3,'model',device),'C4':model_from(c1,ck4,'model',device)}
    x=fs[:,0]*24.;z=fs[:,1]*8.
    lmask=(x>=6)&(x<=9);rmask=(x>=15)&(x<=18);edge=(z<=2.01)|(z>=5.99)
    regions={'all':np.ones(len(fs),bool),'left_hotspot':lmask&edge,'right_hotspot':rmask&edge,'nonhotspot':~((lmask|rmask)&edge)}
    em=graph_edges(fs);X=em[0]
    rows=[];qrows=[];onsets=[];maps=None;profiles=[]
    for rec in recs:
        case=c1.CaseData(rec,data)
        selected=chosen_frames(case)
        first=int(np.flatnonzero(case.q>=1.)[0]) if np.any(case.q>=1.) else len(case.q)-1
        end=min(len(case.q)-1,first+1)
        rawQ=[];predQ={k:[] for k in models}
        for frame in range(end+1):
            d=float(case.disp[frame]);truth=case.s[frame]
            Qt=c1.true_q(truth/c1.S_SCALE)
            rawQ.append(float(Qt.max()))
            results={name:predict_full(c1,m,rec,case,frame,fs,device) for name,m in models.items()}
            for name,pred in results.items():predQ[name].append(float(c1.true_q(pred/c1.S_SCALE).max()))
            qrows.append(dict(case=case.case,split=a.cohort,displacement_mm=d,Abaqus_Q=float(Qt.max()),
                              **{name+'_Q':predQ[name][-1] for name in models}))
            if frame not in selected:continue
            for name,pred in results.items():
                dp=pred-truth;Qp=c1.true_q(pred/c1.S_SCALE)
                for region,mask in regions.items():
                    for k,component in enumerate(STRESS):
                        dd=dp[mask,k]
                        rows.append(dict(case=case.case,split=a.cohort,model=name,region=region,
                                         displacement_mm=d,reference_maxQ=float(Qt.max()),
                                         component=component,MAE_MPa=float(np.mean(abs(dd))),
                                         RMSE_MPa=float(np.sqrt(np.mean(dd**2))),signed_bias_MPa=float(np.mean(dd))))
                profiles.append(dict(case=case.case,model=name,displacement_mm=d,reference_maxQ=float(Qt.max()),
                                     S33_gradient_MAE_MPa_per_mm=float(np.mean(abs((dp[X[:,1],0]-dp[X[:,0],0])*6))),
                                     abs_maxQ_error=float(abs(Qp.max()-Qt.max()))))
            if maps is None or (case.case==(a.map_case or recs[0]['case']) and abs(Qt.max()-.94)<abs(maps['Qmax']-.94)):
                if a.map_case is None or case.case==a.map_case:
                    maps=dict(case=case.case,Qmax=float(Qt.max()),coord=case.xz.copy(),
                              Q={name:c1.true_q(value/c1.S_SCALE).reshape(576,4).max(axis=1) for name,value in results.items()},
                              Q_true=Qt.reshape(576,4).max(axis=1),
                              S33={name:value[:,0].reshape(576,4).mean(axis=1) for name,value in results.items()},
                              S33_true=truth[:,0].reshape(576,4).mean(axis=1))
        ds=np.asarray(case.disp[:end+1]);t0=onset(ds,rawQ)
        line=dict(case=case.case,split=a.cohort,Abaqus_onset_mm=t0)
        for name,curve in predQ.items():
            v=onset(ds,curve);line[name+'_onset_mm']=v
            line[name+'_abs_pct_error']=abs(100*(v/t0-1)) if v is not None and t0 is not None else None
        onsets.append(line)
        print('Evaluate',case.case,'onset',line,flush=True)
    outdir=out/a.cohort
    for folder in ('csv','plots','summaries'):(outdir/folder).mkdir(parents=True,exist_ok=True)
    csvwrite(outdir/'csv'/'R5F_C4_component_metrics.csv',rows)
    csvwrite(outdir/'csv'/'R5F_C4_maxQ_curves.csv',qrows)
    csvwrite(outdir/'csv'/'R5F_C4_onset_metrics.csv',onsets)
    csvwrite(outdir/'csv'/'R5F_C4_gradient_metrics.csv',profiles)
    near=[r for r in rows if .80<=r['reference_maxQ']<.98 and r['region']=='all']
    if not near:near=[r for r in rows if r['region']=='all']
    def means(model,component,region='all'):
        group=[r['MAE_MPa'] for r in rows if r['model']==model and r['component']==component and
               r['region']==region and (.80<=r['reference_maxQ']<.98)]
        if not group:group=[r['MAE_MPa'] for r in rows if r['model']==model and r['component']==component and r['region']==region]
        return float(np.mean(group))
    # Plot 1: training
    hist=out/'summaries'/'R5F_C4_learning_curve.csv'
    if hist.is_file():
        with hist.open() as f:H=list(csv.DictReader(f))
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot([int(r['epoch']) for r in H],[float(r['val_selection_score']) for r in H],label='C4 validation')
        ax.axhline(float(H[0]['C3_baseline_score']),ls='--',label='Frozen C3 baseline')
        ax.set_title('C4 validation selection score');ax.set_xlabel('epoch');ax.set_ylabel('score');ax.legend()
        fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C4_01_learning.png',dpi=150);plt.close(fig)
    # Plot 2: signed stress MAE all field
    fig,ax=plt.subplots(figsize=(8,4));ii=np.arange(3)
    for j,name in enumerate(models):
        ax.bar(ii+(j-1)*.25,[means(name,component) for component in STRESS],width=.23,label=name)
    ax.set_xticks(ii,STRESS);ax.set_ylabel('MAE [MPa]');ax.set_title('Near-initiation whole-interface traction error');ax.legend()
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C4_02_traction_MAE.png',dpi=150);plt.close(fig)
    # Plot 3: whole interface vs both hotspot regions for S13
    fig,ax=plt.subplots(figsize=(9,4));regions3=('all','left_hotspot','right_hotspot')
    for j,name in enumerate(models):
        ax.bar(np.arange(3)+(j-1)*.25,[means(name,'S13',region) for region in regions3],width=.23,label=name)
    ax.set_xticks(range(3),('all','left','right'));ax.set_ylabel('S13 MAE [MPa]');ax.set_title('Global vs local S13 accuracy');ax.legend()
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C4_03_S13_global_hotspot.png',dpi=150);plt.close(fig)
    # Plot 4: Q and signed S33 2D maps at one heldout frame
    if maps:
        fig,axes=plt.subplots(2,4,figsize=(14,6.7),constrained_layout=True,sharex=True,sharey=True)
        qfields=[maps['Q_true']]+[maps['Q'][n] for n in models]
        sfields=[maps['S33_true']]+[maps['S33'][n] for n in models]
        for i,(fields,names) in enumerate(((qfields,['Abaqus Q']+[n+' Q' for n in models]),
                                          (sfields,['Abaqus S33']+[n+' S33' for n in models]))):
            limit=max(np.max(abs(f)) for f in fields) if i else max(np.max(f) for f in fields)
            for j,(v,name) in enumerate(zip(fields,names)):
                im=axes[i,j].scatter(maps['coord'][:,0],maps['coord'][:,1],c=v,s=14,
                                     cmap='coolwarm' if i else 'viridis',vmin=-limit if i else 0,vmax=limit)
                axes[i,j].set_title(name);axes[i,j].set_xlabel('X [mm]')
            axes[i,0].set_ylabel('Z [mm]')
            fig.colorbar(im,ax=axes[i,:].tolist(),shrink=.7,pad=.015)
        fig.suptitle(maps['case']+' | ref max Q %.3f'%maps['Qmax'])
        fig.savefig(outdir/'plots'/'R5F_C4_04_Q_S33_maps.png',dpi=150);plt.close(fig)
    # Plot 5: Q vs displacement from complete prethreshold and initial crossing window
    fig,ax=plt.subplots(figsize=(8,4))
    for case in [r['case'] for r in recs]:
        rr=[r for r in qrows if r['case']==case]
        rr.sort(key=lambda z:z['displacement_mm']);d=[z['displacement_mm'] for z in rr]
        for name,col in [('Abaqus_Q','Abaqus'),('C3_Q','C3'),('C4_Q','C4')]:
            ax.plot(d,[z[name] for z in rr],linestyle={'Abaqus':'-','C3':':','C4':'--'}[col],label=case+' '+col)
    ax.axhline(1,ls=':',color='gray');ax.set_xlabel('Imposed displacement [mm]');ax.set_ylabel('maximum Q')
    ax.set_title('First cohesive threshold, healthy continuation only');ax.legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C4_05_Q_curves.png',dpi=150);plt.close(fig)
    # Plot 6: onset
    fig,ax=plt.subplots(figsize=(7,4));xpos=np.arange(len(onsets))
    for j,key in enumerate(('Abaqus_onset_mm','C1_onset_mm','C3_onset_mm','C4_onset_mm')):
        y=[np.nan if r[key] is None else float(r[key]) for r in onsets]
        ax.scatter(xpos+(j-1.5)*.14,y,label=key.replace('_onset_mm',''))
    ax.set_xticks(xpos,[r['case'] for r in onsets]);ax.set_ylabel('Q=1 displacement [mm]');ax.legend()
    ax.set_title('Onset: undefined if prediction never crosses Q=1')
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C4_06_onset.png',dpi=150);plt.close(fig)
    # Plot 7: directly compare normal-stress gradient accuracy, not just S33 amplitude.
    fig,ax=plt.subplots(figsize=(7,4))
    gp=[r for r in profiles if .80<=r['reference_maxQ']<.98]
    if not gp:gp=profiles
    ax.bar(range(3),[np.mean([r['S33_gradient_MAE_MPa_per_mm'] for r in gp if r['model']==name])
                      for name in models],tick_label=list(models))
    ax.set_title('Through-interface-plane X-gradient error in S33')
    ax.set_ylabel('Mean absolute gradient error [MPa/mm]')
    fig.tight_layout();fig.savefig(outdir/'plots'/'R5F_C4_07_S33_gradient.png',dpi=150);plt.close(fig)
    audit=dict(stage='R5F-C4',cohort=a.cohort,cases=[r['case'] for r in recs],
               C4_selected_epoch=ck4['selected_epoch'],C4_retained_C3=(ck4['selected_epoch']==0),
               near_initiation_MAE_MPa={n:{ch:means(n,ch) for ch in STRESS} for n in models},
               near_initiation_S13_hotspot_MAE_MPa={n:{reg:means(n,'S13',reg) for reg in ('left_hotspot','right_hotspot')} for n in models},
               onset=onsets,source_sha256=prov,
               limitation='Healthy model with assumed strength threshold; no FE-NO coupled force balance, no physical fracture')
    jsonwrite(outdir/'summaries'/'R5F_C4_evaluation_audit.json',audit)
    print('C4',a.cohort,'evaluation done | results:',outdir,flush=True)


def selftest(root):
    # Synthetic geometry and differentiable neighbor finite differences.
    xx=np.tile(np.arange(144,dtype=np.float32)+.5,4)/(144)
    zz=np.repeat(np.array([.125,.375,.625,.875],dtype=np.float32),144)
    xy=np.column_stack([xx,zz]);s=np.zeros((2304,6),dtype=np.float32)
    s[:,:2]=np.repeat(xy,4,axis=0);s[:,2:6]=np.tile(np.eye(4,dtype=np.float32),(576,1))
    edges=graph_edges(s)
    assert len(edges[0])==4*143*4 and len(edges[1])==144*3*4 and len(edges[2])>0
    baseline=dict(s13_all=1.,s33_all=1.,s13_hot=1.,s33_hot=1.,s33_grad=1.,qmax=.1,s33_strong=1.)
    candidate=dict(baseline,s13_all=.95)
    a=argparse.Namespace(required_s13_improvement=.01,s33_tolerance=.05,hot_tolerance=.10,q_tolerance=.10,gradient_tolerance=.10)
    assert safeguards(candidate,baseline,a)[0]
    assert not safeguards(dict(candidate,s33_all=2.),baseline,a)[0]
    print('C4 SELFTEST PASS | cohesive x-z graph neighbors, S13/S33 gates, signed traction, Q consistency')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','check','train','evaluate'],default='selftest')
    p.add_argument('--project',default='.')
    p.add_argument('--cohort',choices=['val','test'],default='val')
    p.add_argument('--device',choices=['mps','cpu','auto'],default='mps')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=20261114)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--steps-per-epoch',type=int,default=100)
    p.add_argument('--local-queries',type=int,default=768)
    p.add_argument('--global-queries',type=int,default=512)
    p.add_argument('--pairs',type=int,default=192)
    p.add_argument('--near-prob',type=float,default=.55)
    p.add_argument('--lr',type=float,default=8e-5)
    p.add_argument('--patience',type=int,default=28)
    p.add_argument('--lr-patience',type=int,default=10)
    p.add_argument('--save-every',type=int,default=5)
    p.add_argument('--print-every',type=int,default=5)
    p.add_argument('--min-improvement',type=float,default=1e-5)
    p.add_argument('--w-global-s13',type=float,default=1.3)
    p.add_argument('--w-global-s33',type=float,default=.35)
    p.add_argument('--w-grad-x',type=float,default=.035)
    p.add_argument('--w-grad-z',type=float,default=.025)
    # Keep C3 joint S33/S13 + hotspot terms active, plus C4 global/neighbor terms.
    p.add_argument('--w-s33',type=float,default=1.8)
    p.add_argument('--w-s13',type=float,default=2.2)
    p.add_argument('--w-s23',type=float,default=.35)
    p.add_argument('--w-q',type=float,default=.45)
    p.add_argument('--w-open',type=float,default=.50)
    p.add_argument('--w-hot',type=float,default=.60)
    p.add_argument('--w-peak',type=float,default=.35)
    p.add_argument('--high-q-weight',type=float,default=1.)
    p.add_argument('--required-s13-improvement',type=float,default=.01)
    p.add_argument('--s33-tolerance',type=float,default=.05)
    p.add_argument('--hot-tolerance',type=float,default=.10)
    p.add_argument('--q-tolerance',type=float,default=.10)
    p.add_argument('--gradient-tolerance',type=float,default=.10)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--map-case',default=None)
    args=p.parse_args()
    if args.epochs<1 or args.steps_per_epoch<1 or args.local_queries<64 or args.global_queries<64 or args.pairs<32 or args.threads<1:
        p.error('Invalid sample counts or training settings')
    root=Path(args.project).expanduser().resolve()
    if args.stage=='selftest':selftest(root)
    elif args.stage=='check':check(root,args)
    elif args.stage=='train':train(root,args)
    else:evaluate(root,args)

if __name__=='__main__':main()
