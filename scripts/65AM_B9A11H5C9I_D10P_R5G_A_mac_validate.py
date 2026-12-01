#!/usr/bin/env python3
"""R5G-A comparison of one-way FE-surrogate subdomain versus held-out full Abaqus.
Reference NPZ is used ONLY in evaluation, never in the boundary handoff builder.
"""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np

TAG='H5C9I_D10P_R5G_A'

def need(v,msg):
    if not v:raise RuntimeError(msg)

def loadcsv(path):
    need(path.exists(),'Missing Windows export: '+str(path))
    with path.open(newline='') as f:return list(csv.DictReader(f))

def outcsv(path,rows):
    need(rows,'Empty rows '+str(path));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def qfun(st):
    s=np.asarray(st,dtype=float)
    return (np.maximum(s[...,0],0.)/20.)**2+(s[...,1]/8.)**2+(s[...,2]/8.)**2

def selftest():
    s=np.array([[2.,4.,6.],[-2.,4.,6.]])
    assert abs(float(qfun(s)[1])-.8125)<1e-10
    assert abs(float(qfun(s)[0])-.8225)<1e-10
    print('R5G-A Mac validation SELFTEST PASS')

def run(root,case,stage):
    csvroot=root/'results'/TAG/'csv'
    arows=loadcsv(csvroot/('R5G_A_'+case+'_interior_U.csv'))
    srows=loadcsv(csvroot/('R5G_A_'+case+'_cohesive_S_Q.csv'))
    brows=loadcsv(csvroot/('R5G_A_'+case+'_cut_RF_U_history.csv'))
    handoff=loadcsv(root/'results'/TAG/'handoff'/('R5G_A_'+case+'_XY_AFFINE_U.csv'))
    summary=root/'results'/TAG/'summaries'/('R5G_A_'+case+'_export.json')
    need(summary.exists(),'Missing ODB export audit')
    e=json.loads(summary.read_text())
    need(e['case']==case,'Case mismatch in export')
    need(len(arows)==4160 and len(srows)==264,'Incorrect FEM output data counts')
    need(len(brows)>=9000,'Missing cut U and RF histories')
    if stage=='check':print('R5G-A CHECK PASS; source:',case,'U rows',len(arows),'S rows',len(srows),'cut',len(brows));return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/('R5F_B2B_'+case+'_aligned_U_S.npz')
    need(source.exists(),'Full reference NPZ must be present on Mac for evaluation '+str(source))
    with np.load(source,allow_pickle=False) as z:
        l=z['node_labels'].copy();t=z['times_s'].copy();U=z['U_mm'].copy()
        cl=z['cohesive_element_labels'].copy();CS=z['cohesive_S_MPa'].copy()
        xz=z['cohesive_xz_mm'].copy()
    need(len(l)==13050 and len(cl)==576,'Reference mesh mismatch')
    lmap={int(v):i for i,v in enumerate(l)};cmap={int(v):i for i,v in enumerate(cl)}
    rows=[]; snapshots={};
    for st in ('half','end'):
        ur=[r for r in arows if r['stage']==st]; sr=[r for r in srows if r['stage']==st]
        need(len(ur)==2080 and len(sr)==132,'Incomplete snapshot '+st)
        time=float(ur[0]['time_s']);k=int(np.argmin(abs(t-time)))
        need(abs(float(t[k])-time)<.00032,'Target reference frame mismatch '+st)
        rU=np.stack([U[k,lmap[int(r['node_label'])]] for r in ur]);
        pU=np.array([[float(r['U%d_mm'%j]) for j in (1,2,3)] for r in ur])
        rms=np.sqrt(np.mean((pU-rU)**2,axis=0));den=np.sqrt(np.mean(rU**2,axis=0))
        relative=rms/np.maximum(den,1e-10)
        sc=np.stack([CS[k,cmap[int(r['element_label'])]].mean(axis=0) for r in sr])
        sp=np.array([[float(r[z]) for z in ('S33_MPa','S13_MPa','S23_MPa')] for r in sr])
        Qref=np.array([float(qfun(CS[k,cmap[int(r['element_label'])]]).max()) for r in sr])
        Qpred=np.array([float(r['Q_max_ip']) for r in sr]);dQ=Qpred-Qref
        ids=np.array([int(r['element_label']) for r in sr]);xx=np.array([xz[cmap[int(v)],0] for v in ids]);zz=np.array([xz[cmap[int(v)],1] for v in ids]);
        row={'case':case,'stage':st,'time_s':time,'reference_frame':int(k),
             'U1_RMSE_mm':rms[0],'U2_RMSE_mm':rms[1],'U3_RMSE_mm':rms[2],
             'U2_relL2_pct':100*relative[1],
             'S33_MAE_MPa':np.mean(abs(sp[:,0]-sc[:,0])),
             'S13_MAE_MPa':np.mean(abs(sp[:,1]-sc[:,1])),
             'S23_MAE_MPa':np.mean(abs(sp[:,2]-sc[:,2])),
             'cohesive_Q_RMSE':np.sqrt(np.mean(dQ*dQ)),
             'Qref_max':np.max(Qref),'Qsub_max':np.max(Qpred),
             'Qmax_abs_error':abs(np.max(Qpred)-np.max(Qref))}
        rows.append(row)
        snapshots[st]=dict(Uref=rU,Upred=pU,sc=sc,sp=sp,Qref=Qref,Qpred=Qpred,x=xx,z=zz)
    cut_by_frame=defaultdict(dict)
    for r in brows:
        frame=int(r['frame']);n=int(r['node_label']);cut_by_frame[frame][n]=r
    need(all(len(k)==300 for k in cut_by_frame.values()),'Missing 300 cut records at one or more frames')
    frames=sorted(cut_by_frame);hand_by_frame=defaultdict(dict)
    for r in handoff:hand_by_frame[int(r['frame'])][int(r['node_label'])]=r
    work=0.; workseries=[];missing=0;duerr=[]; fsum={}
    for j,k in enumerate(frames):
        if k not in hand_by_frame:missing+=1;continue
        for n,r in cut_by_frame[k].items():
            if n not in hand_by_frame[k]:missing+=1;continue
            h=hand_by_frame[k][n]
            duerr.extend(float(r['U%d_mm'%ii])-float(h['U%d_mm'%ii]) for ii in (1,2,3))
        moments=defaultdict(lambda:np.zeros(3,dtype=float));
        for n,r in cut_by_frame[k].items():
            moments[r['cut']]+=np.array([float(r['RF%d_N'%ii]) for ii in (1,2,3)])
        if j:
            prior=cut_by_frame[frames[j-1]]
            for nid,r in cut_by_frame[k].items():
                prev=prior[nid]
                f0=np.array([float(prev['RF%d_N'%i]) for i in (1,2,3)])
                f1=np.array([float(r['RF%d_N'%i]) for i in (1,2,3)])
                u0=np.array([float(prev['U%d_mm'%i]) for i in (1,2,3)])
                u1=np.array([float(r['U%d_mm'%i]) for i in (1,2,3)])
                work+=float(np.dot(.5*(f0+f1),u1-u0))
        sample=next(iter(cut_by_frame[k].values()))
        workseries.append(dict(frame=k,time_s=float(sample['time_s']),cut_reaction_work_Nmm=work,
                   X_LEFT_F2_N=moments['X_LEFT'][1],X_RIGHT_F2_N=moments['X_RIGHT'][1],
                   Y_UPPER_F2_N=moments['Y_UPPER'][1],
                   sum_cut_F2_N=sum(v[1] for v in moments.values())))
    need(missing==0,'Handoff has missing frame/node match: '+str(missing))
    bc=np.asarray(duerr,float);need(np.isfinite(bc).all(),'Invalid BC diagnostics')
    bcrms=np.sqrt(np.mean(bc*bc));bcmax=max(abs(bc))
    need(bcmax<.001,'Abaqus boundary displacements differ substantially from supplied amplitudes; do not trust results')
    plots=root/'results'/TAG/'plots'; plots.mkdir(parents=True,exist_ok=True)
    end=snapshots['end']
    fig,ax=plt.subplots(figsize=(6,5));ax.scatter(end['Uref'][:,1],end['Upred'][:,1],s=7,alpha=.3)
    mi=min(end['Uref'][:,1].min(),end['Upred'][:,1].min());ma=max(end['Uref'][:,1].max(),end['Upred'][:,1].max())
    ax.plot([mi,ma],[mi,ma],'k--');ax.set(xlabel='Full FEM U2 (mm)',ylabel='Reduced FE U2 (mm)',title='R5G-A | End interior U2, '+case);fig.tight_layout();fig.savefig(plots/'R5G_A_01_interior_U2.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ind=np.argsort(end['x']);ax.scatter(end['x'][ind],end['Qref'][ind],s=15,label='Full FEM Q')
    ax.scatter(end['x'][ind],end['Qpred'][ind],s=9,label='Reduced FE Q');ax.set(xlabel='X (mm)',ylabel='Cohesive initiation index Q',title='R5G-A | Left-domain cohesive risk (pre-initiation)');ax.legend();fig.tight_layout();fig.savefig(plots/'R5G_A_02_cohesive_Q.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4));
    for i,label in enumerate(('S33','S13')):
        axs[i].scatter(end['sc'][:,i],end['sp'][:,i],s=12,alpha=.5);lo=min(end['sc'][:,i].min(),end['sp'][:,i].min());hi=max(end['sc'][:,i].max(),end['sp'][:,i].max())
        axs[i].plot([lo,hi],[lo,hi],'k--');axs[i].set(xlabel='Full FEM '+label+' (MPa)',ylabel='Reduced FEM '+label+' (MPa)',title=label+' traction')
    fig.tight_layout();fig.savefig(plots/'R5G_A_03_S33_S13.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));w=workseries
    ax.plot([r['time_s'] for r in w],[r['cut_reaction_work_Nmm'] for r in w],label='Sampled cut reaction work')
    ax.set(xlabel='Time (s)',ylabel='Work (N mm)',title='R5G-A | Diagnostic of prescribed cut work');ax.legend();fig.tight_layout();fig.savefig(plots/'R5G_A_04_cut_work.png',dpi=150);plt.close(fig)
    result=root/'results'/TAG
    outcsv(result/'summaries'/('R5G_A_'+case+'_comparison.csv'),rows)
    outcsv(result/'summaries'/('R5G_A_'+case+'_cut_work.csv'),workseries)
    audit={'case':case,'scope':'ONE-WAY surrogate-imposed X-Y FEM; no force-exchange iteration',
           'stage_results':[{k:(float(v) if isinstance(v,(np.integer,np.floating)) else v) for k,v in r.items()} for r in rows],
           'boundary_amplitude_RMS_mismatch_mm':float(bcrms),'boundary_amplitude_max_mismatch_mm':float(bcmax),
           'sampled_cut_work_final_Nmm':float(work),
           'limits':['No traction equilibrium proven','Cohesive S is not the traction on X/Y cut faces',
                     'Full reference used for evaluation only','No whole-system speedup can be inferred']}
    (result/'summaries'/('R5G_A_'+case+'_decision.json')).write_text(json.dumps(audit,indent=2))
    print('R5G-A EVALUATION COMPLETE | '+case)
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--project',default='.');p.add_argument('--case',default='K11');a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:run(Path(a.project).expanduser().resolve(),a.case,a.stage)
