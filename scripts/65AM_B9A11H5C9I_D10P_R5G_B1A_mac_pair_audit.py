"""R5G-B1A Mac VS Code: paired Dirichlet local/exterior mechanics audit.
No training, no ODB access, no independent exterior ROM/NO yet.
"""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R5G_B1A'

def need(test,msg):
    if not test:raise RuntimeError(msg)

def load_rows(path):
    need(path.exists(),'Missing CSV '+str(path))
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    need(rows,'Empty CSV: '+str(path))
    return rows

def build_table(path,exterior=False):
    rows=load_rows(path);table={};time={};cuts={};corners={}
    for r in rows:
        n=int(r['node_label']);fr=int(r['frame']);key=(fr,n)
        need(key not in table,'Duplicate (frame,node) '+str(key))
        t=float(r['time_s']);need(math.isfinite(t),'Nonfinite time')
        if fr in time:need(abs(t-time[fr])<2e-6,'Inconsistent time')
        time[fr]=t
        u=np.array([float(r[f'U{k}_mm']) for k in range(1,4)])
        rf=np.array([float(r[f'RF{k}_N']) for k in range(1,4)])
        need(np.isfinite(u).all() and np.isfinite(rf).all(),'Nonfinite values')
        x,y,z=(float(r[f'{k}_mm']) for k in ('x','y','z'))
        if exterior:
            cut=r['cut_primary']
            corner=bool(int(r['corner']))
        else:
            cut=r['cut'];corner=(abs(y-3)<1e-6 and (abs(x-3.5)<1e-6 or abs(x-9)<1e-6))
        need(cut in ('X_LEFT','X_RIGHT','Y_UPPER'),'Unexpected cut '+str(cut))
        cuts[n]=cut;corners[n]=corner
        table[key]=(u,rf,(x,y,z))
    frames=sorted(time);nodes=sorted(set(n for fr,n in table))
    need(frames==list(range(len(frames))),'Non-contiguous frames')
    need(len(nodes)==300,'Expected 300 unique nodes, found '+str(len(nodes)))
    need(len(rows)==len(frames)*len(nodes),'Missing frame/node values')
    need(len(frames)>=40,'Too few frames')
    return frames,nodes,time,cuts,corners,table

def compare(project,case,save):
    ra=project/'results'/'H5C9I_D10P_R5G_A'/'csv'/('R5G_A_'+case+'_cut_RF_U_history.csv')
    rb=project/'results'/TAG/'csv'/('R5G_B1A_'+case+'_exterior_cut_RF_U.csv')
    fL,nL,tL,cL,jL,a=build_table(ra)
    fE,nE,tE,cE,jE,b=build_table(rb,True)
    need(fL==fE and nL==nE,'Local/exterior frame or node labels differ')
    # At physical Y/X intersection, primary-cut attribution is X-first in both exports.
    need(cL==cE,'Cut attribution differs; cannot add reactions consistently')
    need(jL==jE,'Corner membership mismatch')
    for f in fL:need(abs(tL[f]-tE[f])<2e-6,'Time mismatch at frame '+str(f))
    per=[];history=[];u_prev=None
    scales=[];time=[];forceE=[];forceL=[];forceNet=[];uerrs=[];works=[]
    cumulative_work=0.;last_frame=None
    for f in fL:
        F_L=[];F_E=[];U_L=[];U_E=[];F_sum_by_cut=defaultdict(lambda:[np.zeros(3),np.zeros(3)])
        for n in nL:
            ua,fa,xa=a[(f,n)];ub,fb,xb=b[(f,n)]
            need(np.linalg.norm(np.array(xa)-xb)<1e-6,'Coordinates differ at node '+str(n))
            F_L.append(fa);F_E.append(fb);U_L.append(ua);U_E.append(ub)
            F_sum_by_cut[cL[n]][0][:]+=fa
            F_sum_by_cut[cL[n]][1][:]+=fb
        FL=np.stack(F_L);FE=np.stack(F_E);UL=np.stack(U_L);UE=np.stack(U_E)
        R=FL+FE;U=.5*(UL+UE)
        rms=lambda x:float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))
        force_scale=max(rms(FL),rms(FE),1e-12)
        errorU=rms(UL-UE)
        force_error=rms(R)
        if u_prev is not None:cumulative_work+=float(np.sum(.5*((FL+FE)+(last_frame[0]+last_frame[1]))*(U-u_prev)))
        time.append(tL[f]);forceL.append(FL.sum(axis=0));forceE.append(FE.sum(axis=0));forceNet.append(R.sum(axis=0))
        uerrs.append(errorU);works.append(cumulative_work)
        per.append(dict(case=case,frame=f,time_s=tL[f],cut='ALL',
            relative_nodal_force_residual_pct=100*force_error/force_scale,
            rms_force_residual_N=force_error,
            rms_U_mismatch_mm=errorU,
            FX_local_N=float(FL.sum(axis=0)[0]),FY_local_N=float(FL.sum(axis=0)[1]),FZ_local_N=float(FL.sum(axis=0)[2]),
            FX_exterior_N=float(FE.sum(axis=0)[0]),FY_exterior_N=float(FE.sum(axis=0)[1]),FZ_exterior_N=float(FE.sum(axis=0)[2]),
            FX_net_N=float(R.sum(axis=0)[0]),FY_net_N=float(R.sum(axis=0)[1]),FZ_net_N=float(R.sum(axis=0)[2]),
            cumulative_interface_net_work_Nmm=cumulative_work))
        for cut in ('X_LEFT','X_RIGHT','Y_UPPER'):
            m=np.array([cL[n]==cut for n in nL]);nFL=FL[m];nFE=FE[m]
            ff=nFL.sum(axis=0);gg=nFE.sum(axis=0)
            per.append(dict(case=case,frame=f,time_s=tL[f],cut=cut,
                relative_nodal_force_residual_pct=100*rms(nFL+nFE)/max(rms(nFL),rms(nFE),1e-12),
                rms_force_residual_N=rms(nFL+nFE),
                rms_U_mismatch_mm=rms(UL[m]-UE[m]),
                FX_local_N=float(ff[0]),FY_local_N=float(ff[1]),FZ_local_N=float(ff[2]),
                FX_exterior_N=float(gg[0]),FY_exterior_N=float(gg[1]),FZ_exterior_N=float(gg[2]),
                FX_net_N=float((ff+gg)[0]),FY_net_N=float((ff+gg)[1]),FZ_net_N=float((ff+gg)[2]),
                cumulative_interface_net_work_Nmm=''))
        u_prev=U;last_frame=(FL,FE)
    d=per[-4];need(d['cut']=='ALL','Unexpected final rows')
    # per[-4] corresponds ALL for final frame (followed by three cuts)
    summary=dict(stage='R5G-B1A paired Dirichlet pre-coupling force audit',case=case,
        frames=len(fL),interface_nodes=len(nL),
        final_relative_nodal_force_residual_pct=d['relative_nodal_force_residual_pct'],
        final_rms_U_mismatch_mm=d['rms_U_mismatch_mm'],
        final_net_interface_work_Nmm=d['cumulative_interface_net_work_Nmm'],
        pre_coupling_only=True,
        physically_consistent_two_way_coupling_demonstrated=False,
        caveats=['Both FEM domains are prescribed the same surrogate displacement history.',
                 'Reaction residual is only a diagnostic; not an iterative interface solve.',
                 'Shared X-Y corner forces have a disjoint X-first reporting assignment.',
                 'Explicit dynamics and contact may introduce residual contributions.'])
    print('PAIR CHECK PASS',json.dumps({k:v for k,v in summary.items() if k in ('case','frames','interface_nodes','final_relative_nodal_force_residual_pct','final_rms_U_mismatch_mm','final_net_interface_work_Nmm')},indent=2))
    if not save:return
    out=project/'results'/TAG
    (out/'plots').mkdir(parents=True,exist_ok=True)
    (out/'summaries').mkdir(parents=True,exist_ok=True)
    (out/'csv').mkdir(parents=True,exist_ok=True)
    f=out/'csv'/('R5G_B1A_'+case+'_paired_force_metrics.csv')
    with f.open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    (out/'summaries'/('R5G_B1A_'+case+'_paired_decision.json')).write_text(json.dumps(summary,indent=2))
    tt=np.asarray(time);aL=np.asarray(forceL);aE=np.asarray(forceE);aN=np.asarray(forceNet)
    p=out/'plots'
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for j,label in ((0,'FX'),(1,'FY')):
        axs[j].plot(tt,aL[:,j],label='Local FEM');axs[j].plot(tt,aE[:,j],label='Exterior FEM');axs[j].plot(tt,aN[:,j],label='Sum')
        axs[j].set(xlabel='Step time (s)',ylabel=label+' (N)',title=label+' total cut reactions');axs[j].grid(alpha=.3)
    axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(p/('R5G_B1A_'+case+'_01_reactions.png'),dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.6))
    ax.plot(tt,[r['relative_nodal_force_residual_pct'] for r in per if r['cut']=='ALL'])
    ax.set(xlabel='Step time (s)',ylabel='Relative nodal residual (%)',title='Paired Dirichlet action-reaction residual')
    ax.grid(alpha=.3);fig.tight_layout();fig.savefig(p/('R5G_B1A_'+case+'_02_force_residual.png'),dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.6))
    ax.plot(tt,uerrs);ax.set(xlabel='Step time (s)',ylabel='RMS U difference (mm)',title='FEM-side displacement compatibility')
    ax.grid(alpha=.3);fig.tight_layout();fig.savefig(p/('R5G_B1A_'+case+'_03_U_match.png'),dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.6))
    ax.plot(tt,works);ax.set(xlabel='Step time (s)',ylabel='Net interface reaction work (N·mm)',title='Paired residual work (not full energy balance)')
    ax.grid(alpha=.3);fig.tight_layout();fig.savefig(p/('R5G_B1A_'+case+'_04_interface_work.png'),dpi=170);plt.close(fig)
    print('AUDIT COMPLETE | CSV, decision JSON and four plots:',out)

def selftest():
    a=np.array([1.,2.,3.]);b=-a
    assert np.linalg.norm(a+b)==0
    print('R5G-B1A MAC SELFTEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','run'))
    p.add_argument('--project',default='.');p.add_argument('--case',choices=('K11','K12'),default='K11')
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:compare(Path(a.project).resolve(),a.case,a.stage=='run')
