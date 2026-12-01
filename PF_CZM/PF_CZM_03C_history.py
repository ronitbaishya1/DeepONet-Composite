#!/usr/bin/env python3
"""03C local candidate cohesive damage law, arbitrary 2D separation histories.
N, mm, MPa. Irreversible stiffness loss D, not an irreversible spatial phase d.
Instantaneous elastic mode mix, BK-calibrated resistance; not an Abaqus law claim.
No spatial gradient, FE, fatigue, friction or experimental calibration.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=dict(Kn=24000.,Ks=18000.,tn0=40.,ts0=60.,GIc=.3,GIIc=.8,eta=1.6)
REF_NAMES=('MODE_I','BETA25','BETA50','BETA75','MODE_II','MODE_II_NEG','BETA50_CYCLE','COMPRESSION','COMPRESSION_SHEAR')

def calibration(beta,p=P):
    L0=p['Kn']/p['tn0']**2; L1=p['Ks']/p['ts0']**2
    L=L0+(L1-L0)*beta
    Y0=.5/L; G=p['GIc']+(p['GIIc']-p['GIc'])*beta**p['eta']; c=1-Y0/G
    if not 0<c<1: raise ValueError('Require Gc > Y0 > 0')
    return Y0,G,c,L,L1-L0

def state(delta,Dold,p=P):
    """Trial update; caller commits D and dissipation only on accepted increment."""
    n,s=np.asarray(delta,float); kn,ks=p['Kn'],p['Ks']
    if not np.isfinite([n,s,Dold]).all() or not 0<=Dold<=1: raise ValueError('Invalid state')
    np_=max(n,0.); nm=min(n,0.); b=np.array([kn*np_,ks*s]); Y=.5*(kn*np_**2+ks*s*s)
    Q=(b[0]/p['tn0'])**2+(b[1]/p['ts0'])**2
    beta=0.5*ks*s*s/Y if Y>0 else 0.
    Y0,G,c,L,Lp=calibration(beta,p)
    raw=(1-1/np.sqrt(Q))/c if Q>0 else -np.inf
    D=float(np.clip(raw,Dold,1.)); active= Dold<raw<1.
    traction=(1-D)*b+np.array([kn*nm,0.])
    stored=(1-D)*Y+.5*kn*nm**2
    # Integral of the frozen-current-mode resistance over this damage increment.
    # Equals Y0/c * [1/(1-cD)-1/(1-cDold)], evaluated without cancellation.
    diss=Y0*(D-Dold)/((1-c*D)*(1-c*Dold))
    R=Y0/(1-c*D)**2
    # Scaled consistency residual, respecting both damage bounds.
    scale=max(Y,R,1e-30); resid=abs(D-np.clip(D+(Y-R)/scale,Dold,1.))
    C=np.diag([kn if n<0 else (1-D)*kn,(1-D)*ks]); gradD=np.zeros(2)
    if active:
        grad_beta=(np.array([0.,ks*s])-beta*b)/Y
        grad_Q=2*b*np.array([kn/p['tn0']**2,ks/p['ts0']**2])
        grad_Y0=-(Y0*Lp/L)*grad_beta
        grad_G=(p['GIIc']-p['GIc'])*p['eta']*beta**(p['eta']-1)*grad_beta
        grad_c=-grad_Y0/G+Y0*grad_G/G**2
        gradD=(.5*Q**(-1.5)*grad_Q-raw*grad_c)/c
        C-=np.outer(b,gradD)
    branch='active' if active else ('failed' if D>=1 else 'elastic_or_frozen')
    return dict(D=D,t=traction,stored=stored,diss=diss,Q=Q,beta=beta,Y=Y,R=R,Gc=G,c=c,resid=resid,C=C,branch=branch)

def run_path(points,labels):
    Dold=0.; w=0.; diss=0.; t0=np.zeros(2); x0=np.zeros(2); rows=[]
    for i,(x,label) in enumerate(zip(points,labels)):
        r=state(x,Dold); D=r['D']; t=r['t']; w+=float(.5*(t+t0)@(x-x0)); diss+=r['diss']
        rows.append(dict(step=i,stage=label,delta_n_mm=float(x[0]),delta_s_mm=float(x[1]),beta=r['beta'],Q_trial=r['Q'],D=D,delta_D=D-Dold,tn_MPa=float(t[0]),ts_MPa=float(t[1]),Y_N_per_mm=r['Y'],R_N_per_mm=r['R'],Gc_instant_N_per_mm=r['Gc'],stored_N_per_mm=r['stored'],diss_increment_N_per_mm=r['diss'],dissipation_N_per_mm=diss,work_N_per_mm=w,energy_error_N_per_mm=w-r['stored']-diss,projected_residual=r['resid'],branch=r['branch']))
        Dold=D; t0=t; x0=x
    return rows

def array(rows,k):return np.array([r[k] for r in rows])

def summary(name,rows):
    a=lambda k:array(rows,k); scale=max(np.max(abs(a('work_N_per_mm'))),np.max(a('stored_N_per_mm')+a('dissipation_N_per_mm')),1e-30)
    ix=np.flatnonzero(a('D')>1e-10)
    return dict(case=name,states=len(rows),max_D=float(a('D').max()),final_D=float(a('D')[-1]),final_dissipation_N_per_mm=float(a('dissipation_N_per_mm')[-1]),max_abs_energy_error_N_per_mm=float(np.max(abs(a('energy_error_N_per_mm')))),max_energy_error_pct=float(100*np.max(abs(a('energy_error_N_per_mm')))/scale),min_D_increment=float(a('delta_D').min()),min_diss_increment_N_per_mm=float(a('diss_increment_N_per_mm').min()),max_projected_residual=float(a('projected_residual').max()),first_damage_Q=float(a('Q_trial')[ix[0]]) if len(ix) else None,max_compression_error_MPa=float(np.max(np.where(a('delta_n_mm')<0,abs(a('tn_MPa')-P['Kn']*a('delta_n_mm')),0))),max_traction_after_full_failure_MPa=float(np.max(np.where(a('D')>=1-1e-12,np.hypot(np.where(a('delta_n_mm')>=0,a('tn_MPa'),0),a('ts_MPa')),0))))

def csvout(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def interpolate(vertices,steps):
    pts=[np.zeros(2)];labels=['start']
    for label,end in vertices:
        end=np.array(end,float); start=pts[-1]; pts.extend(np.linspace(start,end,steps+1)[1:]);labels.extend([label]*steps)
    return np.array(pts),labels

# Two orders share the same final loaded endpoint and then unload to zero.
PATHS={
 'OPEN_THEN_SHEAR':[('open',[.006,0]),('add_shear',[.006,.012]),('unload',[0,0])],
 'SHEAR_THEN_OPEN':[('shear',[0,.012]),('add_opening',[.006,.012]),('unload',[0,0])],
 'COMPRESSION_SHEAR_REOPEN':[('compress',[-.002,0]),('slide',[-.002,.012]),('reopen',[.006,.012]),('unload',[0,0])],
 'MIXED_CYCLE':[('load',[.004,.008]),('unload',[.0005,.001]),('rotate_elastic',[.001,-.001]),('reload',[.004,.008]),('reverse_shear',[.004,-.014]),('unload',[0,0])],
 'SUBCRITICAL_ROTATION':[('open',[.0008,0]),('slide',[0,.0015]),('reverse',[0,-.0015]),('compress',[-.002,0]),('unload',[0,0])],
 'FAILURE_AND_RECLOSURE':[('open',[.005,0]),('mixed_failure',[.015,.030]),('unload',[0,0]),('compress',[-.002,0]),('slide_closed',[-.002,-.004]),('reopen',[.003,0]),('unload',[0,0])],
}

def recovery(ref,out):
    results=[]; curves={}
    for name in REF_NAMES:
        with (ref/(name+'.csv')).open(newline='') as f: old=list(csv.DictReader(f))
        x=np.array([[float(r['delta_n_mm']),float(r['delta_s_mm'])] for r in old]); rows=run_path(x,[r['stage'] for r in old]);curves[name]=rows
        newD=array(rows,'D'); oldD=np.array([float(r['D']) for r in old]);old_t=np.array([[float(r['tn_MPa']),float(r['ts_MPa'])] for r in old]);new_t=np.column_stack([array(rows,'tn_MPa'),array(rows,'ts_MPa')]); sm=summary(name,rows)
        # q and d can be recovered only with a FIXED mode calibration.
        mix=np.array([float(r['delta_s_mm']) for r in old]); Y=.5*(P['Kn']*np.maximum(x[:,0],0)**2+P['Ks']*mix**2); idx=int(np.argmax(Y));beta=.5*P['Ks']*mix[idx]**2/Y[idx] if Y[idx]>0 else 0.; Y0,G,c,_,_=calibration(beta); A=G/Y0
        q=newD/(A-(A-1)*newD); d=q/(1+np.sqrt(np.maximum(0,1-q)))
        old_d=np.array([float(r['d']) for r in old]);old_F=np.array([float(r['fracture_N_per_mm']) for r in old]);
        sm.update(max_D_error=float(np.max(abs(newD-oldD))),max_traction_error_MPa=float(np.max(abs(new_t-old_t))),max_fixed_ray_d_error=float(np.max(abs(d-old_d))),max_dissipation_error_N_per_mm=float(np.max(abs(array(rows,'dissipation_N_per_mm')-old_F))))
        sm['pass']=bool(max(sm['max_D_error'],sm['max_fixed_ray_d_error'],sm['max_dissipation_error_N_per_mm'])<1e-9 and sm['max_traction_error_MPa']<1e-7 and sm['max_energy_error_pct']<1e-6)
        csvout(out/('RECOVERY_'+name+'.csv'),rows);results.append(sm)
    return results,curves

def tangent_test():
    # Fixed previous state: differentiate the complete trial update, not the stored energy alone.
    samples=[('opening_active',[.004,0.0004],.05),('shear_active',[.0005,.008],.05),('mixed_active',[.004,.007],.10),('reverse_active',[.002,-.008],.10),('compression_shear_active',[-.001,.008],.05),('intact',[.0003,.0005],0.),('unloading',[.0005,.001],.65),('failed',[.004,.002],1.),('failed_compressed',[-.002,.002],1.)]
    rows=[]
    for name,x,Dold in samples:
        x=np.array(x);r=state(x,Dold);C=r['C']; err=[]
        for h in [1e-6,1e-7,1e-8]:
            pairs=[(state(x+v,Dold),state(x-v,Dold)) for v in h*np.eye(2)]
            if not all(a['branch']==b['branch']==r['branch'] for a,b in pairs): raise RuntimeError('Tangent test crossed active set')
            fd=np.column_stack([(a['t']-b['t'])/(2*h) for a,b in pairs]); err.append(float(np.linalg.norm(fd-C)/max(np.linalg.norm(C),1.)))
        rows.append(dict(case=name,branch=r['branch'],D_old=Dold,D_new=r['D'],step_1e6_rel_error=err[0],step_1e7_rel_error=err[1],step_1e8_rel_error=err[2],relative_asymmetry=float(np.linalg.norm(C-C.T)/max(np.linalg.norm(C),1.)),pass_check=bool(err[-1]<1e-6)))
    return rows

def figures(out,rec,paths,conv,tang):
    pp=out/'plots';pp.mkdir();a=array
    def save(fig,name):fig.tight_layout();fig.savefig(pp/name,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for n in REF_NAMES[:5]:
        r=rec[n]; ax[0].plot(np.hypot(a(r,'delta_n_mm'),a(r,'delta_s_mm')),a(r,'D'),label=n);ax[1].plot(np.hypot(a(r,'delta_n_mm'),a(r,'delta_s_mm')),a(r,'dissipation_N_per_mm'),label=n)
    ax[0].set(xlabel='Separation norm (mm)',ylabel='Stiffness loss D',title='Proportional recovery');ax[1].set(xlabel='Separation norm (mm)',ylabel='Dissipation (N/mm)',title='BK recovery');ax[0].legend(fontsize=8);ax[1].legend(fontsize=8);save(fig,'01_proportional_recovery.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for n in ('OPEN_THEN_SHEAR','SHEAR_THEN_OPEN','COMPRESSION_SHEAR_REOPEN'):
        r=paths[n];ax[0].plot(a(r,'delta_n_mm'),a(r,'delta_s_mm'),label=n);ax[1].plot(np.linspace(0,1,len(r)),a(r,'D'),label=n)
    ax[0].set(xlabel='Normal jump (mm)',ylabel='Shear jump (mm)',title='Nonproportional paths');ax[1].set(xlabel='Normalized path progress',ylabel='Stiffness loss D',title='Irreversible history');ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save(fig,'02_path_dependence.png')
    fig,ax=plt.subplots(2,2,figsize=(11,7))
    for j,n in enumerate(('MIXED_CYCLE','FAILURE_AND_RECLOSURE')):
        r=paths[n];ax[0,j].plot(a(r,'step'),a(r,'tn_MPa'),label='Normal');ax[0,j].plot(a(r,'step'),a(r,'ts_MPa'),label='Shear');ax[1,j].plot(a(r,'step'),a(r,'D'),label='D');ax[1,j].plot(a(r,'step'),a(r,'beta'),label='Instantaneous beta',alpha=.7);ax[0,j].set(title=n,ylabel='Traction (MPa)');ax[1,j].set(xlabel='Increment',ylabel='Dimensionless');ax[0,j].legend();ax[1,j].legend()
    save(fig,'03_cycles_and_compression.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for n in ('OPEN_THEN_SHEAR','SHEAR_THEN_OPEN','COMPRESSION_SHEAR_REOPEN','MIXED_CYCLE','FAILURE_AND_RECLOSURE'):
        r=paths[n];ax[0].plot(np.linspace(0,1,len(r)),a(r,'dissipation_N_per_mm'),label=n); z=[x for x in conv if x['case']==n];ax[1].loglog([x['steps_per_segment'] for x in z],[max(x['max_energy_error_pct'],1e-15) for x in z],'-o',label=n)
    ax[0].set(xlabel='Normalized path progress',ylabel='Dissipation (N/mm)',title='Nonnegative dissipation');ax[1].set(xlabel='Steps per segment',ylabel='Maximum energy imbalance (%)',title='Time discretization');ax[0].legend(fontsize=6);ax[1].legend(fontsize=6);save(fig,'04_energy_convergence.png')
    fig,ax=plt.subplots(figsize=(10,4));h=[1e-6,1e-7,1e-8]
    for row in tang:ax.loglog(h,[max(row[k],1e-16) for k in ('step_1e6_rel_error','step_1e7_rel_error','step_1e8_rel_error')],'-o',label=row['case'])
    ax.axhline(1e-6,ls='--',color='gray',label='Fine-step target');ax.set(xlabel='Finite difference step (mm)',ylabel='Relative tangent error',title='Fixed-history algorithmic tangent');ax.legend(fontsize=7,ncol=2);save(fig,'05_tangent_verification.png')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--reference',default='Results/PF_CZM_03A_mixed_mode/demo01');ap.add_argument('--steps',type=int,default=240);ap.add_argument('--out',default='Results/PF_CZM_03C_history/demo01');args=ap.parse_args()
    if args.steps<120:raise ValueError('Use at least 120 steps per segment')
    ref=Path(args.reference); missing=[n for n in REF_NAMES if not (ref/(n+'.csv')).is_file()]
    if missing:raise FileNotFoundError('Missing Step03A CSV files in '+str(ref)+': '+', '.join(missing))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Choose a new empty output folder: '+str(out))
    rec,curves=recovery(ref,out);csvout(out/'proportional_recovery.csv',rec)
    conv=[];pathdata={};final=[]
    for name,vertices in PATHS.items():
        per=[]
        for steps in [args.steps,2*args.steps,4*args.steps]:
            points,labels=interpolate(vertices,steps);rows=run_path(points,labels);sm=summary(name,rows);sm['steps_per_segment']=steps;per.append(sm);conv.append(sm)
        pathdata[name]=rows;csvout(out/(name+'.csv'),rows);sm=dict(per[-1]);sm['dissipation_refinement_pct']=100*abs(per[-2]['final_dissipation_N_per_mm']-sm['final_dissipation_N_per_mm'])/max(sm['final_dissipation_N_per_mm'],1e-12);sm['final_D_refinement_abs']=abs(per[-2]['final_D']-sm['final_D']);sm['pass']=bool(sm['min_D_increment']>=-1e-12 and sm['min_diss_increment_N_per_mm']>=-1e-12 and sm['max_projected_residual']<1e-10 and sm['max_energy_error_pct']<.5 and sm['dissipation_refinement_pct']<.5 and sm['final_D_refinement_abs']<.005 and sm['max_compression_error_MPa']<1e-10 and sm['max_traction_after_full_failure_MPa']<1e-10)
        if name=='SUBCRITICAL_ROTATION':sm['pass']=sm['pass'] and sm['max_D']==0
        if name=='FAILURE_AND_RECLOSURE':sm['pass']=sm['pass'] and sm['final_D']==1
        if name=='MIXED_CYCLE':sm['max_unload_rotate_reload_damage_increment']=float(max(r['delta_D'] for r in rows if r['stage'] in ('unload','rotate_elastic','reload')));sm['pass']=sm['pass'] and sm['max_unload_rotate_reload_damage_increment']<1e-12
        final.append(sm);print(name,'PASS' if sm['pass'] else 'FAIL',f"D={sm['final_D']:.6f} diss={sm['final_dissipation_N_per_mm']:.8f} energy_error={sm['max_energy_error_pct']:.5g}%",flush=True)
    csvout(out/'convergence.csv',conv);tang=tangent_test();csvout(out/'tangent_checks.csv',tang)
    report=dict(stage='03C',scope=__doc__,parameters=P,steps_per_segment=[args.steps,2*args.steps,4*args.steps],proportional_recovery=rec,nonproportional_cases=final,tangent_checks=tang,all_pass=all(r['pass'] for r in rec+final) and all(r['pass_check'] for r in tang));(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));figures(out,curves,pathdata,conv,tang)
    print('03A recovery:',sum(r['pass'] for r in rec),'/',len(rec));print('03C ALL CHECKS:', 'PASS' if report['all_pass'] else 'FAIL');print('Outputs:',out.resolve());
    if not report['all_pass']:raise SystemExit(2)
if __name__=='__main__':main()
