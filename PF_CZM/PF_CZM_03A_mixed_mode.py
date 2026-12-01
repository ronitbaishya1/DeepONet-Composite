#!/usr/bin/env python3
"""03A: local limit of the interface PF-CZM, fixed proportional mode mix.
Units N, mm, MPa. No spatial gradient, no FE, no Abaqus; no general
nonproportional constitutive update. Compression penalty is frictionless.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=dict(Kn=24000., Ks=18000., tn0=40., ts0=60., GIc=.30, GIIc=.80, eta=1.6)

def alpha(d): return d*(2-d)
def phase_from_q(q): return q/(1+np.sqrt(np.maximum(0.,1-q)))
def degradation(q,A): return (1-q)/(1+(A-1)*q)
def bk(beta,p): return p['GIc']+(p['GIIc']-p['GIc'])*beta**p['eta']

def ray_calibration(direction,p=P):
    """Fixed unit separation ray v; s is nonnegative amplitude in mm."""
    v=np.asarray(direction,float)
    if v.shape!=(2,) or not np.isfinite(v).all() or np.linalg.norm(v)==0: raise ValueError('Invalid ray')
    v=v/np.linalg.norm(v); vn,vs=v
    kn,ks=p['Kn'],p['Ks']
    if min(kn,ks,p['tn0'],p['ts0'],p['GIc'],p['GIIc'],p['eta'])<=0: raise ValueError('Positive parameters required')
    k=kn*max(vn,0.)**2+ks*vs**2
    kc=kn*min(vn,0.)**2
    if k==0: return dict(v=v,k=0.,kc=kc,beta=None,Gc=None,s0=None,sf=None,A=None)
    beta=ks*vs**2/k
    s0=1/np.sqrt((kn*max(vn,0.)/p['tn0'])**2+(ks*vs/p['ts0'])**2)
    Gc=bk(beta,p); A=2*Gc/(k*s0**2); sf=A*s0
    if A<=1: raise ValueError('Fracture energy must exceed elastic energy at initiation')
    return dict(v=v,k=k,kc=kc,beta=beta,Gc=Gc,s0=s0,sf=sf,A=A)

def energy_q(q,s,c):
    if c['k']==0: return .5*c['kc']*s*s
    return .5*c['k']*s*s*degradation(q,c['A'])+.5*c['kc']*s*s+c['Gc']*q

def normalized_gradient(q,s,c):
    if c['k']==0: return 0.
    # Divide energy derivative by Gc. Convex in q for A>1.
    return 1-(s/c['s0'])**2/(1+(c['A']-1)*q)**2

def solve_q(s,q_old,c):
    """Bound-constrained energy minimization via derivative root, not CZM formula."""
    if c['k']==0: return q_old
    if normalized_gradient(q_old,s,c)>=0: return q_old
    if normalized_gradient(1.,s,c)<=0: return 1.
    return brentq(lambda q: normalized_gradient(q,s,c),q_old,1.,xtol=1e-14)

def stored_energy(delta,q,c,p=P):
    n,t=delta;g=1. if c['A'] is None else degradation(q,c['A'])
    return .5*g*(p['Kn']*max(n,0.)**2+p['Ks']*t*t)+.5*p['Kn']*min(n,0.)**2

def traction(delta,q,c,p=P):
    """Partial derivative of stored energy at fixed q AND fixed ray calibration."""
    n,t=delta;g=1. if c['A'] is None else degradation(q,c['A'])
    return np.array([p['Kn']*(g*max(n,0.)+min(n,0.)),g*p['Ks']*t])

def local_update(delta,q_old,c,p=P):
    """Only valid on the calibrated nonnegative ray. Reject arbitrary mode changes."""
    delta=np.asarray(delta,float)
    if delta.shape!=(2,) or not np.isfinite(delta).all(): raise ValueError('Invalid separation')
    s=float(delta@c['v'])
    if s< -1e-12 or np.linalg.norm(delta-s*c['v'])>1e-10*max(1.,np.linalg.norm(delta)):
        raise ValueError('03A only supports fixed proportional loading/unloading rays')
    if not 0<=q_old<=1: raise ValueError('Invalid old damage')
    q=solve_q(max(s,0.),q_old,c)
    return q,traction(delta,q,c,p)

def czm_reference(smax,c):
    """Independent conventional bilinear stiffness-loss expression."""
    if c['k']==0 or smax<=c['s0']: return 0.
    if smax>=c['sf']: return 1.
    return c['sf']*(smax-c['s0'])/(smax*(c['sf']-c['s0']))

def energy_ray(beta,sign=1):
    return [np.sqrt((1-beta)/P['Kn']),sign*np.sqrt(beta/P['Ks'])]

def load_path(c,steps,cyclic):
    if c['k']==0:
        peak=P['tn0']/P['Kn']*2
        return np.r_[np.linspace(0,peak,steps+1),np.linspace(peak,0,steps//2+1)[1:]], ['load']*(steps+1)+['unload']*(steps//2)
    s0,sf=c['s0'],c['sf']; peak=.5*(s0+sf)
    if not cyclic:
        segments=[('elastic',0,s0,steps//4),('soften',s0,sf,steps),('separated',sf,1.1*sf,steps//10)]
    else:
        segments=[('elastic',0,s0,steps//4),('soften',s0,peak,steps//2),('unload',peak,.2*peak,steps//2),('reload',.2*peak,peak,steps//2),('soften_again',peak,sf,steps//2),('separated',sf,1.1*sf,steps//10),('final_unload',1.1*sf,0,steps//2)]
    ss=[0.]; labels=['start']
    for label,a,b,n in segments:
        points=np.linspace(a,b,max(1,n)+1)[1:]
        if label=='soften' and a==s0 and a*1.001<points[0]: points=np.r_[a*1.001,points]
        ss.extend(points);labels.extend([label]*len(points))
    return np.array(ss),labels

def run_case(name,c,steps,cyclic=False,p=P):
    ss,labels=load_path(c,steps,cyclic);qold=smax=0.;last_delta=np.zeros(2);last_t=np.zeros(2);work=np.zeros(2);rows=[]
    for i,(s,stage) in enumerate(zip(ss,labels)):
        delta=s*c['v']; q,t=local_update(delta,qold,c,p);smax=max(smax,s)
        D=0. if c['A'] is None else 1-degradation(q,c['A']);Dref=czm_reference(smax,c)
        n,slip=delta;ref=np.array([p['Kn']*((1-Dref)*max(n,0.)+min(n,0.)),p['Ks']*(1-Dref)*slip])
        d=phase_from_q(q);Y=stored_energy(delta,q,c,p);F=0. if c['Gc'] is None else c['Gc']*q
        work+=.5*(t+last_t)*(delta-last_delta)
        # Stored compressive penalty energy is reversible and excluded from fracture work.
        active_work=float(work.sum()-.5*p['Kn']*min(n,0.)**2)
        pg=abs(q-np.clip(q-normalized_gradient(q,s,c),qold,1))
        Q=(p['Kn']*max(n,0)/p['tn0'])**2+(p['Ks']*slip/p['ts0'])**2
        # Verify partial derivative at frozen q and calibration using independent finite difference.
        eps=1e-8
        fd=np.array([(stored_energy(delta+e,q,c,p)-stored_energy(delta-e,q,c,p))/(2*eps) for e in eps*np.eye(2)])
        # At zero normal opening the energy is C1 but has a curvature jump.
        # Second-order one-sided difference avoids the central O(h) error.
        if abs(n)<eps:
            e=np.array([eps,0.]);fd[0]=(-3*Y+4*stored_energy(delta+e,q,c,p)-stored_energy(delta+2*e,q,c,p))/(2*eps)
        rows.append(dict(step=i,stage=stage,s_mm=float(s),delta_n_mm=float(n),delta_s_mm=float(slip),Q_trial=float(Q),q=float(q),d=float(d),D=float(D),D_CZM=float(Dref),tn_MPa=float(t[0]),ts_MPa=float(t[1]),tn_CZM_MPa=float(ref[0]),ts_CZM_MPa=float(ref[1]),active_ray_traction_MPa=float(t@c['v']-c['kc']*s),stored_N_per_mm=float(Y),fracture_N_per_mm=float(F),work_N_per_mm=float(work.sum()),active_work_N_per_mm=active_work,normal_work_N_per_mm=float(work[0]),shear_work_N_per_mm=float(work[1]),energy_error_N_per_mm=float(work.sum()-Y-F),projected_q_residual=float(pg),traction_fd_error_MPa=float(np.max(abs(t-fd))),traction_CZM_error_MPa=float(np.max(abs(t-ref))),damage_increment=float(q-qold),alpha_recovery_error=float(abs(alpha(d)-q))))
        qold=q;last_t=t;last_delta=delta
    a=lambda key:np.array([r[key] for r in rows])
    ix=np.flatnonzero(a('q')>1e-10); first=int(ix[0]) if len(ix) else None
    target=c['Gc']; complete=np.flatnonzero(a('q')>=1-1e-12); end=int(complete[0]) if len(complete) else None
    # Pure compression has no dissipated energy; otherwise active work at complete separation is Gc.
    area=float(a('active_work_N_per_mm')[end]) if end is not None else None
    mode_work_ratio=float(a('shear_work_N_per_mm')[end]/area) if end is not None else None
    sm=dict(case=name,beta=c['beta'],v_n=float(c['v'][0]),v_s=float(c['v'][1]),s0_mm=c['s0'],sf_mm=c['sf'],Gc_N_per_mm=target,A=c['A'],first_damage_s_mm=None if first is None else float(ss[first]),Q_at_first_damage=None if first is None else float(a('Q_trial')[first]),first_damage_brackets_Q1=bool(first is not None and a('Q_trial')[first-1]<=1+1e-10 and a('Q_trial')[first]>=1-1e-10),active_work_at_failure_N_per_mm=area,work_shear_fraction_at_failure=mode_work_ratio,area_error_pct=None if area is None else float(100*abs(area/target-1)),max_traction_CZM_error_MPa=float(a('traction_CZM_error_MPa').max()),max_stiffness_loss_error=float(np.max(abs(a('D')-a('D_CZM')))),max_traction_fd_error_MPa=float(a('traction_fd_error_MPa').max()),max_projected_q_residual=float(a('projected_q_residual').max()),max_energy_error_N_per_mm=float(np.max(abs(a('energy_error_N_per_mm')))),min_damage_increment=float(a('damage_increment').min()),max_q=float(a('q').max()),max_d=float(a('d').max()),max_alpha_recovery_error=float(a('alpha_recovery_error').max()),max_compression_traction_error_MPa=float(np.max(np.where(a('delta_n_mm')<0,abs(a('tn_MPa')-p['Kn']*a('delta_n_mm')),0))),max_damage_during_unload_increment=float(np.max(np.abs(a('damage_increment')[np.array([('unload' in x or x=='reload') for x in labels])]),initial=0)))
    gates=dict(traction=sm['max_traction_CZM_error_MPa']<1e-8,stiffness_loss=sm['max_stiffness_loss_error']<1e-10,derivative=sm['max_traction_fd_error_MPa']<1e-5,kkt=sm['max_projected_q_residual']<1e-10,energy=sm['max_energy_error_N_per_mm']<1e-9,irreversible=sm['min_damage_increment']>=-1e-12,bounds=0<=sm['max_q']<=1 and 0<=sm['max_d']<=1,alpha=sm['max_alpha_recovery_error']<1e-12,compression=sm['max_compression_traction_error_MPa']<1e-10,unloading=sm['max_damage_during_unload_increment']<1e-12)
    if target is None: gates['pure_compression_no_damage']=sm['max_q']==0
    else: gates.update(onset=bool(sm['first_damage_brackets_Q1']),fracture_energy=area is not None and sm['area_error_pct']<1e-6,mode_partition=mode_work_ratio is not None and abs(mode_work_ratio-c['beta'])<1e-9,full_separation=abs(sm['max_q']-1)<1e-12)
    sm['gates']={k:bool(v) for k,v in gates.items()};sm['pass']=all(gates.values())
    return rows,sm

def csvout(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plots(out,data,summary):
    pp=out/'plots';pp.mkdir()
    def v(name,key):return np.array([r[key] for r in data[name]])
    def save(fig,name):fig.tight_layout();fig.savefig(pp/name,dpi=170);plt.close(fig)
    names=['MODE_I','BETA25','BETA50','BETA75','MODE_II']
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ang=np.linspace(0,np.pi/2,300);ax[0].plot(P['tn0']*np.cos(ang),P['ts0']*np.sin(ang),label='Q = 1')
    for name in names:
        sm=summary[name];s0=sm['s0_mm'];vn,vs=sm['v_n'],sm['v_s'];ax[0].scatter(P['Kn']*vn*s0,P['Ks']*vs*s0,label=name)
        ax[1].plot(v(name,'s_mm'),v(name,'active_ray_traction_MPa'),label=name)
    ax[0].set(xlabel='Normal trial traction (MPa)',ylabel='Shear trial traction (MPa)',title='Mixed-mode initiation envelope');ax[1].set(xlabel='Separation amplitude (mm)',ylabel='Active work-conjugate traction (MPa)',title='Proportional traction–separation');ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save(fig,'01_initiation_and_traction.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));b=np.linspace(0,1,300);ax[0].plot(b,bk(b,P),label='BK target');ax[0].scatter([summary[n]['beta'] for n in names],[summary[n]['active_work_at_failure_N_per_mm'] for n in names],marker='x',label='Integrated work');ax[0].set(xlabel='Shear energy fraction beta',ylabel='Fracture energy (N/mm)',title='BK energy calibration');ax[0].legend()
    for n in names:ax[1].plot(v(n,'s_mm')/summary[n]['sf_mm'],v(n,'d'),label=n)
    ax[1].set(xlabel='Separation / failure separation',ylabel='Phase variable d',title='Damage evolution');ax[1].legend(fontsize=7);save(fig,'02_BK_energy_and_damage.png')
    name='BETA50_CYCLE';fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot(v(name,'s_mm'),v(name,'tn_MPa'),label='Normal');ax[0].plot(v(name,'s_mm'),v(name,'ts_MPa'),label='Shear');ax[0].set(xlabel='Separation (mm)',ylabel='Traction (MPa)',title='Load–unload–reload');ax[0].legend();ax[1].plot(v(name,'step'),v(name,'d'),label='Phase d');ax[1].plot(v(name,'step'),v(name,'D'),label='Stiffness loss D');ax[1].plot(v(name,'step'),v(name,'q'),label='q = alpha(d)');ax[1].set(xlabel='Increment',ylabel='State',title='Irreversible damage');ax[1].legend();save(fig,'03_unloading_reloading.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for n in ['COMPRESSION','COMPRESSION_SHEAR','MODE_II_NEG']:
        ax[0].plot(v(n,'s_mm'),v(n,'tn_MPa'),label=n+' normal');ax[0].plot(v(n,'s_mm'),v(n,'ts_MPa'),'--',label=n+' shear');ax[1].plot(v(n,'s_mm'),v(n,'D'),label=n)
    ax[0].set(xlabel='Separation amplitude (mm)',ylabel='Traction (MPa)',title='Compression and reverse shear');ax[0].legend(fontsize=7);ax[1].set(xlabel='Separation amplitude (mm)',ylabel='Stiffness loss D',title='Compression does not drive damage');ax[1].legend(fontsize=7);save(fig,'04_compression_and_shear.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for n in names+['BETA50_CYCLE','COMPRESSION_SHEAR']:
        ax[0].plot(v(n,'step'),v(n,'energy_error_N_per_mm'),label=n);ax[1].plot(v(n,'step'),v(n,'traction_CZM_error_MPa'),label=n)
    ax[0].set(xlabel='Increment',ylabel='Work - stored - fracture (N/mm)',title='Energy balance');ax[1].set(xlabel='Increment',ylabel='Maximum component error (MPa)',title='Local PF vs conventional CZM');ax[1].legend(fontsize=7);save(fig,'05_numerical_checks.png')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',default='Results/PF_CZM_03A_mixed_mode/demo01');ap.add_argument('--steps',type=int,default=240);a=ap.parse_args()
    if a.steps<40:raise ValueError('Use >=40 increments')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Choose new empty output folder: '+str(out))
    configs=[('MODE_I',[1,0],False),('BETA25',energy_ray(.25),False),('BETA50',energy_ray(.5),False),('BETA75',energy_ray(.75),False),('MODE_II',[0,1],False),('MODE_II_NEG',[0,-1],False),('BETA50_CYCLE',energy_ray(.5),True),('COMPRESSION',[-1,0],False),('COMPRESSION_SHEAR',[-.6,.8],True)]
    data={};summary={}
    for name,direction,cyclic in configs:
        c=ray_calibration(direction);rows,sm=run_case(name,c,a.steps,cyclic);data[name]=rows;summary[name]=sm;csvout(out/(name+'.csv'),rows)
        print(name,'PASS' if sm['pass'] else 'FAIL','beta=',sm['beta'],'Gc=',sm['Gc_N_per_mm'],'work=',sm['active_work_at_failure_N_per_mm'],flush=True)
    # Mode-I exact recovery against the previous Step01 local-limit formula.
    c=ray_calibration([1,0]);s=np.linspace(0,1.1*c['sf'],1001);oldq=np.clip((s/(P['tn0']/P['Kn'])-1)/(2*P['GIc']*P['Kn']/P['tn0']**2-1),0,1)
    q=np.array([solve_q(x,0,c) for x in s]);recovery=float(np.max(abs(oldq-q)))
    rejected=False
    try:local_update([.001,.001],0,c)
    except ValueError:rejected=True
    all_pass=all(x['pass'] for x in summary.values()) and recovery<1e-12 and rejected
    report=dict(stage='03A',scope='Synthetic fixed proportional rays; local limit only; no spatial regularization or FE, no Abaqus comparison, no nonproportional update; compressive penalty frictionless.',parameters=P,steps=a.steps,mode_I_previous_q_max_error=recovery,off_ray_rejected=rejected,all_pass=all_pass,cases=list(summary.values()))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));csvout(out/'summary.csv',[{k:v for k,v in sm.items() if k!='gates'} for sm in summary.values()]);plots(out,data,summary)
    print('03A ALL CHECKS:', 'PASS' if all_pass else 'FAIL');print('Outputs:',out.resolve())
    if not all_pass:raise SystemExit(2)
if __name__=='__main__':main()
