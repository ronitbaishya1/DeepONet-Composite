#!/usr/bin/env python3
"""Compare ODB exports to proportional law and matched NC Python FE. Nonproportional differences are diagnostic, not automatic failures."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_03C_history as H

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def read(z,name):
    return np.genfromtxt(io.BytesIO(z.read(name)),delimiter=',',names=True,dtype=float,encoding='utf8')
def stack(r,*keys):return np.column_stack([r[k] for k in keys])
def work(L,F):return np.r_[0,np.cumsum(np.sum(.5*(F[1:]+F[:-1])*np.diff(L,axis=0),axis=1))]
def dissipation(n,s,D,weights):
    Y=.5*(24000*np.maximum(n,0)**2+18000*s*s);return np.r_[0,np.cumsum((.5*(Y[1:]+Y[:-1])*np.diff(D,axis=0))@weights)]
def risk(n,s):return (24000*np.maximum(n,0)/40)**2+(18000*s/60)**2

def align(a,src,dst):
    a=np.asarray(a);return np.stack([np.interp(dst,src,b) for b in a.reshape(len(src),-1).T],axis=1).reshape((len(dst),)+a.shape[1:])
def progress_ref(load,vertices,counts):
    ret=[0.]
    for j,k in enumerate(counts):ret.extend(j+np.arange(1,k+1)/k)
    assert len(ret)==len(load);return np.array(ret)

def compare(bundles,ref,old,out):
    out.mkdir(parents=True,exist_ok=True);pp=out/'plots';pp.mkdir(exist_ok=True);rows={};records={};plan=None
    for path in bundles:
        with zipfile.ZipFile(path) as z:
            p=json.loads(z.read('plan.json'));assert plan is None or plan==p,'Export plans differ';plan=p
            for job,j in p['jobs'].items():
                if job+'_history.csv' not in z.namelist():continue
                h=read(z,job+'_history.csv');a=read(z,job+'_ip.csv');ni=2*len(j['coh']);assert len(a)==len(h)*ni
                assert np.allclose(a['segment'].reshape(-1,ni),h['segment'][:,None]) and np.allclose(a['time'].reshape(-1,ni),h['time'][:,None]);assert np.all(a['element'].reshape(-1,ni)==np.repeat(j['coh'],2)) and np.all(a['ip'].reshape(-1,ni)==np.tile([1,2],len(j['coh'])))
                L=stack(h,'load0','load1');F=stack(h,'force0','force1');D=a['D'].reshape(-1,ni);n=a['normal'].reshape(-1,ni);s=a['shear'].reshape(-1,ni);x=a['x'][:ni];t=h['segment']-1+h['time'];assert np.all(np.diff(t)>0);peak=np.where(np.isclose(t,len(j['vertices'])-1))[0][-1] if len(j['vertices'])>1 else len(t)-1
                weights=np.repeat(np.diff(j['x'][j.get('ia',0):])/2,2);diss=dissipation(n,s,D,weights);r=dict(damage_dissipation_from_fields=float(diss[peak]),traction_check_MPa=float(h['traction_check_MPa'].max()),bc_error_mm=float(h['bc_error'].max()),min_D_increment=float(np.diff(D,axis=0).min()),max_D=float(D.max()),peak_force=F[peak].tolist(),peak_work=float(work(L,F)[peak]),peak_load=L[peak].tolist())
                assert np.isfinite(np.c_[L,F,D,n,s]).all() and D.min()>=-1e-7 and D.max()<=1+1e-7
                base=r['bc_error_mm']<1e-7 and r['min_D_increment']>=-1e-7 and r['traction_check_MPa']<.02
                if j['kind']=='single':
                    rr=H.run_path(L,['path']*len(L));T=np.array([[q['tn_MPa'],q['ts_MPa']] for q in rr]);d=np.array([q['D'] for q in rr]);r.update(traction_max_error_MPa=float(abs(F-T).max()),D_max_error=float(abs(D-d[:,None]).max()),abaqus_dissipation_N_per_mm=float(work(L,F)[peak]-.5*F[peak]@L[peak]),python_dissipation_N_per_mm=rr[peak]['dissipation_N_per_mm'],uniformity=float(np.max(np.ptp(D,axis=1))))
                    if job in ('PF03F_II','PF03F_MIX'):
                        G=.8 if job=='PF03F_II' else .3+.5*.5**1.6;r['target_Gc']=G;r['Gc_rel_error']=abs(r['abaqus_dissipation_N_per_mm']-G)/G;r['peak_traction']=float(np.linalg.norm(F,axis=1).max());r['onset_Q_at_segment1_end']=float(risk(*L[np.argmin(abs(t-1))]));r['gate']=bool(base and r['traction_max_error_MPa']<.2 and r['Gc_rel_error']<.01 and r['D_max_error']<.005 and r['uniformity']<1e-6 and abs(r['onset_Q_at_segment1_end']-1)<1e-5)
                    else:r['gate']=None;r['basic_checks_pass']=bool(base and r['uniformity']<1e-6)
                    records[job]=(t,L,F,D,n,s,x,peak,T,d,None)
                elif job=='PF03F_ELASTIC':
                    with np.load(ref/'elastic.npz') as q:
                        assert np.allclose(q['qp'],x,atol=1e-12,rtol=0);assert np.allclose(q['load'],L[-1],atol=1e-7,rtol=0);Fref=q['force'];nr=q['normal'];sr=q['shear'];r.update(force_relative_error=rel(F[-1],Fref),normal_relative_error=rel(n[-1],nr),shear_relative_error=rel(s[-1],sr),Q_relative_error=rel(risk(n[-1],s[-1]),risk(nr,sr)));r['gate']=bool(base and r['force_relative_error']<.01 and max(r['normal_relative_error'],r['shear_relative_error'],r['Q_relative_error'])<.03);records[job]=(t,L,F,D,n,s,x,peak,t[:,None]*Fref,None,(nr,sr))
                else:
                    with np.load(ref/job/'fields.npz') as q:
                        assert np.allclose(q['qp'],x,atol=1e-12,rtol=0);tr=progress_ref(q['load'],j['vertices'],j['counts']);assert np.allclose(L,align(q['load'],tr,t),atol=1e-7,rtol=0);fr=align(q['force'],tr,t);dr=align(q['loss'],tr,t);nr=align(q['normal'],tr,t);sr=align(q['shear'],tr,t);r.update(force_relative_l2=rel(F,fr),peak_D_abs_difference=float(abs(D[peak].max()-dr[peak].max())),peak_D_relative_l2=rel(D[peak],dr[peak]),peak_normal_relative_l2=rel(n[peak],nr[peak]),peak_shear_relative_l2=rel(s[peak],sr[peak]),peak_work_relative_difference=float(abs(work(L,F)[peak]-work(L,fr)[peak])/max(abs(work(L,fr)[peak]),1e-30)),hotspot_mm=float(x[D[peak].argmax()]),python_hotspot_mm=float(x[dr[peak].argmax()]));r['python_dissipation_Nmm']=float(np.interp(t[peak],tr,q['dissipation']));r['global_agreement_pass']=bool(base and r['force_relative_l2']<.01);r['local_agreement_screen']=bool(r['peak_D_abs_difference']<.02 and r['peak_D_relative_l2']<.10);r['gate']=None;r['basic_checks_pass']=bool(base);records[job]=(t,L,F,D,n,s,x,peak,fr,dr,(nr[peak],sr[peak]))
                    case={'PF03F_BEND':'PF_MIX','PF03F_BEND_OPEN':'PF_OPEN_FIRST','PF03F_BEND_SHEAR':'PF_SHEAR_FIRST'}[job]
                    with np.load(old/case/'fields.npz') as q:
                        k=int(q['peak']);assert np.allclose(q['load'][k],L[peak],atol=1e-7,rtol=0);r['PF_max_D']=float(q['loss'][k].max());r['PF_peak_force']=q['force'][k].tolist();r['PF_dissipation_Nmm']=float(q['dissipation'][k]);r['PF_gradient_energy_Nmm']=float(q['gradient'][k])
                rows[job]=r
    assert plan is not None
    def save(fig,name):fig.tight_layout();fig.savefig(pp/name,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for job in ('PF03F_II','PF03F_MIX'):
        if job not in records:continue
        t,L,F,D,n,s,x,k,T,d,_=records[job];a=np.linalg.norm(L,axis=1);ray=L[k]/a[k];ax[0].plot(a,F@ray,label=job+' Abaqus');ax[0].plot(a,T@ray,'--',label=job+' Python');ax[1].plot(t,D.max(axis=1),label=job+' Abaqus');ax[1].plot(t,d,'--',label=job+' Python')
    for a,l in zip(ax,[('Separation norm (mm)','Ray traction (MPa)'),('Segment progress','Max D')]):a.set(xlabel=l[0],ylabel=l[1]);a.legend(fontsize=7)
    save(fig,'01_proportional_law.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for job in ('PF03F_OPEN_FIRST','PF03F_SHEAR_FIRST'):
        if job not in records:continue
        t,L,F,D,n,s,x,k,T,d,_=records[job];ax[0].plot(t,D.max(axis=1),label=job+' Abaqus');ax[0].plot(t,d,'--',label=job+' Python');ax[1].plot(t,work(L,F)-.5*np.sum(L*F,axis=1),label=job+' Abaqus');ax[1].plot(t,work(L,T)-.5*np.sum(L*T,axis=1),'--',label=job+' Python')
    for a,y in zip(ax,['Max D','Dissipated work (N/mm)']):a.set(xlabel='Segment progress',ylabel=y);a.legend(fontsize=7)
    save(fig,'02_loading_order.png')
    if 'PF03F_ELASTIC' in records:
        t,L,F,D,n,s,x,k,fr,dr,(nr,sr)=records['PF03F_ELASTIC'];fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(x,n[-1],label='Abaqus normal');ax[0].plot(x,nr,'--',label='Python NC normal');ax[0].plot(x,s[-1],label='Abaqus shear');ax[0].plot(x,sr,'--',label='Python NC shear');ax[1].plot(x,risk(n[-1],s[-1]),label='Abaqus');ax[1].plot(x,risk(nr,sr),'--',label='Python NC');
        for a,y in zip(ax,['Jump (mm)','Trial Q']):a.set(xlabel='Interface x (mm)',ylabel=y,xlim=(4,4.5));a.legend(fontsize=7)
        save(fig,'03_elastic_fields.png')
    if any(n.startswith('PF03F_BEND') for n in records):
        fig,ax=plt.subplots(1,2,figsize=(11,4));fig2,bx=plt.subplots(1,2,figsize=(11,4))
        for job in ('PF03F_BEND','PF03F_BEND_OPEN','PF03F_BEND_SHEAR'):
            if job not in records:continue
            t,L,F,D,n,s,x,k,fr,dr,_=records[job]
            for c,a in enumerate(ax):a.plot(t,F[:,c],label=job+' Abaqus');a.plot(t,fr[:,c],'--',label=job+' NC')
            bx[0].plot(x,D[k],label=job+' Abaqus');bx[0].plot(x,dr[k],'--',label=job+' NC');bx[1].plot(t,D.max(axis=1),label=job+' Abaqus');bx[1].plot(t,dr.max(axis=1),'--',label=job+' NC')
            if job=='PF03F_BEND':
                with np.load(old/'PF_MIX/fields.npz') as q:bx[0].plot(q['qp'],q['loss'][int(q['peak'])],':',label='PF-CZM (03E2 Gauss)')
        for i,a in enumerate(ax):a.set(xlabel='Segment progress',ylabel=['Opening reaction (N)','Bending reaction (N)'][i]);a.legend(fontsize=6)
        bx[0].set(xlabel='Interface x (mm)',ylabel='Peak D',xlim=(4,4.25));bx[1].set(xlabel='Segment progress',ylabel='Maximum D');
        for a in bx:a.legend(fontsize=6)
        save(fig,'04_bending_reactions.png');save(fig2,'05_bending_damage.png')
    if any(n.startswith('PF03F_BEND') for n in records):
        fig,ax=plt.subplots(figsize=(8,4)); names=[n for n in rows if n.startswith('PF03F_BEND')];xx=np.arange(len(names));ax.bar(xx-.25,[rows[n]['damage_dissipation_from_fields'] for n in names],.25,label='Abaqus (field integration)');ax.bar(xx,[rows[n]['python_dissipation_Nmm'] for n in names],.25,label='Python NC');ax.bar(xx+.25,[rows[n]['PF_dissipation_Nmm'] for n in names],.25,label='PF-CZM (03E2)');ax.set(xticks=xx,xticklabels=[n.replace('PF03F_','') for n in names],ylabel='Dissipated energy (N mm)');ax.legend(fontsize=8);save(fig,'06_dissipation.png')
    required=['PF03F_II','PF03F_MIX','PF03F_ELASTIC'];summary=dict(cases=rows,missing_jobs=sorted(set(plan['jobs'])-set(rows)),strict_gate_pass=all(rows.get(n,{}).get('gate') is True for n in required),all_jobs_present=set(rows)==set(plan['jobs']),scope='Changing-mode results are comparisons between constitutive laws; spatial PF-CZM is not independently validated by built-in Abaqus CZM.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--bundle',nargs='+',required=True);a.add_argument('--reference',required=True);a.add_argument('--old',default='Results/PF_CZM_03E2_mixed_bending/demo01');a.add_argument('--out',required=True);p=a.parse_args();compare([Path(x) for x in p.bundle],Path(p.reference),Path(p.old),Path(p.out))
