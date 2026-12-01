#!/usr/bin/env python3
"""Convergence of the unchanged Step 01 interface damage model."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_01_DCB as base

PEAK=0.12204795593345547
GROUPS={
 'mesh':[(k,h,.25,120) for k in ('phase','local') for h in (.125,.0625,.03125)],
 'length':[('phase',.0625,e,120) for e in (.125,.25,.5)],
 'increments':[('phase',.0625,.25,n) for n in (60,120,240)]}

def key(k,h,e,n):return f'{k}_h{h:g}_ell{e:g}_n{n}'

def solve(out,spec,peak,cache,sha):
    kind,h,ell,n=spec;name=key(*spec);folder=out/'cases'/name
    p=dict(base.P,ell=ell);ident=dict(kind=kind,h_mm=h,ell_mm=ell,steps=n,peak_mm=peak,parameters=p,solver_sha256=sha)
    if folder.exists():
        if not (folder/'summary.json').is_file():raise RuntimeError(f'Incomplete case {folder}; move it aside before retrying.')
        s=json.loads((folder/'summary.json').read_text())
        if s['identity']!=ident or not all((folder/f).is_file() for f in ('history.csv','fields.npz')):raise RuntimeError(f'Case mismatch: {folder}; use a new output folder.')
        print('REUSE',name,flush=True);return s
    start=time.perf_counter()
    if h not in cache:
        m=base.mesh(h,p);u,F,_=base.mechanics(m,p,np.ones((m['n'],2)),1.)
        op=np.maximum((m['B']@u).reshape(-1,2),0.)
        w=np.zeros(m['n']+1);v=w.copy()
        for j in (0,1):
            w[j:j+m['n']]+=base.N[:,j].sum();v[j:j+m['n']]+=op**2@base.N[:,j]
        cache[h]=(m,float(p['ft']/p['K']/np.max(op)),float(p['ft']/p['K']/np.sqrt(np.max(v/w))),F)
    m,local_onset,phase_onset,unit_force=cache[h]
    loads=np.r_[np.linspace(0,peak,n+1),np.linspace(peak,peak*.5,n//6+1)[1:]]
    print('RUN',name,flush=True)
    rows,loss,u,state=base.simulate(m,p,loads,kind)
    x=(m['x'][:-1,None]+m['dx']*(base.G+1)/2).ravel()
    force=np.array([r['force_N'] for r in rows]);frac=np.array([r['fracture_energy_Nmm'] for r in rows]);work=np.array([r['external_work_Nmm'] for r in rows]);stored=np.array([r['stored_energy_Nmm'] for r in rows]);ml=loss.max(axis=(1,2))
    ids=np.flatnonzero(ml[:n+1]>1e-4);i=int(ids[0]) if len(ids) else None
    onset=phase_onset if kind=='phase' else local_onset
    err=float(np.max(np.abs(work-stored-frac)))
    s=dict(identity=ident,case=name,h_mm=h,ell_mm=ell,h_over_ell=h/ell if kind=='phase' else None,steps=n,
      discrete_onset_mm=onset,discrete_onset_force_N=onset*unit_force,
      first_loss_gt_1e4_mm=float(loads[i]) if i is not None else None,previous_opening_mm=float(loads[i-1]) if i is not None and i>0 else None,
      first_loss_force_N=float(force[i]) if i is not None else None,peak_force_N=float(force[:n+1].max()),peak_loss=float(ml[n]),
      hotspot_x_mm=float(x[np.argmax(loss[n])]) if ml[n]>0 else None,integrated_loss_mm=float(np.sum(loss[n])*m['dx']/2),fracture_energy_at_peak_Nmm=float(frac[n]),
      min_loss_increment=float(np.min(np.diff(loss,axis=0))),max_unloading_loss_change=float(np.max(np.abs(loss[n:]-loss[n]))),
      max_equilibrium_residual_N=max(r['equilibrium_residual_N'] for r in rows),max_damage_residual=max(r['damage_residual'] for r in rows),
      max_energy_balance_error_Nmm=err,relative_energy_balance_error=err/max(float(np.max(np.abs(work))),1e-15),runtime_s=time.perf_counter()-start)
    s['numerical_checks_pass']=bool(s['min_loss_increment']>=-1e-10 and s['max_equilibrium_residual_N']<=2e-8 and s['max_damage_residual']<=3e-6 and s['relative_energy_balance_error']<=.005 and ml.min()>=-1e-10 and ml.max()<=1+1e-10)
    folder.mkdir(parents=True);base.csvout(folder/'history.csv',rows)
    np.savez_compressed(folder/'fields.npz',opening=loads,force=force,loss=loss,state=state,interface_x_qp=x,interface_x=m['x'],xy=m['xy'],cells=m['cells'],U_upper_peak=u[n],fracture_energy=frac,work=work,stored=stored)
    (folder/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False));print('DONE',name,'onset',onset,'peak loss',ml[n],'checks',s['numerical_checks_pass'],flush=True);return s

def compare(a,b):
    return {m:None if a[m] is None or b[m] is None or abs(a[m])<1e-15 else 100*abs(b[m]-a[m])/abs(a[m]) for m in ('discrete_onset_mm','first_loss_gt_1e4_mm','peak_force_N','peak_loss','integrated_loss_mm','fracture_energy_at_peak_Nmm')}

def plots(out,group,s):
    folder=out/'plots';folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/f'{group}_{name}.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for r in s:
        with np.load(out/'cases'/r['case']/'fields.npz') as z:
            lab=r['case'];n=r['steps'];ax[0].plot(z['opening'],z['force'],label=lab);ax[1].plot(z['interface_x_qp'],z['loss'][n].ravel(),label=lab)
    ax[0].set(xlabel='DCB opening (mm)',ylabel='Reaction per arm (N)');ax[1].set(xlabel='Interface x (mm)',ylabel='Stiffness loss at peak',xlim=(4,6));ax[1].axvline(4,ls=':',color='k');ax[0].legend(fontsize=7);ax[1].legend(fontsize=7);save(fig,'01_response_and_damage')
    fig,ax=plt.subplots(1,3,figsize=(13,4));xx={'mesh':'h_mm','length':'ell_mm','increments':'steps'}[group]
    for kind in ('phase','local'):
        r=sorted([q for q in s if q['identity']['kind']==kind],key=lambda q:q[xx]);
        if not r:continue
        x=[q[xx] for q in r];ax[0].plot(x,[q['discrete_onset_mm'] for q in r],'o-',label=kind+' onset');ax[0].plot(x,[np.nan if q['first_loss_gt_1e4_mm'] is None else q['first_loss_gt_1e4_mm'] for q in r],'x--',label=kind+' loss > 1e-4');ax[1].plot(x,[q['peak_force_N'] for q in r],'o-',label=kind);ax[2].plot(x,[q['peak_loss'] for q in r],'o-',label=kind)
    for a,y in zip(ax,('Initiation opening (mm)','Peak reaction (N)','Peak stiffness loss')):a.set(xlabel=xx,ylabel=y);a.legend(fontsize=8);a.grid(alpha=.2)
    save(fig,'02_convergence')
    fig,ax=plt.subplots(1,2,figsize=(12,4));names=[q['case'] for q in s];y=np.arange(len(s))
    ax[0].barh(y,[q['fracture_energy_at_peak_Nmm'] for q in s]);ax[0].set(xlabel='Integrated fracture energy (N mm)',yticks=y,yticklabels=names);ax[1].barh(y,[q['relative_energy_balance_error']*100 for q in s]);ax[1].set(xlabel='Maximum energy imbalance (% of max work)',yticks=y,yticklabels=names);save(fig,'03_energy')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',default='Results/PF_CZM_01B_convergence/demo01');a.add_argument('--study',choices=['all',*GROUPS],default='all');a.add_argument('--step01-summary',type=Path);args=a.parse_args();peak=PEAK
    if args.step01_summary:
        prior=json.loads(args.step01_summary.read_text())
        if prior['parameters']!=base.P:raise ValueError('Step 01 parameters differ from solver defaults.')
        peak=float(prior['loading_peak_mm'])
    if not np.isfinite(peak) or peak<=0:raise ValueError('Invalid peak')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);cache={};records={};sha=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    for group in list(GROUPS) if args.study=='all' else [args.study]:
        for spec in GROUPS[group]:
            k=key(*spec)
            if k not in records:records[k]=solve(out,spec,peak,cache,sha)
        s=[records[key(*spec)] for spec in GROUPS[group]];base.csvout(out/f'{group}_summary.csv',[{k:v for k,v in r.items() if k!='identity'} for r in s]);c={}
        if group=='mesh':
            for kind in ('phase','local'):
                z=[r for r in s if r['identity']['kind']==kind];c[kind+'_coarse_to_middle']=compare(z[0],z[1]);c[kind+'_middle_to_fine']=compare(z[1],z[2])
        else:c['first_to_middle']=compare(s[0],s[1]);c['middle_to_last']=compare(s[1],s[2])
        report=dict(study=group,common_peak_mm=peak,comparisons_percent=c,all_numerical_checks_pass=all(r['numerical_checks_pass'] for r in s),cases=s,scope='Synthetic symmetric Mode I DCB. Discrete onset is loss of first-order stability of intact state; finite-loss crossing is load-step dependent. Length changes the model, not just discretization.')
        if group=='mesh':
            v=c['phase_middle_to_fine'];checks={m:v[m] is not None and v[m]<lim for m,lim in [('discrete_onset_mm',3),('peak_force_N',1),('peak_loss',5)]};report['provisional_mesh_screen']=checks;report['phase_mesh_screen_pass']=all(checks.values()) and report['all_numerical_checks_pass']
        (out/f'{group}_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));plots(out,group,s);print('STUDY COMPLETE',group,flush=True)
    print('Outputs:',out.resolve(),flush=True)
if __name__=='__main__':main()
