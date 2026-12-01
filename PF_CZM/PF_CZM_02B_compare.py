#!/usr/bin/env python3
"""Compare independent Abaqus conventional cohesive results with Python FE."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PF_CZM_02B_reference import P,PEAK,H,STEPS
import PF_CZM_02A_orthotropic as o

def read(z,name):return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
def load(z,job,labels):
    rows=read(z,job+'_history.csv');keys=[(a['step'],float(a['time'])) for a in rows];assert len(keys)==len(set(keys))
    h={k:np.array([float(a[k]) for a in rows]) for k in rows[0] if k!='step'};h['step']=np.array([a['step'] for a in rows]);frames={k:i for i,k in enumerate(keys)};els={e:i for i,e in enumerate(labels)}
    f={k:np.full((len(keys),len(labels),2),np.nan) for k in ('opening','traction','shear','damage','criterion')}
    for row in read(z,job+'_ip.csv'):
        i=frames[(row['step'],float(row['time']))];j=els[int(row['element'])];k=int(row['ip'])-1;assert k in (0,1) and np.isnan(f['opening'][i,j,k])
        for v in f:f[v][i,j,k]=float(row[v])
    assert all(np.isfinite(v).all() for v in list(f.values())+[v for k,v in h.items() if k!='step']);return h,f

def pct(a,b):return float(100*abs(a-b)/max(abs(b),1e-20))
def norm(a,b):return float(100*np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))
def pred(h,r):
    l=h['step']=='LOAD';v=np.zeros(len(l));v[l]=np.interp(h['opening'][l],r['opening'][:121],r['force'][:121]);v[~l]=np.interp(h['opening'][~l],r['opening'][120:][::-1],r['force'][120:][::-1]);return v

def save(fig,d,name):fig.tight_layout();fig.savefig(d/name,dpi=170);plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--reference',required=True);p.add_argument('--pf',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);plots=out/'plots';plots.mkdir(exist_ok=True)
    with zipfile.ZipFile(a.bundle) as z:
        plan=json.loads(z.read('plan.json'));assert plan['P']==P and plan['K11']==o.K11 and plan['h']==H and plan['peak']==PEAK and plan['steps']==STEPS,'Benchmark settings mismatch'
        data={job:load(z,job,v['coh_labels']) for job,v in plan['jobs'].items()}
        for job,v in plan['jobs'].items():
            h,f=data[job]
            for step in (['LOAD','UNLOAD'] if v['unload'] else ['LOAD']):
                mask=h['step']==step;assert mask.any() and abs(h['time'][mask][-1]-1)<1e-8,'Incomplete '+job
    ref={k:dict(np.load(Path(a.reference)/(k+'.npz'),allow_pickle=False)) for k in ('NC','GAUSS')};pf=dict(np.load(a.pf,allow_pickle=False));meta=json.loads(Path(a.pf).with_name('summary.json').read_text());assert meta['identity']['material']==o.K11 and meta['identity']['interface']==P and meta['identity']['h']==H and meta['checks_pass'],'Invalid PF source';assert np.allclose(pf['opening'],ref['NC']['opening'],rtol=0,atol=1e-12) and np.array_equal(pf['interface_x'],ref['NC']['x'])
    s,si=data['PF02B_SINGLE'];e,ei=data['PF02B_ELASTIC'];c,ci=data['PF02B_CZM'];sl=s['step']=='LOAD';cl=c['step']=='LOAD';i=np.flatnonzero(cl)[-1];d0=P['ft']/P['K'];df=2*P['Gc']/P['ft'];delta=s['opening'];mx=np.maximum.accumulate(delta);D=np.zeros_like(mx);mask=mx>d0;D[mask]=np.clip(df*(mx[mask]-d0)/(mx[mask]*(df-d0)),0,1);traction=P['K']*delta*(1-D);area=float((np.trapezoid if hasattr(np,'trapezoid') else np.trapz)(s['force'][sl],delta[sl]));first=np.flatnonzero(sl&(s['max_damage']>1e-4))
    single=dict(peak_traction_MPa=float(s['force'][sl].max()),area_N_per_mm=area,area_error_pct=pct(area,P['Gc']),max_traction_error_MPa=float(np.max(abs(s['force']-traction))),max_damage_error=float(np.max(abs(si['damage']-D[:,None,None]))),first_recorded_damage_mm=float(delta[first[0]]) if len(first) else None,final_load_traction_MPa=float(s['force'][sl][-1]),max_IP_vs_reaction_error_MPa=float(np.max(abs(si['traction'].mean(axis=(1,2))-s['force']))))
    k=float(e['force'][-1]/e['opening'][-1]);onset=float(d0*e['opening'][-1]/ei['opening'][-1].max());x=np.array(plan['interface_x']);cent=.5*(x[:-1]+x[1:]);w=np.sqrt(np.diff(x))[:,None];actual=np.sort(ci['damage'][i],axis=1);comparison={}
    for name,r in ref.items():
        assert np.array_equal(r['x'],x);loss=np.sort(r['loss'][120],axis=1);po=np.sort(r['local_opening'][1]/r['opening'][1]*e['opening'][-1],axis=1);ao=np.sort(ei['opening'][-1],axis=1)
        comparison[name]=dict(stiffness_error_pct=pct(k,float(r['stiffness'])),elastic_onset_error_pct=pct(onset,float(r['onset'])),elastic_IP_opening_rel_L2_pct=norm(ao*w,po*w),peak_force_error_pct=pct(c['force'][cl].max(),r['force'][:121].max()),force_curve_rmse_pct_of_peak=float(100*np.sqrt(np.mean((c['force']-pred(c,r))**2))/max(abs(c['force']).max(),1e-20)),max_loss_difference_percentage_points=float(100*abs(actual.max()-loss.max())),peak_loss_weighted_rel_L2_pct=norm(actual*w,loss*w),hotspot_element_center_difference_mm=float(abs(cent[np.argmax(actual.max(axis=1))]-cent[np.argmax(loss.max(axis=1))])))
    checks={job:dict(max_BC_gap_mm=float(h['bc_gap'].max()),max_slip_mm=float(h['max_slip'].max()),max_force_imbalance_N=float(h['force_imbalance'].max()),min_bonded_nodal_jump_mm=float(h['min_jump'].min()),min_damage_increment=float(np.diff(f['damage'],axis=0).min()),max_shear_MPa=float(np.max(abs(f['shear'])))) for job,(h,f) in data.items()};n=comparison['NC'];gates=dict(single_law=bool(single['max_traction_error_MPa']<.2 and single['area_error_pct']<1 and single['max_damage_error']<.005 and single['max_IP_vs_reaction_error_MPa']<.2),elastic=bool(n['stiffness_error_pct']<1 and n['elastic_onset_error_pct']<3 and n['elastic_IP_opening_rel_L2_pct']<3),nonlinear=bool(n['peak_force_error_pct']<1 and n['force_curve_rmse_pct_of_peak']<1 and n['max_loss_difference_percentage_points']<2 and n['peak_loss_weighted_rel_L2_pct']<10),boundary_symmetry=all(v['max_BC_gap_mm']<1e-6 and v['max_slip_mm']<1e-6 and v['max_force_imbalance_N']<1e-4 and v['min_damage_increment']>=-1e-6 and v['max_shear_MPa']<.01 for v in checks.values()))
    report=dict(scope='Conventional CZM cross-solver verification, synthetic fracture parameters; PF-CZM compared, not independently verified.',single=single,elastic=dict(stiffness_N_per_mm=k,onset_mm=onset),comparisons=comparison,checks=checks,gates=gates,all_pass=all(gates.values()),abaqus_peak_force_N=float(c['force'][cl].max()),abaqus_peak_loss=float(actual.max()),pf_peak_force_N=float(pf['force'][:121].max()),pf_peak_loss=float(pf['loss'][120].max()));
    onset_indices=np.flatnonzero(cl & (c['max_damage']>1e-4));report['abaqus_first_recorded_damage_mm']=float(c['opening'][onset_indices[0]]) if len(onset_indices) else None
    report['abaqus_previous_opening_mm']=float(c['opening'][onset_indices[0]-1]) if len(onset_indices) and onset_indices[0]>0 else None
    report['python_first_recorded_damage_mm']={name:float(r['opening'][np.flatnonzero(r['loss'][:121].max(axis=(1,2))>1e-4)[0]]) if np.any(r['loss'][:121]>1e-4) else None for name,r in ref.items()}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(delta,s['force'],label='Abaqus');ax[0].plot(delta,traction,'--',label='Analytical');ax[1].plot(s['max_damage'],label='Abaqus');ax[1].plot(D,'--',label='Analytical');ax[0].set(xlabel='Separation (mm)',ylabel='Traction (MPa)');ax[1].set(xlabel='Frame',ylabel='Stiffness loss');[v.legend() for v in ax];save(fig,plots,'01_single_cohesive.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(e['opening'],e['force'],label='Abaqus');ax[1].plot(cent,ei['traction'][-1].max(axis=1),label='Abaqus')
    for name,r in ref.items():ax[0].plot(e['opening'],float(r['stiffness'])*e['opening'],'--',label=name);ax[1].plot(cent,(r['local_opening'][1]/r['opening'][1]*e['opening'][-1]*P['K']).max(axis=1),'--',label=name)
    ax[0].set(xlabel='Opening (mm)',ylabel='Force (N)');ax[1].set(xlabel='Interface x (mm)',ylabel='Max IP traction (MPa)',xlim=(4,4.5));[v.legend() for v in ax];save(fig,plots,'02_elastic_dcb.png')
    for mode in ('CZM','PF'):
        fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(c['opening'],c['force'],label='Abaqus CZM');ax[1].plot(cent,actual.max(axis=1),label='Abaqus CZM')
        if mode=='CZM':
            for name,r in ref.items():ax[0].plot(r['opening'],r['force'],'--',label='Python '+name);ax[1].plot(cent,r['loss'][120].max(axis=1),'--',label='Python '+name)
        else:ax[0].plot(pf['opening'],pf['force'],label='Python PF-CZM');ax[1].plot(cent,pf['loss'][120].reshape(-1,2).max(axis=1),label='Python PF-CZM')
        ax[0].set(xlabel='Opening (mm)',ylabel='Force (N)');ax[1].set(xlabel='Interface x (mm)',ylabel='Max IP stiffness loss',xlim=(4,4.5));[v.legend() for v in ax];save(fig,plots,'03_nonlinear_czm.png' if mode=='CZM' else '04_phase_vs_czm.png')
    print(json.dumps(report,indent=2));print('Outputs:',out.resolve())
if __name__=='__main__':main()
