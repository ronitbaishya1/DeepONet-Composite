"""Audit coupled Abaqus CZM against Step 04A/04B; no Abaqus required."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

THRESHOLD=1e-4

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def interp(t,x,new):
    x=np.asarray(x);flat=x.reshape(len(t),-1);return np.stack([np.interp(new,t,c) for c in flat.T],axis=-1).reshape((len(new),)+x.shape[1:])
def percent(a,b):return 100*abs(a-b)/max(abs(b),1e-30)
def load_npz(z,n):
    with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as d:return {k:d[k] for k in d.files}
def read_bundles(paths):
    plan=None;jobs={}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            m=json.loads(z.read('plan.json'))
            if plan is not None and m!=plan:raise ValueError('Different plans in bundles')
            plan=m
            for j,spec in m['jobs'].items():
                if j+'.npz' not in z.namelist():continue
                if j in jobs:raise ValueError('Duplicate exported job '+j)
                meta=json.loads(z.read(j+'.json'))
                if not meta['mesh_verified'] or not meta['complete_status_log'] or meta['input_sha256']!=spec['sha256']:raise ValueError('Unverified export '+j)
                jobs[j]=load_npz(z,j+'.npz')
    return plan,jobs

def audit(j,a,p):
    spec=p['jobs'][j];n=len(a['labels']); t=a['times_s'];keys=a['ip_keys'];sig=a['traction_MPa'];delta=a['nominal_separation_mm']; area=a['area_mm2']; centers=a['centers_xz_mm']; has=bool(spec['strength_scale']);scale=spec['strength_scale'] or 1
    assert len(t)>=100 and abs(t[0])<1e-9 and abs(t[-1]-spec['duration_s'])<2e-7 and np.all(np.diff(t)>0)
    assert sig.shape==delta.shape==(len(t),n*4,3) and np.array_equal(keys[:,0],np.repeat(a['labels'],4))
    assert np.isfinite(sig).all() and np.isfinite(delta).all() and abs(area.sum()-192)<1e-6
    assert np.array_equal(a['labels'],np.array(sorted(map(int,p['mesh'][str(spec['nz'])]['coh_connectivity']))))
    expected=np.array([p['mesh'][str(spec['nz'])]['centers_xz'][str(k)] for k in a['labels']]);assert np.max(abs(centers-expected))<1e-6
    D=a['SDEG'] if has else np.zeros(sig.shape[:2]);assert D.shape==sig.shape[:2] and np.isfinite(D).all()
    trial=p['K']*delta;drv=trial.copy();drv[:,:,0]=np.maximum(drv[:,:,0],0);Q=np.sum((drv/(np.array(p['strengths'])*scale))**2,axis=2);Y=np.sum(drv**2,axis=2)/(2*p['K']);beta=np.divide(np.sum(drv[:,:,1:]**2,axis=2),np.sum(drv**2,axis=2),out=np.zeros_like(Q),where=np.sum(drv**2,axis=2)>0)
    pred=trial*(1-D[:,:,None]);pred[:,:,0]=np.where(trial[:,:,0]<0,trial[:,:,0],pred[:,:,0]);terr=float(np.max(abs(pred-sig)))
    dcell=D.reshape(len(t),n,4).max(2);qcell=Q.reshape(len(t),n,4).max(2);active=dcell>THRESHOLD;first=np.flatnonzero(active.any(1)); k=int(first[0]) if len(first) else None
    def h(name,at):
        ar=a['hist_'+name];return np.interp(at,ar[:,0],ar[:,1])
    U=-h('U2',t);RF=h('RF2',t);hist_t=a['hist_ALLIE'][:,0];IE=h('ALLIE',hist_t);KE=h('ALLKE',hist_t);AE=h('ALLAE',hist_t);WK=h('ALLWK',hist_t);ET=h('ETOTAL',hist_t);ener_scale=max(np.max(abs(WK)),np.max(abs(IE)),1e-30); mask=IE>0.01*max(IE.max(),1e-30)
    ke=float(np.max(KE[mask]/IE[mask])) if mask.any() else None;ae=float(np.max(abs(AE[mask])/IE[mask])) if mask.any() else None;drift=float(np.max(abs(ET-ET[0]))/ener_scale)
    if has:
        assert a['STATUS'].shape==(len(t),n)
        diss=h('ALLDMD',t);ip_work=np.sum(.5*(Y[:-1]+Y[1:])*np.diff(D,axis=0)*np.repeat(area/4,4)[None,:],axis=1);diss_est=np.r_[0,np.cumsum(ip_work)]
        no_delete=bool(np.all(a['STATUS']>.5));diss_mono=bool(np.min(np.diff(diss))>=-1e-8*max(abs(diss).max(),1))
    else:diss=np.zeros(len(t));diss_est=diss.copy();no_delete=True;diss_mono=True
    idx=np.unravel_index(np.argmax(D if has else Q),D.shape); ci=idx[1]//4
    checks={'traction_consistency':terr<.02,'damage_bounds':bool(D.min()>=-1e-6 and D.max()<=1+1e-6),'irreversibility':bool(np.min(np.diff(D,axis=0))>=-1e-6),'no_element_deletion':no_delete,'dissipation_monotonic':diss_mono,'energy_balance':drift<.01,'peak_roller_displacement':bool(abs(U[-1]-.08)<1e-5),'initiation_observed':bool(k is not None) if has else True,'early_damage_scope':bool(D.max()<.95)}
    qi=np.flatnonzero(np.max(a['DMICRTMAXVAL'],axis=1)>=1-1e-6) if has and 'DMICRTMAXVAL' in a else []
    result={'first_recorded_DMICRTMAXVAL_threshold_ms':float(t[qi[0]]*1000) if len(qi) else None,'case':j,'nz':spec['nz'],'strength_scale':scale,'first_damage_ms':float(t[k]*1000) if k is not None else None,'first_damage_displacement_mm':float(U[k]) if k is not None else None,'peak_reaction_N':float(np.max(abs(a['hist_RF2'][:,1]))),'max_D':float(D.max()),'max_trial_Q':float(Q.max()),'max_damaged_cell_area_mm2':float((active*area).sum(1).max()),'hotspot_xz_mm':centers[ci].tolist(),'damage_dissipation_Nmm':float(diss[-1]),'dissipation_quadrature_estimate_Nmm':float(diss_est[-1]),'traction_error_MPa':terr,'max_KE_over_IE':ke,'max_AE_over_IE':ae,'energy_drift_relative':drift,'quasistatic_screen':bool(ke is not None and ae is not None and ke<.05 and ae<.05),'checks':checks,'numerical_screen_pass':all(checks.values())}
    fields=dict(t=t,progress=t/spec['duration_s'],U=U,RF=RF,D=D,dcell=dcell,Q=Q,qcell=qcell,beta=beta,diss=diss,diss_est=diss_est,centers=centers,area=area,labels=a['labels'],keys=keys,delta=delta,traction=sig,hist_t=hist_t,IE=IE,KE=KE,AE=AE,ET=ET,WK=WK)
    return result,fields

def mapped_fine(fine,coarse):
    # Compare max damage / area on physical coarse cells, not incompatible element labels.
    x=fine['centers'];c=coarse['centers']; i=np.floor(x[:,0]*6).astype(int);z=np.floor(x[:,1]/2).astype(int);ci=np.floor(c[:,0]*6).astype(int);cz=np.floor(c[:,1]/2).astype(int);out=[]
    for a,b in zip(ci,cz):
        ix=np.where((i==a)&(z==b))[0];assert len(ix)==2;out.append(fine['dcell'][:,ix].max(1))
    return np.stack(out,axis=1)
def compare_cases(r,f,a,b,mesh=False):
    ca,cb=r[a],r[b];fa,fb=f[a],f[b]; aa=fa['dcell'];bb=mapped_fine(fb,fa) if mesh else fb['dcell'];new=fa['progress'];bb=interp(fb['progress'],bb,new);rf=interp(fb['progress'],fb['RF'],new)
    vals={'reaction_history_rel_L2_percent':100*rel(fa['RF'],rf),'damage_field_history_rel_L2_percent':100*rel(aa,bb),'peak_D_difference_pp':100*abs(ca['max_D']-cb['max_D']),'peak_D_relative_difference_percent':percent(ca['max_D'],cb['max_D']),'dissipation_difference_percent':percent(ca['damage_dissipation_Nmm'],cb['damage_dissipation_Nmm']),'onset_displacement_difference_percent':None}
    if ca['first_damage_displacement_mm'] is not None and cb['first_damage_displacement_mm'] is not None:vals['onset_displacement_difference_percent']=percent(ca['first_damage_displacement_mm'],cb['first_damage_displacement_mm'])
    vals['screen_pass']=bool(vals['reaction_history_rel_L2_percent']<1 and vals['peak_D_relative_difference_percent']<5 and vals['dissipation_difference_percent']<5 and vals['damage_field_history_rel_L2_percent']<10 and vals['onset_displacement_difference_percent'] is not None and vals['onset_displacement_difference_percent']<3)
    return vals

def plots(out,r,f,oldip,oldpf,patches):
    po=out/'plots';po.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(po/name,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for j,v in f.items():ax[0].plot(v['U'],abs(v['RF']),label=j.replace('PF04C_',''));ax[1].plot(v['progress'],v['dcell'].max(1)*100,label=j.replace('PF04C_',''))
    ax[0].set(xlabel='Roller displacement (mm)',ylabel='Reaction magnitude (N)');ax[1].set(xlabel='Normalized step time',ylabel='Peak stiffness loss (%)');ax[0].legend(fontsize=7);save(fig,'01_force_damage.png')
    if 'PF04C_BASE' in f:
        base=f['PF04C_BASE'];x=base['centers'];fig,axs=plt.subplots(3,1,figsize=(11,7)); fields=[oldip['D'].max(axis=2)[-1],oldpf['D'][-1],base['dcell'][-1]];mx=max(np.max(v) for v in fields)
        for ax,v,n in zip(axs,fields,['04B one-way IP CZM','04B one-way surface PF-CZM','04C coupled Abaqus CZM']):
            sc=ax.scatter(x[:,0],x[:,1],c=v,s=24,marker='s',vmin=0,vmax=max(mx,1e-8));ax.set(xlabel='x (mm)',ylabel='z (mm)',title=n,xlim=(0,24),ylim=(0,8));fig.colorbar(sc,ax=ax,label='D')
        save(fig,'02_damage_maps.png')
        fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].plot(base['progress'],base['dcell'].max(1),label='coupled CZM');ax[0].plot(oldip['times']/oldip['times'][-1],oldip['D'].max(axis=(1,2)),label='one-way CZM');ax[0].plot(oldpf['times']/oldpf['times'][-1],oldpf['D'].max(axis=1),label='one-way PF');ax[1].plot(base['progress'],base['diss'],label='Abaqus ALLDMD');ax[1].plot(base['progress'],base['diss_est'],'--',label='sampled IP estimate');ax[1].plot(oldip['times']/oldip['times'][-1],oldip['diss'],label='one-way CZM');ax[1].plot(oldpf['times']/oldpf['times'][-1],oldpf['diss'],label='one-way PF');ax[0].set(xlabel='Normalized time',ylabel='D');ax[1].set(xlabel='Normalized time',ylabel='Dissipation (N mm)');ax[0].legend(fontsize=8);ax[1].legend(fontsize=8);save(fig,'03_feedback_comparison.png')
        if patches:
            fig,ax=plt.subplots(figsize=(10,5));pc=np.stack([base['dcell'][:,ix].max(1) for _,ix in patches]);im=ax.imshow(pc,aspect='auto',extent=[0,base['t'][-1]*1000,len(patches)-.5,-.5],vmin=0);ax.set_yticks(np.arange(len(patches)),[n for n,_ in patches]);ax.set(xlabel='Time (ms)',title='Coupled damage per original computational patch');fig.colorbar(im,ax=ax,label='D');save(fig,'04_patch_damage.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for j,v in f.items():
        mask=v['IE']>0.01*max(v['IE'].max(),1e-30);h=v['hist_t']/v['hist_t'][-1];ax[0].plot(h[mask],v['KE'][mask]/v['IE'][mask]*100,label=j.replace('PF04C_',''));scale=max(np.max(abs(v['WK'])),np.max(abs(v['IE'])),1e-30);ax[1].plot(h,(v['ET']-v['ET'][0])/scale*100,label=j.replace('PF04C_',''))
    ax[0].axhline(5,ls='--',color='k');ax[0].set(xlabel='Normalized time',ylabel='KE/IE (%)');ax[1].set(xlabel='Normalized time',ylabel='Energy drift (%)');ax[0].legend(fontsize=7);save(fig,'05_energy_rate.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4)); names=[j for j in r if r[j]['case'] not in ('PF04C_HEALTHY','PF04C_Z8_HEALTHY')];ax[0].bar(range(len(names)),[100*r[j]['max_D'] for j in names]);ax[1].bar(range(len(names)),[r[j]['damage_dissipation_Nmm'] for j in names]);
    for a in ax:a.set_xticks(range(len(names)),[j.replace('PF04C_','') for j in names],rotation=35,ha='right')
    ax[0].set_ylabel('Peak stiffness loss (%)');ax[1].set_ylabel('ALLDMD (N mm)');save(fig,'06_sensitivity_mesh.png')

def align_old(old,centers):
    # 04B stores cells in ascending z; original Abaqus labels run descending z.
    xy=old['centers_xz_mm'];lookup={tuple(np.round(v,7)):i for i,v in enumerate(xy)}
    ix=np.array([lookup[tuple(np.round(v,7))] for v in centers]);assert len(np.unique(ix))==len(xy) and np.allclose(xy[ix],centers)
    return {'times':old['times'],'D':old['D'][:,ix], 'diss':old['diss'],'centers_xz_mm':xy[ix]}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bundles',nargs='+',required=True);ap.add_argument('--audit',required=True);ap.add_argument('--surface',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    p,jobs=read_bundles(a.bundles);r={};f={}
    for j,v in jobs.items():r[j],f[j]=audit(j,v,p)
    old=np.load(Path(a.audit)/'full_interface_history.npz');oldip=np.load(Path(a.surface)/'LOCAL_IP/fields.npz');oldpf=np.load(Path(a.surface)/'PF_BASE/fields.npz');graph=json.loads((Path(a.audit)/'interface_graph.json').read_text());patches=[];comp={};feedback={}
    if 'PF04C_HEALTHY' in f:
        h=f['PF04C_HEALTHY'];assert np.array_equal(h['keys'],old['raw_ip_keys']);q=interp(old['times'],old['raw_Q'],h['t']);traction=interp(old['times'],old['raw_inferred_separation']*p['K'],h['t']);comp['healthy_recovery']={'Q_history_rel_L2_percent':100*rel(h['Q'],q),'traction_history_rel_L2_percent':100*rel(h['traction'],traction),'peak_Q_difference_percent':percent(h['Q'].max(),q.max())};comp['healthy_recovery']['screen_pass']=all(v<1 for v in comp['healthy_recovery'].values())
    if 'PF04C_BASE' in f:
        b=f['PF04C_BASE'];oldip=align_old(oldip,b['centers']);oldpf=align_old(oldpf,b['centers']);ip=interp(oldip['times'],oldip['D'].reshape(len(oldip['times']),-1),b['t']);pf=interp(oldpf['times'],oldpf['D'],b['t']);feedback={'oneway_IP_max_D':float(ip.max()),'coupled_max_D':r['PF04C_BASE']['max_D'],'oneway_IP_damage_dissipation_Nmm':float(oldip['diss'][-1]),'coupled_damage_dissipation_Nmm':r['PF04C_BASE']['damage_dissipation_Nmm'],'damage_history_relative_L2_percent_vs_oneway_IP':100*rel(b['D'],ip),'damage_cell_history_relative_L2_percent_vs_oneway_PF':100*rel(b['dcell'],pf)}
        if 'PF04C_HEALTHY' in f:feedback['coupled_vs_healthy_reaction_rel_L2_percent']=100*rel(b['RF'],interp(f['PF04C_HEALTHY']['progress'],f['PF04C_HEALTHY']['RF'],b['progress']))
        lookup={int(k):i for i,k in enumerate(b['labels'])}
        for name,entry in graph['patches'].items():
            els=entry['cohesive_elements_shared'];ix=[lookup[int(k)] for k in els];
            if ix:patches.append((name,ix))
        if patches:
            assert sorted(i for _,ix in patches for i in ix)==list(range(len(b['labels'])))
            with (out/'patch_damage_history.csv').open('w',newline='') as w:
                cw=csv.writer(w);cw.writerow(['time_s','patch','max_D','max_trial_Q','damaged_area_mm2']);
                for k,t in enumerate(b['t']):
                    for name,ix in patches:cw.writerow([t,name,b['dcell'][k,ix].max(),b['qcell'][k,ix].max(),b['area'][ix][b['dcell'][k,ix]>THRESHOLD].sum()])
        # Export clean arrays for the next graph step without using future fields as predictor inputs.
        np.savez_compressed(out/'K11_coupled_reference.npz',**{k:b[k] for k in ('t','U','RF','D','dcell','Q','qcell','beta','delta','traction','keys','centers','area','labels','diss')})
    for a1,b1,n,mesh in [('PF04C_BASE','PF04C_SLOW','rate',False),('PF04C_BASE','PF04C_Z8','transverse_mesh',True)]:
        if a1 in f and b1 in f:comp[n]=compare_cases(r,f,a1,b1,mesh)
    if 'PF04C_HEALTHY' in f and 'PF04C_Z8_HEALTHY' in f:
        v,w=f['PF04C_HEALTHY'],f['PF04C_Z8_HEALTHY'];e=100*rel(v['RF'],interp(w['progress'],w['RF'],v['progress']));comp['healthy_transverse_mesh']={'reaction_history_rel_L2_percent':e,'screen_pass':e<1}
    summary={'all_jobs_present':set(jobs)==set(p['jobs']),'cases':r,'comparisons':comp,'feedback':feedback,'numerical_screens_pass':all(v['numerical_screen_pass'] for v in r.values()),'quasistatic_screens_pass':all(v['quasistatic_screen'] for v in r.values()),'comparison_screens_pass':all(v['screen_pass'] for v in comp.values()),'physical_validation':False,'spatial_PF_CZM_coupled':False,'mesh_convergence_proven':False}
    summary['ready_for_04D_screen']=bool(summary['all_jobs_present'] and summary['numerical_screens_pass'] and summary['quasistatic_screens_pass'] and summary['comparison_screens_pass'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));plots(out,r,f,oldip,oldpf,patches);print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2))
if __name__=='__main__':main()
