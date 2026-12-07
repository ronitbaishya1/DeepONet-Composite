"""Mac postprocessing for 04C9D conventional CZM energy sensitivity. No Abaqus needed."""
import argparse, io, json, csv, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=('G75','BASE','G125')

def read_case(source,name):
    target='PF04C_'+name+'.npz'
    if source.is_dir():
        paths=[p for p in source.rglob(target) if '__MACOSX' not in p.parts]
        if len(paths)!=1: raise ValueError(f'Expected one {target} in {source}, found {len(paths)}')
        data=np.load(paths[0],allow_pickle=False)
    elif source.suffix=='.npz':
        if source.name!=target: raise ValueError(f'Expected {target}')
        data=np.load(source,allow_pickle=False)
    else:
        with zipfile.ZipFile(source) as z:
            paths=[p for p in z.namelist() if p.split('/')[-1]==target and '__MACOSX' not in p.split('/')]
            if len(paths)!=1: raise ValueError(f'Expected one {target} in {source}, found {len(paths)}')
            data=np.load(io.BytesIO(z.read(paths[0])),allow_pickle=False)
    with data as a: return {k:a[k] for k in a.files}

def check(a,name):
    t=a['times_s']; d=a['reference_D_ip']; q=a['reference_Q_ip']; xy=a['coords_xz_mm']; labels=a['node_labels']
    if t.shape!=(109,) or np.max(abs(t-np.arange(109)*.0005))>1e-6: raise ValueError(name+' frame schedule')
    if d.shape!=q.shape or d.shape!=(109,576,4) or xy.shape!=(576,2) or len(np.unique(labels))!=576: raise ValueError(name+' field shape')
    if not all(np.isfinite(x).all() for x in (t,d,q,xy)) or d.min()<-1e-7 or d.max()>1+1e-7 or np.diff(d,axis=0).min()<-1e-7: raise ValueError(name+' damage validation')
    f=dict(zip(a['global_feature_names'],a['input_global_features'][0]))
    scale={'G75':.75,'BASE':1.,'G125':1.25}[name]
    for k,v in {'GIc_N_per_mm':.3*scale,'GIIc_N_per_mm':.8*scale,'Tn_MPa':20,'Ts1_MPa':8,'Ts2_MPa':8,'K_N_per_mm3':162150,'BK_eta':1.6,'ramp_s':.048}.items():
        if not np.isclose(f[k],v): raise ValueError(f'{name} unexpected {k}: {f[k]}')
    for k in ('U2','RF2','ALLDMD'):
        h=a['reference_hist_'+k]
        if h.ndim!=2 or h.shape[1]!=2 or not np.isfinite(h).all() or np.any(np.diff(h[:,0])<=0) or abs(h[0,0])>1e-6 or abs(h[-1,0]-.054)>1e-6: raise ValueError(name+' bad history '+k)
    if np.diff(a['reference_hist_ALLDMD'][:,1]).min()<-1e-7: raise ValueError(name+' dissipation decreases')
    if name!='BASE' and (a['reference_STATUS'].shape!=(109,576) or not np.all(a['reference_STATUS']==1)): raise ValueError(name+' unexpected STATUS')
    # Grid reconstructed from centroid coordinates; reject missing/duplicated cells.
    xs,zs=np.unique(xy[:,0]),np.unique(xy[:,1]); ix=np.searchsorted(xs,xy[:,0]); iz=np.searchsorted(zs,xy[:,1]); grid=np.full((len(zs),len(xs)),-1,int)
    if grid.shape!=(4,144) or len(np.unique(iz*len(xs)+ix))!=576: raise ValueError(name+' mesh grid mismatch')
    grid[iz,ix]=np.arange(576)
    dm=d.mean(axis=(1,2)); mx=d.max(axis=(1,2)); qmax=q.max(axis=(1,2)); onset=np.flatnonzero(mx>0)
    U=a['reference_hist_U2']; F=a['reference_hist_RF2']; E=a['reference_hist_ALLDMD']; ht=U[:,0]; u=-U[:,1]; f=-np.interp(ht,F[:,0],F[:,1]); ramp=np.clip(ht/.048,0,1); cmd=.08*ramp**3*(10-15*ramp+6*ramp**2)
    return dict(t=t,d=d,dm=dm,mx=mx,qmax=qmax,grid=grid,ht=ht,u=u,f=f,E=E,cmd=cmd,onset=int(onset[0]) if len(onset) else None,params={k:float(v) for k,v in zip(a['global_feature_names'],a['input_global_features'][0])})

def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/name,dpi=180,bbox_inches='tight');plt.close(fig)

def first_passage(x,y,levels):
    # Interpolate at first crossing on the increasing displacement envelope, not during hold/unloading.
    j=np.searchsorted(np.maximum.accumulate(x),levels,side='left')
    j=np.clip(j,0,len(x)-1); prev=np.maximum(j-1,0)
    dx=x[j]-x[prev]; w=np.divide(levels-x[prev],dx,out=np.zeros_like(levels),where=dx>0)
    return y[prev]+np.clip(w,0,1)*(y[j]-y[prev])

def main():
    p=argparse.ArgumentParser();p.add_argument('--exports',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cases={n:check(read_case(a.baseline if n=='BASE' else a.exports,n),n) for n in NAMES}
    a.out.mkdir(parents=True,exist_ok=True);out=a.out;summary={}
    for n,c in cases.items():
        t,d,ht,u,E=c['t'],c['d'],c['ht'],c['u'],c['E']; j=c['onset']; dm,mx=c['dm'],c['mx']; summary[n]=dict(GIc_N_per_mm=c['params']['GIc_N_per_mm'],GIIc_N_per_mm=c['params']['GIIc_N_per_mm'],first_damage_bracket_ms=None if j is None else [float(t[max(0,j-1)]*1000),float(t[j]*1000)],final_mean_D=float(dm[-1]),final_max_D=float(mx[-1]),final_elements_Dmax_ge_0p1=int((d[-1].max(1)>=.1).sum()),final_elements_Dmax_ge_0p9=int((d[-1].max(1)>=.9).sum()),final_dissipation_Nmm=float(E[-1,1]),final_measured_displacement_mm=float(u[-1]),final_reaction_N=float(c['f'][-1]),max_abs_displacement_tracking_mm=float(abs(u-c['cmd']).max()),min_damage_increment=float(np.diff(d,axis=0).min()))
    fig,ax=plt.subplots(figsize=(8,4.6))
    for n,c in cases.items():ax.plot(c['u'],c['f'],label=n)
    ax.set(xlabel='Measured downward displacement (mm)',ylabel='Downward reaction (-RF2, N)',title='Cohesive fracture-energy sensitivity');ax.legend();ax.grid(alpha=.25);save(fig,out,'01_force_displacement.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for n,c in cases.items():
        for ax,key in zip(axs,('dm','mx')):ax.plot(c['t']*1000,c[key],label=n)
    for ax,title in zip(axs,('Mean SDEG','Maximum SDEG')):ax.set(xlabel='Time (ms)',ylabel=title,ylim=(-.02,1.02));ax.grid(alpha=.25);ax.legend()
    save(fig,out,'02_damage_evolution.png')
    fig,ax=plt.subplots(figsize=(8,4.6))
    for n,c in cases.items():ax.plot(c['E'][:,0]*1000,c['E'][:,1],label=n)
    ax.set(xlabel='Time (ms)',ylabel='ALLDMD (N mm)');ax.legend();ax.grid(alpha=.25);save(fig,out,'03_damage_dissipation.png')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for n,c in cases.items():
        mx=c['d'].max(2)
        for ax,h in zip(axs,(.1,.9)):ax.plot(c['t']*1000,(mx>=h).sum(1),label=n)
    for ax,h in zip(axs,(.1,.9)):ax.set(xlabel='Time (ms)',ylabel=f'Elements with max-IP SDEG ≥ {h}');ax.grid(alpha=.25);ax.legend()
    save(fig,out,'04_damage_region_evolution.png')
    fig,axs=plt.subplots(3,3,figsize=(12,7),layout='constrained')
    for row,(n,c) in enumerate(cases.items()):
        for col,ms in enumerate((30,36,54)):
            j=np.argmin(abs(c['t']*1000-ms));ax=axs[row,col]; im=ax.imshow(c['d'][j].mean(1)[c['grid']],extent=(0,24,0,8),origin='lower',vmin=0,vmax=1,aspect='equal');ax.set(title=f'{n}: {c["t"][j]*1000:.1f} ms',xlabel='X (mm)',ylabel='Z (mm)')
    fig.colorbar(im,ax=axs,label='Element mean SDEG',shrink=.85);fig.savefig(out/'05_spatial_damage_maps.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.6))
    for n,c in cases.items():ax.plot(c['ht']*1000,c['u']-c['cmd'],label=n)
    ax.set(xlabel='Time (ms)',ylabel='Measured minus commanded downward displacement (mm)');ax.legend();ax.grid(alpha=.25);save(fig,out,'06_displacement_tracking.png')
    # Common first-passage range, before prescribed hold; compare equal measured displacement.
    upper=min(c['u'][c['ht']<=.048+1e-7].max() for c in cases.values());lower=max(c['u'][0] for c in cases.values());levels=np.linspace(lower,upper,250)
    if upper<=lower:raise ValueError('No common increasing displacement range')
    fig,axs=plt.subplots(1,3,figsize=(13,4));rows=[]
    for n,c in cases.items():
        k=c['ht']<=.048+1e-7; x=c['u'][k]; ht=c['ht'][k]
        vals=[first_passage(x,v,levels) for v in (c['f'][k],np.interp(ht,c['t'],c['dm']),np.interp(ht,c['E'][:,0],c['E'][:,1]))]
        for ax,y in zip(axs,vals):ax.plot(levels,y,label=n)
        rows.extend(dict(case=n,measured_displacement_mm=float(l),reaction_N=float(f),mean_D=float(d),dissipation_Nmm=float(e)) for l,f,d,e in zip(levels,*vals))
    for ax,label in zip(axs,('Downward reaction (N)','Mean SDEG','ALLDMD (N mm)')):ax.set(xlabel='Measured downward displacement (mm)',ylabel=label);ax.legend();ax.grid(alpha=.25)
    save(fig,out,'07_matched_displacement.png')
    with (out/'matched_displacement.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,key,label in zip(axs,('final_mean_D','final_dissipation_Nmm'),('Final mean SDEG','Final ALLDMD (N mm)')):ax.bar(list(summary),[v[key] for v in summary.values()]);ax.set(ylabel=label);ax.grid(axis='y',alpha=.25)
    save(fig,out,'08_final_case_comparison.png')
    result=dict(cases=summary,matched_displacement_range_mm=[float(lower),float(upper)],comparison_note='First crossing of measured downward displacement during prescribed ramp; excludes hold. Final-time results need not correspond to equal measured displacements. SDEG is stiffness degradation, not measured crack area. Conventional CZM, not spatial PF-CZM.')
    (out/'04C9D_analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));print('PLOTS COMPLETE:',out)
if __name__=='__main__':main()
