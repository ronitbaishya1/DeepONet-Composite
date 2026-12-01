"""K11 read-only audit: full elastic reference, optional R5G_B2C paired replay."""
import argparse,csv,io,json,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def load_bundle(path):
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('inputs/K11_04A_manifest.json')); data={}; meta={}; archived={}
        for role in ('FULL','LOCAL','EXTERIOR'):
            if role+'.npz' in z.namelist():
                with np.load(io.BytesIO(z.read(role+'.npz')),allow_pickle=False) as f:data[role]={k:f[k] for k in f.files}
                meta[role]=json.loads(z.read(role+'.json'))
        for s in ('LOCAL','EXTERIOR'):
            name='inputs/R5GB2C_K11_PLUS_'+s+'_cut_RF_U.csv'
            if name in z.namelist():archived[s]=list(csv.DictReader(io.StringIO(z.read(name).decode())))
    return m,data,meta,archived


def geometry(m):
    labels=np.array(sorted(map(int,m['cohesive']))); polys=[]; areas=[]; edge_map=defaultdict(list)
    for i,e in enumerate(labels):
        c=m['cohesive'][str(e)]; p=np.array([m['nodes'][str(n)] for n in c]); assert np.max(abs(p[:4]-p[4:]))<1e-8
        x=p[:4][:,[0,2]]; polys.append(x); areas.append(abs(np.dot(x[:,0],np.roll(x[:,1],-1))-np.dot(x[:,1],np.roll(x[:,0],-1)))/2)
        for a,b in zip(c[:4],c[1:4]+c[:1]):edge_map[tuple(sorted((a,b)))].append(i)
    edges=np.array([v for v in edge_map.values() if len(v)==2]); assert all(len(v)<=2 for v in edge_map.values()); assert np.all(np.asarray(areas)>0)
    return labels,np.asarray(polys),np.asarray(areas),edges


def evaluate(m,a,meta,role,labels,polys,areas,edges):
    times=a['times_s']; keys=a['ip_keys']; t=a['traction_MPa']; el=keys[:,0]; expected=labels if role=='FULL' else np.array(m['side_elements'][role]);
    if not meta['mesh_matches_manifest'] or set(el)!=set(expected) or len(set(map(tuple,keys)))!=len(keys) or t.shape!=(len(times),len(keys),3) or not np.isfinite(t).all():raise ValueError('Invalid cohesive field '+role)
    if np.any(np.diff(times)<=0) or abs(times[0])>1e-9:raise ValueError('Invalid times')
    K=np.array(m['stiffness_MPa_per_mm']); strength=np.array(m['screening_strength_MPa']); inferred=t/K
    q=(np.maximum(t[...,0],0)/strength[0])**2+np.sum((t[...,1:]/strength[1:])**2,axis=-1)
    YI=.5*K[0]*np.maximum(inferred[...,0],0)**2; YS=.5*np.sum(K[1:]*inferred[...,1:]**2,axis=-1); Y=YI+YS
    beta=np.divide(YS,Y,out=np.zeros_like(Y),where=Y>1e-20)
    cols=[np.flatnonzero(el==e) for e in expected]; peak=np.stack([q[:,i].max(axis=1) for i in cols],axis=1); arg=np.stack([i[q[:,i].argmax(axis=1)] for i in cols],axis=1)
    bb=np.take_along_axis(beta,arg,axis=1); tt=t[np.arange(len(times))[:,None],arg]; dd=inferred[np.arange(len(times))[:,None],arg]
    u=a['U_mm']; ns=a['node_labels']; lookup={int(n):i for i,n in enumerate(ns)}; ci=np.array([[lookup[n] for n in m['cohesive'][str(e)]] for e in expected]); jumps=u[:,ci[:,4:],:]-u[:,ci[:,:4],:]; jumpmean=jumps.mean(axis=2)
    # Geometric global jumps are not constitutive separations (rotating local frame, shear averaging).
    if not np.isfinite(jumps).all():raise ValueError('Invalid nodal U')
    audit=dict(frames=len(times),elements=len(expected),integration_points=len(keys),nominal_strain_field=meta['nominal_strain_field'],SDEG_available=meta['SDEG_available'],stress_mapping=meta['stress_mapping'],damage_status='elastic source; no damage evolution law; no measured damage asserted')
    if 'SDEG' in a:
        audit['SDEG_max_abs']=float(np.max(np.abs(a['SDEG'])));audit['unexpected_damage']=audit['SDEG_max_abs']>1e-8
    else:audit['unexpected_damage']=False
    if 'nominal_strain' in a:
        d=a['nominal_strain']*m['constitutive_thickness_mm']; err=K*d-t; audit['nominal_traction_max_abs_error_MPa']=float(np.max(np.abs(err)));audit['nominal_traction_rel_L2']=float(np.linalg.norm(err)/max(np.linalg.norm(t),1e-30))
    else:audit['nominal_traction_max_abs_error_MPa']=None
    ix=np.unravel_index(np.argmax(peak),peak.shape); e=int(expected[ix[1]]); center=polys[np.searchsorted(labels,e)].mean(axis=0); audit.update(peak_Q=float(peak[ix]),peak_time_s=float(times[ix[0]]),peak_element=e,peak_xz_mm=center.tolist(),beta_at_peak=float(bb[ix]),first_sample_Q_ge_1_s=next((float(tm) for tm,row in zip(times,peak) if row.max()>=1),None))
    return dict(times=times,labels=expected,Q=peak,beta=bb,traction=tt,separation=dd,jump=jumpmean,raw_inferred_separation=inferred,raw_Q=q,raw_beta=beta,raw_Y=Y,raw_ip_keys=keys),audit


def plotmap(ax,polys,values,title,label,cmap='viridis',vmin=None,vmax=None):
    p=PolyCollection(polys,array=np.asarray(values),cmap=cmap,edgecolors='none');p.set_clim(vmin,vmax);ax.add_collection(p);ax.autoscale_view();ax.set_aspect('equal');ax.set(xlabel='x (mm)',ylabel='z (mm)',title=title);ax.figure.colorbar(p,ax=ax,label=label)


def save(fig,out,name):fig.tight_layout();fig.savefig(out/name,dpi=180);plt.close(fig)


def writecsv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def patch_report(m,full,labels,areas,edges,polys):
    q=full['Q']; centers=polys.mean(axis=1); L=np.linalg.norm(centers[edges[:,0]]-centers[edges[:,1]],axis=1); slope=np.abs(q[:,edges[:,0]]-q[:,edges[:,1]])/L
    # Edge-based risk variation, NOT a fracture damage gradient.
    g=np.zeros_like(q)
    for i,(a,b) in enumerate(edges):g[:,a]=np.maximum(g[:,a],slope[:,i]);g[:,b]=np.maximum(g[:,b],slope[:,i])
    rows=[]; owner={int(e):p for p,v in m['patches'].items() for e in v['cohesive_elements_shared']}; assert set(owner)==set(labels)
    for i,tm in enumerate(full['times']):
        for p,v in sorted(m['patches'].items()):
            es=np.array(v['cohesive_elements_shared'],int); ids=np.searchsorted(labels,es); has=len(ids)>0
            rows.append(dict(frame=i,time_s=tm,patch=p,side=v['side'],solid_elements=len(v['solid_elements']),cohesive_elements=len(ids),Q_max=float(q[i,ids].max()) if has else '',area_above_Q08_mm2=float(areas[ids][q[i,ids]>=.8].sum()) if has else '',Q_gradient_max_per_mm=float(g[i,ids].max()) if has else '',beta_at_Q_max=float(full['beta'][i,ids[np.argmax(q[i,ids])]]) if has else ''))
    return rows,g


def archive_cut(a,rows,labels):
    ts=a['times_s']; rr=np.zeros_like(a['cut_RF_N']); uu=np.zeros_like(rr); ix={n:i for i,n in enumerate(labels)}; seen=set()
    for r in rows:
        i=int(r['frame']); n=int(r['node_label']);j=ix[n]; key=(i,j)
        if key in seen or abs(float(r['time_s'])-ts[i])>2e-7:raise ValueError('Historical cut frame mismatch')
        seen.add(key);rr[i,j]=[float(r['RF%d_N'%k]) for k in (1,2,3)];uu[i,j]=[float(r['U%d_mm'%k]) for k in (1,2,3)]
    if len(seen)!=len(ts)*len(labels):raise ValueError('Archived cut data incomplete')
    return dict(RF_relative_L2=float(np.linalg.norm(rr-a['cut_RF_N'])/max(np.linalg.norm(rr),1e-30)),U_relative_L2=float(np.linalg.norm(uu-a['U_mm'][:,[list(a['node_labels']).index(n) for n in labels]])/max(np.linalg.norm(uu),1e-30)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--full',required=True);ap.add_argument('--pair');ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);plots=out/'plots';plots.mkdir(exist_ok=True)
    m,data,meta,arch=load_bundle(a.full)
    if a.pair:
        mm,dd,mt,aa=load_bundle(a.pair)
        if mm!=m:raise ValueError('Different manifests')
        data.update(dd);meta.update(mt);arch.update(aa)
    if 'FULL' not in data or (('LOCAL' in data)!=('EXTERIOR' in data)):raise ValueError('Need full reference; paired sides must both be present')
    labels,polys,areas,edges=geometry(m);summary=dict(case='K11',scope='healthy elastic traction screening only',source_input_sha256=m['source_input_sha256'],strength_assumptions_MPa=m['screening_strength_MPa'],stiffness_N_per_mm3=m['stiffness_MPa_per_mm'],cohesive_elements=len(labels),interface_area_mm2=float(areas.sum()),physical_graph_edges=len(edges),patches=len(m['patches']),patch_graph_edges=len(m['edges']),results={})
    results={}
    for role in data:results[role],summary['results'][role]=evaluate(m,data[role],meta[role],role,labels,polys,areas,edges)
    f=results['FULL']; t=f['times']; k=int(np.argmin(abs(t-m['replay_end_s']))); assert abs(t[k]-m['replay_end_s'])<=2e-7
    j=int(np.argmax(f['Q'][k])); old=m['historical_full_peak_Q']; summary['historical_recovery']={'time_s':float(t[k]),'archived_peak_Q':old,'new_peak_Q':float(f['Q'][k,j]),'relative_error':float(abs(f['Q'][k,j]-old)/old),'archived_peak_element':m['historical_full_peak_element'],'new_peak_element':int(labels[j])}; summary['historical_recovery']['pass']=summary['historical_recovery']['relative_error']<.01 and labels[j]==m['historical_full_peak_element']
    summary['historical_recovery']['pass']=bool(summary['historical_recovery']['pass'])
    patches,g=patch_report(m,f,labels,areas,edges,polys); writecsv(out/'patch_risk_history.csv',patches)
    np.savez_compressed(out/'full_interface_history.npz',**f,Q_gradient_proxy=g,areas_mm2=areas,physical_edges=labels[edges],centers_xz_mm=polys.mean(axis=1))
    (out/'interface_graph.json').write_text(json.dumps(dict(element_labels=labels.tolist(),edges=labels[edges].tolist(),patches=m['patches'],patch_edges=m['edges']),indent=2))
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(t*1000,f['Q'].max(axis=1),label='Full FE');ax.axhline(1,ls='--',label='Assumed onset Q=1');ax.axvline(t[k]*1000,ls=':',label='Old replay end');ax.set(xlabel='Time (ms)',ylabel='Maximum trial Q');ax.legend();save(fig,plots,'01_Q_history.png')
    peak=int(np.argmax(f['Q'].max(axis=1))); fig,ax=plt.subplots(2,1,figsize=(10,7));vmax=max(f['Q'][k].max(),f['Q'][peak].max(),1);plotmap(ax[0],polys,f['Q'][k],'Full FE at old replay end','Q',vmin=0,vmax=vmax);plotmap(ax[1],polys,f['Q'][peak],'Full FE at maximum sampled risk','Q',vmin=0,vmax=vmax);save(fig,plots,'02_Q_maps.png')
    fig,ax=plt.subplots(2,1,figsize=(10,7));plotmap(ax[0],polys,f['beta'][peak],'Shear fraction at each element max-Q IP','Beta',vmin=0,vmax=1);plotmap(ax[1],polys,g[peak],'Spatial variation of Q (not damage gradient)','1/mm');save(fig,plots,'03_mode_mix_risk_gradient.png')
    fig,ax=plt.subplots(3,1,figsize=(8,8),sharex=True);j=np.argmax(f['Q'][peak]);
    for c,name in enumerate(('Normal','Shear 1','Shear 2')):ax[c].plot(t*1000,f['traction'][:,j,c],label='Traction at max-Q IP');ax[c].set_ylabel(name+' (MPa)');ax[c].legend()
    ax[-1].set_xlabel('Time (ms)');fig.suptitle('Element %d (IP can change with time)'%labels[j]);save(fig,plots,'04_hotspot_traction.png')
    fig,ax=plt.subplots(figsize=(9,4));
    for p in sorted(m['patches']):
        rows=[r for r in patches if r['patch']==p and r['Q_max']!=''];
        if rows:ax.plot([r['time_s']*1000 for r in rows],[r['Q_max'] for r in rows],label=p)
    ax.axhline(.8,ls=':');ax.axhline(1,ls='--');ax.set(xlabel='Time (ms)',ylabel='Patch maximum Q');ax.legend(ncol=2,fontsize=7);save(fig,plots,'05_patch_risk.png')
    if 'LOCAL' in results:
        l,r=results['LOCAL'],results['EXTERIOR']; tl=l['times']; assert np.max(abs(tl-r['times']))<=2e-7
        ids=np.array([np.argmin(abs(t-x)) for x in tl]); assert np.max(abs(t[ids]-tl))<=2e-7
        pq=np.zeros((len(tl),len(labels)));pb=np.zeros_like(pq)
        for s in (l,r):ix=np.searchsorted(labels,s['labels']);pq[:,ix]=s['Q'];pb[:,ix]=s['beta']
        al,ar=data['LOCAL'],data['EXTERIOR'];cut=al['cut_labels'];assert np.array_equal(cut,ar['cut_labels']) and set(cut)==set(m['cut_nodes']);active=np.array([n not in m['frozen'] for n in cut]);res=al['cut_RF_N']+ar['cut_RF_N']; gap=al['U_mm'][:,[list(al['node_labels']).index(n) for n in cut]]-ar['U_mm'][:,[list(ar['node_labels']).index(n) for n in cut]]
        # Keep the full reference and paired replay separate; forces belong only to paired replay.
        d=pq-f['Q'][ids]; summary['pair']={'frames':len(tl),'Q_rel_L2':float(np.linalg.norm(d)/max(np.linalg.norm(f['Q'][ids]),1e-30)),'final_Q_max':float(pq[-1].max()),'final_Q_max_element':int(labels[np.argmax(pq[-1])]),'active_cut_force_component_rms_N':float(np.sqrt(np.mean(res[m['analysis_first_frame']:,active]**2))),'active_cut_displacement_component_rms_mm':float(np.sqrt(np.mean(gap[m['analysis_first_frame']:,active]**2))),'archived_cut_recovery':{s:archive_cut(data[s],arch[s],cut) for s in ('LOCAL','EXTERIOR')}}
        pr=[]
        for it,tm in enumerate(tl):
            sums=defaultdict(float)
            for n,v,ok in zip(cut,res[it],active):
                if not ok:continue
                pp=m['cut_patch_incidence'][str(n)];
                if not pp:raise ValueError('Unmapped cut node '+str(n))
                for p in pp:sums[p]+=float(v@v)/len(pp)
            if abs(sum(sums.values())-np.sum(res[it,active]**2))>1e-8*max(1,np.sum(res[it,active]**2)):raise ValueError('Residual allocation not conservative')
            for p,v in sorted(m['patches'].items()):
                ix=np.searchsorted(labels,v['cohesive_elements_shared']);pr.append(dict(frame=it,time_s=tm,patch=p,side=v['side'],Q_max=float(pq[it,ix].max()) if len(ix) else '',allocated_force_norm_N=float(np.sqrt(sums[p])),incident_cut_nodes=sum(p in m['cut_patch_incidence'][str(n)] for n in cut[active])))
        writecsv(out/'paired_patch_history.csv',pr);np.savez_compressed(out/'paired_interface_history.npz',times_s=tl,element_labels=labels,Q=pq,beta=pb,cut_labels=cut,cut_residual_N=res,cut_displacement_gap_mm=gap,active_cut_mask=active)
        fig,ax=plt.subplots(2,1,figsize=(10,7));plotmap(ax[0],polys,pq[-1],'Paired replay Q at 25.5 ms','Q',vmin=0,vmax=max(pq[-1].max(),f['Q'][k].max(),1));lim=max(abs(d[-1]).max(),1e-10);plotmap(ax[1],polys,d[-1],'Paired minus full FE risk','Delta Q','coolwarm',-lim,lim);save(fig,plots,'06_replay_Q_error.png')
        fig,ax=plt.subplots(2,1,figsize=(8,6),sharex=True);ax[0].plot(tl*1000,np.sqrt(np.mean(res[:,active]**2,axis=(1,2))));ax[0].set_ylabel('Active cut RF RMS (N)');ax[1].plot(tl*1000,np.sqrt(np.mean(gap[:,active]**2,axis=(1,2))));ax[1].set(xlabel='Time (ms)',ylabel='Active cut U gap RMS (mm)');save(fig,plots,'07_replay_balance.png')
    summary['audit_pass']=bool(summary['historical_recovery']['pass'] and not any(x['unexpected_damage'] or (x['nominal_traction_max_abs_error_MPa'] is not None and x['nominal_traction_max_abs_error_MPa']>.02) for x in summary['results'].values()) and ('pair' not in summary or all(max(v.values())<.001 for v in summary['pair']['archived_cut_recovery'].values())))
    summary['paired_replay_present']='pair' in summary;summary['extraction_ready_for_next_step']=bool(summary['audit_pass'] and summary['paired_replay_present']);summary['fracture_prediction_validated']=False;summary['limitations']=['No measured damage evolution or fracture toughness in source deck','Constitutive separation inferred from elastic traction when strain absent','Q and beta use assumed strengths and intact elastic response; Q>=1 is a screening event only','No closed-loop FE-NO switching or PF-CZM update in 04A']
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('Outputs:',out.resolve())
if __name__=='__main__':main()
