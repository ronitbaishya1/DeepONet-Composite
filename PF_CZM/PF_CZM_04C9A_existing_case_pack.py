"""Pack existing 04C conventional CZM exports into causal per-case graph arrays."""
import argparse, io, json, zipfile, hashlib, itertools
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

JOBS = ('PF04C_BASE','PF04C_S80','PF04C_S120','PF04C_SLOW','PF04C_Z8')

def require(ok, message):
    if not ok: raise ValueError(message)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exports',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    with zipfile.ZipFile(args.exports) as z:
        plan=json.loads(z.read('plan.json'))
        for job in JOBS:
            spec=plan['jobs'][job]; mesh=plan['mesh'][str(spec['nz'])]
            meta=json.loads(z.read(job+'.json'))
            require(meta['mesh_verified'] and meta['complete_status_log'] and meta['input_sha256']==spec['sha256'],job+' metadata mismatch')
            require('THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in z.read(job+'.sta').decode(errors='replace'),job+' solver completion missing')
            with np.load(io.BytesIO(z.read(job+'.npz')),allow_pickle=False) as src:
                times=src['times_s']; labels=src['labels']; keys=src['ip_keys']; coords=src['centers_xz_mm']; area=src['area_mm2']; status=src['STATUS']; damage=src['SDEG']; criterion=src['DMICRTMAXVAL']; traction=src['traction_MPa']; separation=src['nominal_separation_mm']; U2=src['hist_U2']; RF2=src['hist_RF2']; diss=src['hist_ALLDMD']
            T,N=len(times),len(labels)
            require(T==109 and N==144*spec['nz'] and np.all(np.diff(times)>0),job+' dimensions/time')
            require(abs(times[0])<1e-9 and abs(times[-1]-spec['duration_s'])<1e-6,job+' time endpoints')
            require(len(set(labels.tolist()))==N and set(labels.tolist())==set(map(int,mesh['coh_connectivity'])),job+' labels')
            require(np.allclose(coords,[mesh['centers_xz'][str(l)] for l in labels]),job+' coordinates')
            require(np.allclose(area,mesh['area_mm2']),job+' area')
            expected=[(int(l),i) for l in labels for i in range(1,5)]; lookup={tuple(k):i for i,k in enumerate(keys)}
            require(len(lookup)==len(keys)==4*N and set(lookup)==set(expected),job+' IP coverage')
            order=[lookup[k] for k in expected]
            for x in (times,coords,area,status,damage,criterion,traction,separation,U2,RF2,diss): require(np.isfinite(x).all(),job+' non-finite value')
            require(damage.shape==criterion.shape==(T,4*N) and traction.shape==separation.shape==(T,4*N,3),job+' field shape')
            require(status.shape==(T,N) and np.all(status==1),job+' STATUS')
            D=damage[:,order].reshape(T,N,4); Q=criterion[:,order].reshape(T,N,4)
            tr=traction[:,order].reshape(T,N,4,3); sep=separation[:,order].reshape(T,N,4,3)
            require(D.min()>=-1e-8 and D.max()<=1+1e-8 and np.min(np.diff(D,axis=0))>=-1e-7,job+' damage irreversibility/range')
            require(tuple(meta['component_mapping']['S']['requested'])==('S33','S13','S23') and tuple(meta['component_mapping']['LE']['requested'])==('LE33','LE13','LE23'),job+' component mapping')
            shared=defaultdict(list)
            for l in labels:
                conn=mesh['coh_connectivity'][str(l)]; require(len(set(conn))==8,job+' connectivity')
                for node in conn: shared[node].append(int(l))
            pairs=Counter(pair for ls in shared.values() for pair in itertools.combinations(sorted(set(ls)),2))
            idx={int(l):i for i,l in enumerate(labels)}
            edges=np.array([(idx[a],idx[b]) for (a,b),count in sorted(pairs.items()) if count==4],dtype=np.int32)
            require(len(edges)==143*spec['nz']+144*(spec['nz']-1),job+' edge count')
            dr=coords[edges[:,1]]-coords[edges[:,0]]; distance=np.linalg.norm(dr,axis=1)
            require(np.all(distance>0),job+' edge length')
            dx,dz=24/144,8/spec['nz']; weights=np.where(np.abs(dr[:,0])>1e-8,dz,dx)/distance
            dm=D.mean(axis=2); mx=D.max(axis=2); qm=Q.max(axis=2)
            rates=np.zeros_like(dm); rates[1:]=np.diff(dm,axis=0)/np.diff(times)[:,None]
            maxrates=np.zeros_like(mx); maxrates[1:]=np.diff(mx,axis=0)/np.diff(times)[:,None]
            sepmean=sep.mean(axis=2); trmean=tr.mean(axis=2)
            names=['D_mean','D_max','Q_hist_max','D_mean_rate','D_max_rate','traction_33','traction_13','traction_23','separation_33','separation_13','separation_23','history_rate_valid']
            valid=np.broadcast_to((np.arange(T)>0)[:,None],(T,N))
            features=np.concatenate([np.stack([dm,mx,qm,rates,maxrates],axis=-1),trmean,sepmean,valid[...,None]],axis=-1)
            # The commanded loading is known before the solve; measured reaction/history are diagnostics only.
            r=np.clip(times/spec['ramp_s'],0,1); prescribed=-.08*(10*r**3-15*r**4+6*r**5)
            global_names=['time_s','commanded_U2_mm','Tn_MPa','Ts1_MPa','Ts2_MPa','GIc_N_per_mm','GIIc_N_per_mm','BK_eta','K_N_per_mm3','ramp_s']
            constants=np.array([*(np.array(plan['strengths'])*spec['strength_scale']),plan['GIc'],plan['GIIc'],plan['eta'],plan['K'],spec['ramp_s']])
            globals_=np.column_stack([times,prescribed,np.broadcast_to(constants,(T,len(constants)))])
            target=np.stack([dm[1:],mx[1:],qm[1:]],axis=-1)
            np.savez_compressed(args.out/(job+'.npz'),node_labels=labels,coords_xz_mm=coords,area_mm2=area,edge_index=edges.T,edge_displacement_mm=dr,edge_distance_mm=distance,edge_geometric_weight=weights,times_s=times,input_node_features=features[:-1],input_feature_names=np.array(names),input_global_features=globals_[:-1],global_feature_names=np.array(global_names),known_next_commanded_U2_mm=prescribed[1:],delta_t_s=np.diff(times),target_node_state=target,target_names=np.array(['D_mean','D_max','Q_hist_max']),reference_D_ip=D,reference_Q_ip=Q,reference_traction_ip=tr,reference_separation_ip=sep,reference_hist_U2=U2,reference_hist_RF2=RF2,reference_hist_ALLDMD=diss)
            hits=np.flatnonzero(mx.max(axis=1)>0); onset=int(hits[0]) if len(hits) else None
            result=dict(case=job,group='K11_baseline' if job in ('PF04C_BASE','PF04C_Z8') else job,nodes=N,edges=len(edges),frames=T,transitions=T-1,dt_min_s=float(np.diff(times).min()),dt_max_s=float(np.diff(times).max()),strength_scale=spec['strength_scale'],onset_bracket_ms=[float(times[max(0,onset-1)]*1000),float(times[onset]*1000)] if onset is not None else None,final_mean_D=float(D[-1].mean()),final_max_D=float(D[-1].max()),final_dissipation_Nmm=float(diss[-1,1]),final_measured_U2_mm=float(U2[-1,1]),persistence_MAE_Dmax=float(np.abs(np.diff(mx,axis=0)).mean()),input_sha256=spec['sha256'])
            manifest.append(result); print(json.dumps(result),flush=True)
    report={'cases':manifest,'limitations':['Existing 109-frame conventional CZM data, not high-resolution 04C8R schema; no NEEQ or MMIXDME in old exports.','Baseline HR is the same physical parameter case as BASE, not independent. Z8 is a mesh variant, not a new physical loading/material case.','No training split or normalization performed. Do not feed reference arrays or future targets to model. Only input_* plus known_next_commanded_U2_mm and delta_t_s are prediction inputs.','Commanded displacement derived from supplied deck smooth-step prescription; exported displacement histories retained separately and not assumed identical.','No PF-CZM PDE solved; no learned graph or memory model trained.']}
    (args.out/'04C9A_case_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: existing case pack created',args.out)
if __name__=='__main__': main()
