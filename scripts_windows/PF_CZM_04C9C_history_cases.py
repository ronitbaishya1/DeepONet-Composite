"""04C9C: build and export two controlled K11 CZM unload/reload cases."""
import argparse, hashlib, json, re, zipfile, itertools
from pathlib import Path
from collections import defaultdict, Counter

SOURCE_SHA='16e10f9516f8da1faa7201180fd23c961358c28c3d3f34c8246a6eda3f7868ca'
CASES={
 'PF04C_PREUR': [(0.,0.),(.021,.035),(.033,.015),(.072,.080),(.078,.080)],
 'PF04C_POSTUR':[(0.,0.),(.039,.065),(.069,.015),(.108,.080),(.114,.080)]}
DT=.0005
STEP='D10P_R1_HEALTHY'
RP=13244
ENERGY=('ALLIE','ALLKE','ALLAE','ALLSE','ALLWK','ALLVD','ALLFD','ALLPW','ALLCW','ALLMW','ETOTAL','ALLDMD')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def normbytes(p): return p.read_bytes().replace(b'\r\n',b'\n')
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
def replace_once(s,pattern,repl):
    s,n=re.subn(pattern,lambda m:repl,s,flags=re.M|re.I)
    need(n==1,'Expected one match, got %d: %s'%(n,pattern));return s

def parse_mesh(s):
    nodes={}; conn={}; section=''
    for raw in s.splitlines():
        line=raw.strip()
        if not line or line.startswith('**'):continue
        if line.startswith('*'):
            key=line.upper().replace(' ','')
            section='node' if key=='*NODE' else ('coh' if key=='*ELEMENT,TYPE=COH3D8' else '')
            continue
        if section:
            parts=[v.strip() for v in line.split(',') if v.strip()]
            k=int(parts[0]); d=nodes if section=='node' else conn
            need(k not in d,'Duplicate mesh label')
            d[k]=[float(v) for v in parts[1:]] if section=='node' else [int(v) for v in parts[1:]]
    need(set(conn)==set(range(9217,9793)),'Cohesive labels unexpected')
    used={n for c in conn.values() for n in c}
    need(len(used)==1450 and used<=set(nodes),'Cohesive node coverage')
    need(all(len(c)==8 and len(set(c))==8 for c in conn.values()),'Connectivity')
    return {str(k):v for k,v in sorted(conn.items())},{str(k):nodes[k] for k in sorted(used)}

def build(root,source):
    base=normbytes(source);need(sha(base)==SOURCE_SHA,'Baseline hash differs from the uploaded PF04C_BASE_HR.inp. Use the verified source, not an altered deck.')
    s=base.decode('ascii');co,xyz=parse_mesh(s)
    model=root/'models';solver=root/'solver';model.mkdir(parents=True,exist_ok=True);solver.mkdir(exist_ok=True)
    plan=dict(source_sha256=SOURCE_SHA,source_name=source.name,step=STEP,rp_load=RP,field_dt_s=DT,T0_mm=1.,K=162150.,strengths=[20.,8.,8.],GIc=.3,GIIc=.8,BK_eta=1.6,coh_connectivity=co,coh_nodes=xyz,jobs={})
    for job,points in CASES.items():
        t_end=points[-1][0]
        amp='*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP\n'+'\n'.join('%.12g, %.12g'%(t,u/.08) for t,u in points)
        deck=replace_once(s,r'^\*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP\n0\., 0\.\n0\.048, 1\.\n0\.054, 1\.$',amp)
        deck=replace_once(deck,r'^\*DYNAMIC, EXPLICIT\n, 0\.054$', '*DYNAMIC, EXPLICIT\n, %.12g'%t_end)
        # Single cohesive field stream. No separate bulk stream, so no mixed-schedule frames.
        field='*OUTPUT, FIELD, TIME INTERVAL=0.0005\n*ELEMENT OUTPUT, ELSET=COH_ALL\nS, LE, SDEG, DMICRTMAX, DMICRT, MMIXDME, NEEQ, STATUS\n'
        deck=replace_once(deck,r'^\*OUTPUT, FIELD, NUMBER INTERVAL=108\n[\s\S]*?(?=^\*OUTPUT, HISTORY, TIME INTERVAL=0\.0001)',field)
        deck='** 04C9C '+job+' | conventional CZM unload/reload; original model comments retained below.\n'+deck
        data=deck.encode('ascii'); dest=model/(job+'.inp')
        if dest.exists():need(normbytes(dest)==data,'Existing deck differs; refusing overwrite '+str(dest))
        else:dest.write_bytes(data)
        plan['jobs'][job]=dict(sha256=sha(data),duration_s=t_end,expected_frames=round(t_end/DT)+1,command_points_s_mm=points,first_ramp_s=points[1][0],unload_end_s=points[2][0],reload_end_s=points[3][0])
        print('BUILT',dest,'frames',plan['jobs'][job]['expected_frames'],flush=True)
    dest=model/'04C9C_plan.json'
    if dest.exists():need(json.loads(dest.read_text())==json.loads(json.dumps(plan)),'Existing plan differs')
    else:dump(dest,plan)
    print('BUILD PASS:',dest)

def command(times,points):
    import numpy as np
    t=np.asarray(times,float); p=np.array(points,float)
    i=np.clip(np.searchsorted(p[:,0],t,side='right')-1,0,len(p)-2)
    r=np.clip((t-p[i,0])/(p[i+1,0]-p[i,0]),0,1)
    v=r**3*(10+r*(-15+6*r))
    return -(p[i,1]+(p[i+1,1]-p[i,1])*v)

def vec(value):
    import numpy as np
    a=np.asarray(value.dataDouble if str(value.precision)=='DOUBLE_PRECISION' else value.data,float).reshape(-1)
    need(a.size>0 and np.isfinite(a).all(),'Nonfinite or empty ODB value');return a

def ip(frame,inst,name,keys,components=None,scalar=False):
    import numpy as np
    from abaqusConstants import INTEGRATION_POINT
    need(name in frame.fieldOutputs,'Missing field '+name)
    field=frame.fieldOutputs[name]; subset=field.getSubset(region=inst).getSubset(elementType='COH3D8')
    labs=tuple(str(x).upper() for x in field.componentLabels)
    ix=[labs.index(x) for x in components] if components else None
    data={}
    for v in subset.values:
        key=(int(v.elementLabel),int(v.integrationPoint))
        need(v.position==INTEGRATION_POINT and key not in data,'Invalid/duplicate IP '+name+str(key))
        a=vec(v); data[key]=a[ix] if ix is not None else a
    need(set(data)==set(keys),'IP coverage '+name+' '+str(len(data)))
    out=np.stack([data[k] for k in keys]);need(not scalar or out.shape[-1]==1,'Expected scalar '+name)
    return (out[:,0] if scalar else out),labs

def status(frame,inst,labels):
    from abaqusConstants import WHOLE_ELEMENT
    field=frame.fieldOutputs['STATUS'].getSubset(region=inst).getSubset(elementType='COH3D8')
    d=defaultdict(list)
    for v in field.values:
        a=vec(v);need(v.position==WHOLE_ELEMENT and len(a)==1,'Unexpected STATUS location/value');d[int(v.elementLabel)].append(float(a[0]))
    need(set(d)==set(labels),'STATUS coverage')
    need(all(set(v)=={1.} for v in d.values()),'STATUS disagreement or inactive element')
    return [d[k][0] for k in labels],sum(len(v)-1 for v in d.values())

def histories(step,required,roller=None):
    import numpy as np
    matches=[]
    for name,reg in step.historyRegions.items():
        if all(k in reg.historyOutputs for k in required) and (roller is None or re.search(r'\.'+str(roller)+r'$',str(name))):matches.append(reg)
    need(len(matches)==1,'History region ambiguous/missing: '+str(required))
    result={}
    for k in (required if roller is not None else ENERGY):
        if k in matches[0].historyOutputs:
            a=np.asarray(matches[0].historyOutputs[k].data,float)
            need(a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all() and np.all(np.diff(a[:,0])>0),'Bad history '+k)
            result[k]=a
    return result

def geometry(plan):
    import numpy as np
    co={int(k):v for k,v in plan['coh_connectivity'].items()}; xyz={int(k):v for k,v in plan['coh_nodes'].items()}
    labels=sorted(co); centers=np.asarray([np.mean([xyz[n] for n in co[l]],axis=0) for l in labels]);need(np.allclose(centers[:,1],2),'Interface plane')
    coords=centers[:,[0,2]]; idx={l:i for i,l in enumerate(labels)};shared=defaultdict(list)
    for l,c in co.items():
        for n in c:shared[n].append(l)
    pairs=Counter(p for ls in shared.values() for p in itertools.combinations(sorted(set(ls)),2))
    edges=np.array([(idx[a],idx[b]) for (a,b),n in sorted(pairs.items()) if n==4],dtype=np.int32)
    need(len(edges)==1004,'Graph edge count');dr=coords[edges[:,1]]-coords[edges[:,0]];dist=np.linalg.norm(dr,axis=1)
    dx,dz=24/144,8/4;need(np.all(np.isclose(dist,dx)|np.isclose(dist,dz)),'Graph distance')
    return co,xyz,labels,coords,edges,dr,dist,np.where(abs(dr[:,0])>1e-8,dz,dx)/dist,np.full(len(labels),dx*dz)

def pack(plan,spec,times,D,Q,tr,sep,geo):
    import numpy as np
    _,_,labels,coords,edges,dr,dist,weight,area=geo
    T,N=len(times),len(labels);need(D.shape==Q.shape==(T,N,4) and tr.shape==sep.shape==(T,N,4,3),'Field shape')
    need(all(np.isfinite(a).all() for a in (D,Q,tr,sep)),'Nonfinite field')
    need(D.min()>=-1e-8 and D.max()<=1+1e-8 and np.min(np.diff(D,axis=0))>=-1e-7,'Damage range/irreversibility')
    dm=D.mean(axis=2);mx=D.max(axis=2);qm=Q.max(axis=2)
    def rate(a):
        r=np.zeros_like(a);r[1:]=np.diff(a,axis=0)/np.diff(times)[:,None];return r
    valid=np.broadcast_to((np.arange(T)>0)[:,None],(T,N))
    features=np.concatenate([np.stack([dm,mx,qm,rate(dm),rate(mx)],axis=-1),tr.mean(axis=2),sep.mean(axis=2),valid[...,None]],axis=-1)
    u=command(times,spec['command_points_s_mm']);constants=[*plan['strengths'],plan['GIc'],plan['GIIc'],plan['BK_eta'],plan['K'],spec['first_ramp_s']]
    globals_=np.column_stack([times,u,np.broadcast_to(constants,(T,len(constants)))])
    return dict(node_labels=np.array(labels),coords_xz_mm=coords,area_mm2=area,edge_index=edges.T,edge_displacement_mm=dr,edge_distance_mm=dist,edge_geometric_weight=weight,times_s=times,input_node_features=features[:-1],input_feature_names=np.array(['D_mean','D_max','Q_hist_max','D_mean_rate','D_max_rate','traction_33','traction_13','traction_23','separation_33','separation_13','separation_23','history_rate_valid']),input_global_features=globals_[:-1],global_feature_names=np.array(['time_s','commanded_U2_mm','Tn_MPa','Ts1_MPa','Ts2_MPa','GIc_N_per_mm','GIIc_N_per_mm','BK_eta','K_N_per_mm3','ramp_s']),known_next_commanded_U2_mm=u[1:],delta_t_s=np.diff(times),target_node_state=np.stack([dm[1:],mx[1:],qm[1:]],axis=-1),target_names=np.array(['D_mean','D_max','Q_hist_max']),reference_D_ip=D,reference_Q_ip=Q,reference_traction_ip=tr,reference_separation_ip=sep,reference_commanded_U2_mm=u,reference_command_points_s_mm=np.array(spec['command_points_s_mm']))

def export_case(root,plan,job,out):
    import numpy as np
    from odbAccess import openOdb
    spec=plan['jobs'][job];model=root/'models'/(job+'.inp');solver=root/'solver';odbpath=solver/(job+'.odb');sta=solver/(job+'.sta')
    need(sha(normbytes(model))==spec['sha256'],'Model SHA mismatch')
    need(odbpath.is_file() and not (solver/(job+'.lck')).exists(),'ODB missing/locked '+job)
    need(re.search('ANALYSIS (HAS )?COMPLETED SUCCESSFULLY',sta.read_text(errors='replace'),re.I),'Solver completion not confirmed '+job)
    geo=geometry(plan);co,xyz,labels=geo[:3];keys=[(l,i) for l in labels for i in range(1,5)];N=len(labels)
    odb=openOdb(path=str(odbpath),readOnly=True)
    try:
        matches=[inst for inst in odb.rootAssembly.instances.values() if {int(e.label):list(map(int,e.connectivity)) for e in inst.elements if str(e.type)=='COH3D8'}==co]
        need(len(matches)==1,'ODB mesh mismatch');inst=matches[0]
        ncoords={int(n.label):n.coordinates for n in inst.nodes if int(n.label) in xyz}
        need(set(ncoords)==set(xyz) and all(np.allclose(ncoords[k],xyz[k],atol=1e-5,rtol=0) for k in xyz),'ODB coordinates mismatch')
        step=odb.steps[plan['step']];frames=step.frames;times=np.asarray([f.frameValue for f in frames],float);T=len(times)
        need(T==spec['expected_frames'] and np.all(np.diff(times)>0) and np.max(abs(times-np.arange(T)*DT))<1e-6,'Unexpected cohesive frame schedule; do not silently drop frames')
        hs=histories(step,('U2','RF2'),plan['rp_load']);hs.update(histories(step,('ALLIE','ALLKE','ALLWK','ETOTAL','ALLDMD')))
        for k,a in hs.items():need(a[0,0]<1e-6 and abs(a[-1,0]-spec['duration_s'])<1e-6,'Incomplete history '+k)
        fields={'S':(('S33','S13','S23'),False),'LE':(('LE33','LE13','LE23'),False),'SDEG':(None,True),'DMICRTMAXVAL':(None,True),'MMIXDME':(None,True),'NEEQ':(None,True),'DMICRTPOS':(None,False),'DMICRTTYPE':(None,False)}
        store={k:[] for k in fields};maps={};st=[];duplicates=0
        for j,f in enumerate(frames):
            for name,(comp,scalar) in fields.items():
                a,labs=ip(f,inst,name,keys,comp,scalar);need(name not in maps or maps[name]==labs,'Component labels changed '+name);maps[name]=labs;store[name].append(a.reshape((N,4)+a.shape[1:]))
            vals,nextra=status(f,inst,labels);st.append(vals);duplicates+=nextra
            if j%25==0:print(job,'frame',j+1,'/',T,flush=True)
    finally:odb.close()
    a={k:np.stack(v) for k,v in store.items()};D=a['SDEG'];Q=a['DMICRTMAXVAL'];data=pack(plan,spec,times,D,Q,a['S'],a['LE']*plan['T0_mm'],geo)
    data.update(reference_STATUS=np.asarray(st),reference_MMIXDME_ip=a['MMIXDME'],reference_NEEQ_ip=a['NEEQ'],reference_DMICRTPOS_ip=a['DMICRTPOS'],reference_DMICRTTYPE_ip=a['DMICRTTYPE'])
    data.update({'reference_hist_'+k:v for k,v in hs.items()})
    def hist(k,t):return float(np.interp(t,hs[k][:,0],hs[k][:,1]))
    def at(t):
        j=int(np.argmin(abs(times-t)));d=D[j]
        return dict(time_s=float(times[j]),commanded_U2_mm=float(data['reference_commanded_U2_mm'][j]),measured_U2_mm=hist('U2',times[j]),reaction_RF2_N=hist('RF2',times[j]),mean_D=float(d.mean()),max_D=float(d.max()),damaged_elements=int((d.max(axis=1)>0).sum()),dissipation_Nmm=hist('ALLDMD',times[j]))
    hits=np.flatnonzero(D.max(axis=(1,2))>0);onset=int(hits[0]) if len(hits) else None
    peak=at(spec['first_ramp_s']);valley=at(spec['unload_end_s']);end=at(spec['duration_s']);expect_damage=job=='PF04C_POSTUR';observed=peak['max_D']>0
    report=dict(case=job,frames=T,nodes=N,edges=1004,transitions=T-1,prediction_rows=(T-1)*N,deck_sha256=spec['sha256'],source_odb=str(odbpath),component_labels=maps,status_duplicate_records_removed=duplicates,first_damage_bracket_s=[float(times[max(0,onset-1)]),float(times[onset])] if onset is not None else None,first_peak=peak,unload_valley=valley,final=end,first_peak_damage_expected=expect_damage,first_peak_damage_observed=observed,history_control_pass=(observed and valley['max_D']>=peak['max_D']-1e-7) if expect_damage else (not observed and valley['max_D']==0.),minimum_ip_D_increment=float(np.diff(D,axis=0).min()),minimum_dissipation_increment=float(np.diff(hs['ALLDMD'][:,1]).min()),persistence_MAE_Dmax=float(np.abs(np.diff(D.max(axis=2),axis=0)).mean()),limitations=['CZM reference, not spatial PF-CZM or fatigue.','ramp_s is first ramp duration; the complete command schedule is retained separately.','Prescribed future displacement is known; all future FE response arrays are targets or reference only.','History control checks first peak and unload valley; it is not a guarantee of correct contact/unloading behaviour.','Deck SHA verified at export, not independently recovered from the solver.'])
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(str(out/(job+'.npz')),**data);dump(out/(job+'.json'),report)
    for ext in ('sta','msg','dat','log'):
        p=solver/(job+'.'+ext)
        if p.exists(): (out/p.name).write_bytes(p.read_bytes())
    print(json.dumps(report,indent=2),flush=True);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','export']);p.add_argument('--root',default='.');p.add_argument('--source',type=Path);p.add_argument('--case',choices=list(CASES)+['all'],default='all');a=p.parse_args()
    base=Path(a.root).resolve();root=base/'results/PF_CZM_04C9C_K11'
    if a.action=='build':build(root,a.source or base/'results/PF_CZM_04C1_K11/models/PF04C_BASE_HR.inp');return
    plan=json.loads((root/'models/04C9C_plan.json').read_text());out=root/'exports';jobs=list(CASES) if a.case=='all' else [a.case]
    for j in jobs:export_case(root,plan,j,out)
    reports=[json.loads((out/(j+'.json')).read_text()) for j in CASES if (out/(j+'.json')).is_file() and (out/(j+'.npz')).is_file()]
    dump(out/'04C9C_manifest.json',dict(cases=reports,all_cases_exported=len(reports)==len(CASES),all_history_controls_pass=len(reports)==len(CASES) and all(r['history_control_pass'] for r in reports)))
    dest=root/'PF_CZM_04C9C_exports.zip';tmp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.write(root/'models/04C9C_plan.json','04C9C_plan.json')
        for f in sorted(out.iterdir()):
            if f.is_file():z.write(f,f.name)
    tmp.replace(dest);print('EXPORT COMPLETE:',dest)

if __name__=='__main__':main()
