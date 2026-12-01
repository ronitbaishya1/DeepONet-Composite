"""Read completed K11 Explicit ODBs without changing them. Abaqus 2025 Python."""
import argparse,json,hashlib,re,zipfile,tempfile
from pathlib import Path
import numpy as np
from PF_CZM_04A_export import ip_field,nodal,vec

ENERGY=('ALLIE','ALLKE','ALLAE','ALLSE','ALLWK','ALLVD','ALLFD','ALLPW','ALLCW','ALLMW','ETOTAL','ALLDMD')
def history(step,required,roller=None):
    candidates=[]
    for name,reg in step.historyRegions.items():
        if all(k in reg.historyOutputs for k in required):
            if roller is not None:
                # Nodal history region names end in .<node label>.
                if not re.search(r'\.'+str(roller)+r'$',str(name)):continue
            candidates.append((name,reg))
    if len(candidates)!=1:raise ValueError('Ambiguous history '+str(required)+' candidates '+str([v[0] for v in candidates]))
    name,reg=candidates[0]; result={}
    for k in (required if roller is not None else ENERGY):
        if k in reg.historyOutputs:
            a=np.asarray(reg.historyOutputs[k].data,float)
            if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or np.any(np.diff(a[:,0])<=0):raise ValueError('Bad history '+k)
            result[k]=a
    return result,str(name)

def read_job(job,root,plan,out,full_nodal):
    from odbAccess import openOdb
    spec=plan['jobs'][job]; mesh=plan['mesh'][str(spec['nz'])]; co={int(k):v for k,v in mesh['coh_connectivity'].items()}; xyz={int(k):v for k,v in mesh['coh_nodes'].items()}; wanted=set(xyz)
    solver=root/'solver'; odbpath=solver/(job+'.odb'); model=root/'models'/(job+'.inp')
    if hashlib.sha256(model.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=spec['sha256']:raise ValueError('Model deck hash mismatch '+job)
    if not odbpath.is_file() or (solver/(job+'.lck')).exists():raise ValueError('Missing/locked ODB '+job)
    sta=solver/(job+'.sta'); status=sta.read_text(errors='replace') if sta.exists() else ''
    if not re.search(r'(ANALYSIS HAS COMPLETED SUCCESSFULLY|ANALYSIS COMPLETED SUCCESSFULLY|THE ANALYSIS HAS COMPLETED SUCCESSFULLY)',status,re.I):raise ValueError('Missing successful completion in '+str(sta))
    odb=openOdb(path=str(odbpath),readOnly=True)
    try:
        matches=[]
        for inst in odb.rootAssembly.instances.values():
            elems={int(e.label):list(map(int,e.connectivity)) for e in inst.elements if e.type=='COH3D8'}
            if elems==co:matches.append(inst)
        if len(matches)!=1:raise ValueError('Mesh does not match plan '+job)
        inst=matches[0];coords={int(n.label):np.asarray(n.coordinates,float) for n in inst.nodes if int(n.label) in wanted}
        if set(coords)!=wanted or max(np.max(np.abs(coords[k]-xyz[k])) for k in wanted)>1e-5:raise ValueError('Coordinates mismatch')
        step=odb.steps[spec['step']]; frames=step.frames; times=np.asarray([f.frameValue for f in frames],float)
        if len(times)<100 or abs(times[0])>1e-9 or abs(times[-1]-spec['duration_s'])>2e-7 or np.any(np.diff(times)<=0):raise ValueError('Incomplete time history '+job)
        h,hn=history(step,('U2','RF2'),spec['rp_load']);en,enn=history(step,('ALLIE','ALLKE','ALLWK','ETOTAL'))
        if spec['strength_scale'] and 'ALLDMD' not in en:raise ValueError('Missing ALLDMD for damaged job')
        keys=None; ss=[]; eps=[]; dd=[]; qc=[]; uu=[]; statuses=[]; maps={}; allu=[]; allv=[]; bulklabels=sorted(int(n.label) for n in inst.nodes if int(n.label)<=mesh['nodes']); use_bulk=full_nodal and job in ('PF04C_HEALTHY','PF04C_BASE')
        if len(bulklabels)!=mesh['nodes']:raise ValueError('Beam node count mismatch')
        for j,f in enumerate(frames):
            for name,components,target in [('S',['S33','S13','S23'],ss),('LE',['LE33','LE13','LE23'],eps)]:
                vals,info=ip_field(f,inst,name,set(co),components)
                kk=sorted(vals)
                if keys is None:keys=kk
                if kk!=keys:raise ValueError('IP mismatch '+name)
                if name in maps and maps[name]!=info:raise ValueError('Field labels changed')
                maps[name]=info;target.append([vals[k] for k in keys])
            if spec['strength_scale']:
                for name,target in [('SDEG',dd)]:
                    v,_=ip_field(f,inst,name,set(co),None)
                    if sorted(v)!=keys:raise ValueError('IP mismatch '+name)
                    target.append([v[k][0] for k in keys])
                # Explicit exposes DMICRTMAXVAL rather than the Standard QUADSCRT field.
                # This diagnostic is optional; the independently calculated trial Q remains available.
                if 'DMICRTMAXVAL' in f.fieldOutputs:
                    try:
                        v,_=ip_field(f,inst,'DMICRTMAXVAL',set(co),None)
                        qc.append([v[k][0] for k in keys] if sorted(v)==keys else None)
                    except (ValueError,KeyError):qc.append(None)
                else:qc.append(None)
                if 'STATUS' not in f.fieldOutputs:raise ValueError('Missing STATUS')
                v=f.fieldOutputs['STATUS'].getSubset(region=inst).getSubset(elementType='COH3D8'); st={}
                for a in v.values:
                    if int(a.elementLabel) in co:st.setdefault(int(a.elementLabel),[]).append(float(vec(a)[0]))
                if set(st)!=set(co):raise ValueError('Incomplete STATUS')
                statuses.append([min(st[k]) for k in sorted(co)])
            u=nodal(f,inst,'U',wanted);uu.append([u[k] for k in sorted(wanted)])
            if use_bulk:
                for name,target in [('U',allu),('V',allv)]:
                    v=nodal(f,inst,name,set(bulklabels));target.append([v[k] for k in bulklabels])
            if j%20==0:print(job,j+1,'/',len(frames),flush=True)
        if len(keys)!=4*len(co):raise ValueError('Expected four IP per COH3D8')
        arrays=dict(times_s=times,ip_keys=np.array(keys,int),traction_MPa=np.array(ss),nominal_separation_mm=np.array(eps)*plan['T0_mm'],node_labels=np.array(sorted(wanted)),U_mm=np.array(uu),labels=np.array(sorted(co)),centers_xz_mm=np.array([mesh['centers_xz'][str(k)] for k in sorted(co)]),area_mm2=np.full(len(co),mesh['area_mm2']))
        if spec['strength_scale']:
            arrays.update(SDEG=np.array(dd),STATUS=np.array(statuses))
            if len(qc)==len(times) and all(v is not None for v in qc):arrays['DMICRTMAXVAL']=np.array(qc)
        if use_bulk:arrays.update(beam_node_labels=np.array(bulklabels),beam_U_mm=np.asarray(allu,np.float32),beam_V_mm_s=np.asarray(allv,np.float32))
        for k,v in {**h,**en}.items():arrays['hist_'+k]=v
        np.savez_compressed(str(out/(job+'.npz')),**arrays)
        meta={'job':job,'step':spec['step'],'frames':len(times),'source_odb':str(odbpath),'mesh_verified':True,'input_sha256':spec['sha256'],'history_region':hn,'energy_region':enn,'component_mapping':maps,'complete_status_log':True,'bulk_nodal_export':use_bulk}
        (out/(job+'.json')).write_text(json.dumps(meta,indent=2))
        for ext in ('sta','dat','msg','log'):
            f=solver/(job+'.'+ext)
            if f.exists(): (out/f.name).write_bytes(f.read_bytes())
        print(job,'exported',len(keys),'IP',flush=True)
    finally:odb.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--batch',choices=['main','sensitivity','refinement','all'],default='all');p.add_argument('--full-nodal',action='store_true');a=p.parse_args()
    root=Path(a.root).resolve()/'results/PF_CZM_04C_K11';plan=json.loads((root/'models/plan.json').read_text()); groups={'main':['PF04C_HEALTHY','PF04C_BASE'],'sensitivity':['PF04C_S80','PF04C_S120','PF04C_SLOW'],'refinement':['PF04C_Z8_HEALTHY','PF04C_Z8']};jobs=list(plan['jobs']) if a.batch=='all' else groups[a.batch];dest=root/('PF04C_'+a.batch+'_exports.zip');temp=dest.with_suffix('.tmp')
    if dest.exists():raise FileExistsError('Rename old export before rerunning '+str(dest))
    with tempfile.TemporaryDirectory(dir=str(root)) as td:
        out=Path(td)
        for j in jobs:read_job(j,root,plan,out,a.full_nodal)
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(root/'models/plan.json','plan.json')
            for f in out.iterdir():z.write(f,f.name)
        temp.replace(dest)
    print('EXPORT COMPLETE',dest)
if __name__=='__main__':main()
