"""Read-only K11 ODB extraction. Execute with abaqus python (Abaqus 2025)."""
import argparse, json, hashlib, tempfile, zipfile
from pathlib import Path
import numpy as np


def find_odb(root, job, preferred, override):
    if override:
        p=Path(override).resolve()
        if not p.is_file() or p.name.lower()!=(job+'.odb').lower():
            raise ValueError('Expected exact job filename '+job+'.odb: '+str(p))
        return p
    p=root/preferred/(job+'.odb')
    if p.is_file(): return p
    hits=sorted(root.rglob(job+'.odb'))
    if len(hits)!=1:
        raise ValueError('Expected one '+job+'.odb. Found: '+str(hits)+'. Use explicit --full-odb/--local-odb/--exterior-odb.')
    return hits[0]


def vec(v):
    a=np.asarray(v.dataDouble if str(v.precision)=='DOUBLE_PRECISION' else v.data,dtype=float).reshape(-1)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite ODB field')
    return a


def indices(field, a, desired, compact=None):
    names=[str(x).upper() for x in field.componentLabels]
    if len(names)==len(a) and all(x in names for x in desired):
        return [names.index(x) for x in desired],names,'explicit component labels'
    if compact and len(a)==3 and set(compact)==set(desired):
        return [compact.index(x) for x in desired],names,'user-confirmed compact component order'
    raise ValueError('Cannot identify '+str(desired)+' from labels '+str(names)+' width '+str(len(a)))


def ip_field(frame, inst, fieldname, labels, desired, compact=None):
    from abaqusConstants import INTEGRATION_POINT
    fld=frame.fieldOutputs[fieldname].getSubset(region=inst).getSubset(elementType='COH3D8')
    data={}; info=None
    for v in fld.values:
        if v.elementLabel not in labels: continue
        if v.position!=INTEGRATION_POINT: raise ValueError('Expected raw integration point data, not averaged nodal data')
        key=(int(v.elementLabel),int(v.integrationPoint))
        if key in data: raise ValueError('Duplicate cohesive integration point '+str(key))
        a=vec(v)
        if desired:
            idx,names,method=indices(fld,a,desired,compact)
            data[key]=a[idx]; info={'labels':names,'mapping':method,'requested':desired}
        else:
            if len(a)!=1: raise ValueError('Expected scalar '+fieldname)
            data[key]=a
    if {x[0] for x in data}!=labels: raise ValueError('Incomplete '+fieldname+' on cohesive elements')
    return data,info


def nodal(frame, inst, name, wanted):
    data={}
    for v in frame.fieldOutputs[name].getSubset(region=inst).values:
        n=int(v.nodeLabel)
        if n not in wanted: continue
        if n in data: raise ValueError('Duplicate nodal '+name+' '+str(n))
        a=vec(v)
        if len(a)!=3: raise ValueError('Expected 3D nodal vector')
        data[n]=a
    if set(data)!=wanted: raise ValueError('Missing nodal '+name+' labels: '+str(sorted(wanted-set(data))[:10]))
    return data


def export(path, job, step, role, manifest, out, compact):
    from odbAccess import openOdb
    expected=set(map(int,manifest['cohesive'])) if role=='FULL' else set(manifest['side_elements'][role])
    odb=openOdb(path=str(path),readOnly=True)
    try:
        candidates=[]
        for inst in odb.rootAssembly.instances.values():
            es={int(e.label):list(map(int,e.connectivity)) for e in inst.elements if e.type=='COH3D8'}
            if set(es)==expected: candidates.append((inst,es))
        if len(candidates)!=1: raise ValueError('Expected exactly one matching COH3D8 instance: '+str(path))
        inst,es=candidates[0]
        for e,c in es.items():
            if c!=manifest['cohesive'][str(e)]: raise ValueError('Connectivity mismatch at '+str(e))
        wanted={n for c in es.values() for n in c}; cut=set(manifest['cut_nodes']) if role!='FULL' else set()
        wanted|=cut
        xyz={int(n.label):np.asarray(n.coordinates,float) for n in inst.nodes if int(n.label) in wanted}
        if set(xyz)!=wanted or any(np.max(np.abs(xyz[n]-manifest['nodes'][str(n)]))>1e-5 for n in wanted):
            raise ValueError('ODB coordinates do not match archived K11 input')
        frames=odb.steps[step].frames
        times=np.array([float(f.frameValue) for f in frames]); end=manifest['full_end_s'] if role=='FULL' else manifest['replay_end_s']
        if len(times)<40 or abs(times[0])>1e-9 or np.any(np.diff(times)<=0) or abs(times[-1]-end)>2e-7:
            raise ValueError('Incomplete or unexpected frame history: '+str(path)+' '+str(times[[0,-1]]))
        if role!='FULL' and (len(times)!=len(manifest['pair_times_s']) or np.max(np.abs(times-manifest['pair_times_s']))>2e-7):
            raise ValueError('Replay times differ from R5G_B2C plan')
        labels=sorted(expected); cn=sorted(cut); keys=None; stress=[]; u=[]; rf=[]; strain=[]; damage=[]; source=None; mapping=None; opt_damage=None
        for j,frame in enumerate(frames):
            vals,info=ip_field(frame,inst,'S',expected,['S33','S13','S23'],compact)
            ks=sorted(vals)
            if keys is None: keys=ks; mapping=info
            if ks!=keys or info!=mapping: raise ValueError('Changed integration-point mapping at frame '+str(j))
            stress.append([vals[k] for k in keys])
            # Actual nominal strain may not have been requested in the healthy input.
            if j==0:
                source=next((n for n in ('E','NE','LE') if n in frame.fieldOutputs and len(frame.fieldOutputs[n].getSubset(region=inst).getSubset(elementType='COH3D8').values)>0),None)
                opt_damage='SDEG' in frame.fieldOutputs and len(frame.fieldOutputs['SDEG'].getSubset(region=inst).getSubset(elementType='COH3D8').values)>0
            if source:
                ss,_=ip_field(frame,inst,source,expected,[source+'33',source+'13',source+'23'])
                if sorted(ss)!=keys: raise ValueError('Nominal strain IP mismatch')
                strain.append([ss[k] for k in keys])
            if opt_damage:
                dd,_=ip_field(frame,inst,'SDEG',expected,None)
                if sorted(dd)!=keys: raise ValueError('Damage IP mismatch')
                damage.append([dd[k][0] for k in keys])
            uu=nodal(frame,inst,'U',wanted); u.append([uu[n] for n in sorted(wanted)])
            if cut: rr=nodal(frame,inst,'RF',cut); rf.append([rr[n] for n in cn])
            if j%20==0 or j==len(frames)-1: print(role,'frame',j+1,'/',len(frames),flush=True)
        # Do not claim a missing SDEG output is measured zero damage.
        arrays=dict(times_s=times,ip_keys=np.asarray(keys,int),traction_MPa=np.asarray(stress),node_labels=np.asarray(sorted(wanted),int),U_mm=np.asarray(u),cut_labels=np.asarray(cn,int),cut_RF_N=np.asarray(rf))
        if source: arrays['nominal_strain']=np.asarray(strain)
        if opt_damage: arrays['SDEG']=np.asarray(damage)
        np.savez_compressed(str(out/(role+'.npz')),**arrays)
        meta=dict(job=job,role=role,step=step,odb=str(path),instance=inst.name,frames=len(times),cohesive_elements=len(labels),integration_points=len(keys),stress_mapping=mapping,nominal_strain_field=source,SDEG_available=bool(opt_damage),mesh_matches_manifest=True)
        (out/(role+'.json')).write_text(json.dumps(meta,indent=2))
        print(role,'exported',len(labels),'elements,',len(keys),'integration points')
    finally: odb.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',default='.');ap.add_argument('--batch',choices=['full','pair','all'],default='all');ap.add_argument('--full-odb');ap.add_argument('--local-odb');ap.add_argument('--exterior-odb');ap.add_argument('--compact-stress-order',help='Use only if Abaqus field metadata is ambiguous and order verified: S33,S13,S23');a=ap.parse_args()
    root=Path(a.root).resolve(); dest=root/'results/PF_CZM_04A_K11'; inp=dest/'inputs'; m=json.loads((inp/'K11_04A_manifest.json').read_text());deck=inp/(m['full_job']+'.inp')
    if hashlib.sha256(deck.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=m['source_input_sha256']: raise ValueError('Archived healthy deck hash mismatch')
    compact=a.compact_stress_order.upper().split(',') if a.compact_stress_order else None
    if compact is not None and sorted(compact)!=sorted(['S33','S13','S23']):raise ValueError('Invalid compact order')
    jobs=[]
    if a.batch in ('full','all'): jobs.append(('FULL',m['full_job'],m['full_step'],'results/H5C9I_D10P_R5F_B2B/solver',a.full_odb))
    if a.batch in ('pair','all'):
        for role,override in [('LOCAL',a.local_odb),('EXTERIOR',a.exterior_odb)]:
            j=m['pair_jobs'][role];jobs.append((role,j['job'],j['step'],'results/H5C9I_D10P_R5G_B2C/solver',override))
    paths=[find_odb(root,j,p,o) for _,j,_,p,o in jobs]
    output=dest/('PF04A_'+a.batch+'_exports.zip'); tmp=output.with_suffix('.tmp')
    if output.exists(): raise FileExistsError('Output exists; rename it first: '+str(output))
    with tempfile.TemporaryDirectory(dir=str(dest)) as td:
        td=Path(td)
        for (role,j,s,_,_),path in zip(jobs,paths):export(path,j,s,role,m,td,compact)
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in td.iterdir():z.write(f,f.name)
            for f in inp.glob('*.json'):z.write(f,'inputs/'+f.name)
            for f in inp.glob('*.csv'):z.write(f,'inputs/'+f.name)
        tmp.replace(output)
    print('EXPORT COMPLETE:',output)
if __name__=='__main__':main()
