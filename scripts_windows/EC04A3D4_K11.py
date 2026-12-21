"""Abaqus Python 3. Extract element-side forces on candidate POSTUR cuts.
Keep scripts and results together under ODBS. No Abaqus import until main().
NFORC is stored with the Abaqus/Explicit sign, on the global axes. This is a
full-model reference trace, not a residual of two independently solved regions.
"""
import argparse, csv, hashlib, json, re, time, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'results' / 'EC04A3D4_K11'
REF = ROOT / 'models' / 'reference'
HASHES = {'mesh.npz': '82ffa022c7cd62bb59ca0b09c13c7e0c19072aa31730023fa024d66c6f72f5b9', 'POSTUR.npz': '0306f7bb3f0e6631673db35410f12baceeb9d9a64bcfbb640127ea8debc1b2b2', 'solid_masks.npz': 'a94895b2910e195d50bf0af6db1dcb575fa0c45b622ac5c30343edcf64a19ba8', 'D4_POSTUR.inp': '2fbd2b64a8074036ea081b8e0a40157c24b9af770009e54889353793fc4a4697'}
CANDIDATES = ['archive__GRAPH','xy__fixed','xy1080__graph_ec','xy1080__point',
              'xy1080__lag','xy1512__lag','xy1512__graph','xy1512__fixed']

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def getdata(v):
    return v.dataDouble if 'DOUBLE' in str(v.precision) else v.data

def spec():
    with np.load(str(REF/'mesh.npz'),allow_pickle=False) as z:
        conn,xyz=z['conn'],z['xyz']
    with np.load(str(REF/'POSTUR.npz'),allow_pickle=False) as z:
        times=z['times']
        ref=np.concatenate([z['current'][:1,:,1],z['truth'][:,:,1]])
    with np.load(str(REF/'solid_masks.npz'),allow_pickle=False) as z:
        masks={k:np.unpackbits(z['POSTUR__'+k],axis=1).astype(bool) for k in CANDIDATES}
    faces={}
    for e,c in enumerate(conn[:9216]):
        for f in (c[:4],c[4:]):
            faces[tuple(sorted(f))]=e
    support=np.array([[faces[tuple(sorted(f))] for f in c.reshape(2,4)] for c in conn[9216:]])
    for k,selected in masks.items():
        a,b=selected[:,support].transpose(2,0,1)
        need(np.array_equal(a,b),'Cohesive pair separated '+k)
        masks[k]=np.hstack((selected,a))
    return conn,xyz,times,ref,masks

def prepare_lookup(conn):
    # Distinguish element-node entries even when multiple elements share a node.
    stride=int(conn.max()+1)
    code=((1+np.arange(len(conn),dtype=np.int64))[:,None]*stride+conn).ravel()
    perm=np.argsort(code)
    return stride,code[perm],perm

def reorder(labels,nodes,lookup):
    stride,keys,perm=lookup
    values=np.asarray(labels,dtype=np.int64)*stride+np.asarray(nodes,dtype=np.int64)
    order=np.argsort(values)
    need(np.array_equal(values[order],keys),
         'Incomplete or duplicate element-node forces. Check NFORC for solids and cohesive elements.')
    inverse=np.empty_like(perm)
    inverse[perm]=order
    return inverse

def read_forces(frame,inst,lookup):
    from abaqusConstants import ELEMENT_NODAL
    fields=frame.fieldOutputs
    if 'NFORC' in fields:
        names=['NFORC']
    elif all('NFORC'+str(i) in fields for i in [1,2,3]):
        names=['NFORC1','NFORC2','NFORC3']
    else:
        raise ValueError('No NFORC. Retain the solver warnings and check element output support.')
    parts=[]
    for key in names:
        field=fields[key].getSubset(region=inst)
        els,nodes,val=[],[],[]
        for v in field.values:
            need(v.position==ELEMENT_NODAL,'Expected unaveraged element-nodal forces')
            els.append(v.elementLabel)
            nodes.append(v.nodeLabel)
            val.append(getdata(v))
        idx=reorder(els,nodes,lookup)
        parts.append(np.asarray(val,dtype=float).reshape(len(idx),-1)[idx])
    data=np.column_stack(parts)
    need(data.shape==(len(lookup[1]),3) and np.isfinite(data).all(),'Invalid NFORC vectors')
    return data.reshape(-1,8,3)

def read_nodes(frame,inst,nn):
    result={}
    for label in ['U','V','A']:
        value=np.full((nn+1,3),np.nan)
        for v in frame.fieldOutputs[label].getSubset(region=inst).values:
            if 1<=v.nodeLabel<=nn:
                value[v.nodeLabel]=np.asarray(getdata(v)).reshape(-1)[:3]
        need(np.isfinite(value[1:]).all(),'Missing nodal data '+label)
        result[label]=value
    return result

def read_damage(frame,inst):
    mat=np.full((576,4),np.nan)
    for v in frame.fieldOutputs['SDEG'].getSubset(region=inst).values:
        if 9217<=v.elementLabel<=9792:
            ip=int(v.integrationPoint)-1
            need(0<=ip<4 and np.isnan(mat[v.elementLabel-9217,ip]),'Invalid SDEG location')
            mat[v.elementLabel-9217,ip]=float(np.asarray(getdata(v)).reshape(-1)[0])
    need(np.isfinite(mat).all(),'Incomplete cohesive SDEG')
    return mat

def assemble(conn,local,raw):
    # Membership uses connectivity only. Nodes shared at an edge also belong to the cut.
    count=int(conn.max()+1)
    nl=conn[local].ravel()
    nr=conn[~local].ravel()
    cut=np.flatnonzero((np.bincount(nl,minlength=count)>0)&(np.bincount(nr,minlength=count)>0))
    def side(nodes,vec):
        v=vec.reshape(-1,3)
        return np.stack([np.bincount(nodes,weights=v[:,i],minlength=count)[cut] for i in range(3)],axis=1)
    return cut,side(nl,raw[local]),side(nr,raw[~local])

def restrict(conn,local,raw0,raw1):
    cut,f0,g0=assemble(conn,local,raw0)
    _,f1,g1=assemble(conn,local,raw1)
    return cut,np.stack([f0,f1]),np.stack([g0,g1])

def loadframe(frame,inst,lookup,nn):
    return read_nodes(frame,inst,nn),read_forces(frame,inst,lookup),read_damage(frame,inst)

def export(odb,out):
    conn,xyz,times,ref,masks=spec()
    matches=[]
    for inst in odb.rootAssembly.instances.values():
        if len(inst.elements)==len(conn):
            matches.append(inst)
    need(len(matches)==1,'Could not uniquely identify the K11 specimen')
    inst=matches[0]
    for e in inst.elements:
        need(1<=e.label<=9792 and np.array_equal(e.connectivity,conn[e.label-1]),'Connectivity mismatch')
        need(e.type==('C3D8I' if e.label<=9216 else 'COH3D8'),'Element type mismatch')
    seen=set()
    for n in inst.nodes:
        if 1<=n.label<=13050:
            need(np.allclose(n.coordinates,xyz[n.label],rtol=0,atol=3e-5),'Coordinates mismatch')
            seen.add(n.label)
    need(len(seen)==13050,'Incomplete nodes')
    need(len(odb.steps)==1,'Expected one POSTUR step')
    step=odb.steps[list(odb.steps.keys())[0]]
    t=np.array([f.frameValue for f in step.frames])
    need(t.shape==times.shape and np.max(abs(t-times))<2.e-6,'Time grid mismatch, no implicit interpolation')
    lookup=prepare_lookup(conn)
    n0,f0,d0=loadframe(step.frames[0],inst,lookup,13050)
    # Retain the entire solid displacement field for subsequent interior reconstruction.
    # Axis order is frame, node label minus 1, global component. Excludes rollers.
    disp=np.lib.format.open_memmap(str(out/'U_full_mm.npy'),mode='w+',dtype='float32',
                                   shape=(len(t),13050,3))
    disp[0]=n0['U'][1:]
    err=[float(np.max(np.abs(d0.max(1)-ref[0])))]
    history=[d0]
    rows=[]
    for i in range(1,len(t)):
        n1,f1,d1=loadframe(step.frames[i],inst,lookup,13050)
        disp[i]=n1['U'][1:]
        history.append(d1)
        err.append(float(np.max(np.abs(d1.max(1)-ref[i]))))
        for name,policy in masks.items():
            mask=policy[i-1]
            cut,left,right=restrict(conn,mask,f0,f1)
            folder=out/name
            folder.mkdir(exist_ok=True)
            values={k:np.stack([n0[k][cut],n1[k][cut]]) for k in n0}
            np.savez_compressed(str(folder/('step_%03d.npz'%i)),times_s=t[i-1:i+1],
                                cut_labels=cut,fe_elements=np.flatnonzero(mask)+1,
                                NFORC_FE_N=left,NFORC_other_N=right,**values)
            rows.append(dict(step=i,time_s=float(t[i]),policy=name,cut_nodes=len(cut),
                             NFORC_FE_rms_N=float(np.sqrt(np.mean(left[1]**2))),
                             NFORC_other_rms_N=float(np.sqrt(np.mean(right[1]**2))),
                             delta_other_rms_N=float(np.sqrt(np.mean((right[1]-right[0])**2))),
                             sum_NFORC_rms_N=float(np.sqrt(np.mean((left[1]+right[1])**2))),
                             max_Dmax_difference=err[-1]))
        if i%10==0:
            print('Exported',i,'of',len(t)-1)
        n0,f0=n1,f1
    disp.flush()
    np.savez_compressed(str(out/'damage.npz'),times_s=t,element_labels=np.arange(9217,9793),
                        SDEG_ip=np.array(history))
    histories={}
    for key,region in step.historyRegions.items():
        for label in ['U2','RF2','ALLDMD','ALLIE','ALLKE','ALLAE','ALLWK','ETOTAL']:
            if label in region.historyOutputs and (label not in ['U2','RF2'] or '13244' in key):
                need(label not in histories,'Ambiguous history '+label)
                histories[label]=np.asarray(region.historyOutputs[label].data)
    need(all(k in histories for k in ['U2','RF2','ALLDMD']),'Missing roller or energy history')
    np.savez_compressed(str(out/'histories.npz'),**histories)
    info=dict(model='K11 POSTUR conventional CZM',frames=len(t),policies=CANDIDATES,
              reference_max_abs_Dmax_difference=max(err),time_offset_max_s=float(max(abs(t-times))),
              scope='Full-model internal force contributions with Explicit NFORC sign. '
                    'Their sum may contain dynamic and external contributions. '
                    'This does not test hybrid equilibrium or speedup. Inspect damage drift before reuse.')
    (out/'summary.json').write_text(json.dumps(info,indent=2))
    with (out/'cut_metrics.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with zipfile.ZipFile(str(out/'D4_cut_summary.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['summary.json','cut_metrics.csv','histories.npz']:
            z.write(str(out/name),name)


def preflight():
    for name,expected in HASHES.items():
        p=(ROOT/'models' if name.endswith('.inp') else REF)/name
        need(p.is_file(),'Missing '+str(p))
        data=p.read_bytes()
        if name.endswith('.inp'):
            data=data.replace(b'\r\n',b'\n')
        need(hashlib.sha256(data).hexdigest()==expected,'File differs from D4 package '+str(p))
    conn,xyz,t,ref,masks=spec()
    need(len(t)==229 and conn.shape==(9792,8) and ref.shape==(229,576),'POSTUR mesh/time grid')
    for name,a in masks.items():
        need(a.shape==(228,9792),'Bad mask '+name)
    for d in ['solver','exports']:
        (ROOT/d).mkdir(parents=True,exist_ok=True)
    print('PASS: POSTUR inputs, 229 frames, 8 cut schedules')
    print('Case folder',str(ROOT))
    print('Solver folder',str(ROOT/'solver'))
    if (ROOT/'solver'/'D4_POSTUR.odb').exists():
        print('An ODB already exists. Check completion before submitting another analysis.')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    preflight()
    if args.check:
        return
    from odbAccess import openOdb
    path=ROOT/'solver'/'D4_POSTUR.odb'
    need(path.is_file(),'Missing '+str(path))
    need(not path.with_suffix('.lck').exists(),'ODB still locked')
    sta=path.with_suffix('.sta')
    need(sta.is_file() and re.search('ANALYSIS (HAS )?COMPLETED SUCCESSFULLY',
         sta.read_text(errors='replace'),re.I),'Check solver completion in '+str(sta))
    stamp=time.strftime('%Y%m%d_%H%M%S')
    out=ROOT/'exports'/('POSTUR_'+stamp)
    out.mkdir(exist_ok=False)
    odb=openOdb(path=str(path),readOnly=True)
    try:
        export(odb,out)
    except Exception as exc:
        details=dict(error=str(exc),steps={})
        for key,step in odb.steps.items():
            details['steps'][key]=dict(frames=len(step.frames),
                first=list(step.frames[0].fieldOutputs.keys()) if len(step.frames) else [],
                last=list(step.frames[-1].fieldOutputs.keys()) if len(step.frames) else [])
        failure=out/'fields_error.json'
        failure.write_text(json.dumps(details,indent=2))
        print('Diagnostic saved at',str(failure))
        raise
    finally:
        odb.close()
    target=ROOT/'EC04A3D4_exports.zip'
    if target.exists():
        target=ROOT/('EC04A3D4_exports_'+stamp+'.zip')
    with (out/'D4_cut_summary.zip').open('rb') as src,target.open('xb') as dst:
        import shutil
        shutil.copyfileobj(src,dst)
    print('Send this ZIP',str(target))

if __name__=='__main__':
    main()
