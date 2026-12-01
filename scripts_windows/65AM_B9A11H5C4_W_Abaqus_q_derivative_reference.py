# -*- coding: utf-8 -*-
"""H5-C4 Windows: Abaqus TRUE inner-subdomain reaction q-derivatives.

Reuses the trusted 65V C3D8R mesh/orientation/material generator in
scripts/65AM_B9A3_W_reference_NO.py; does NOT modify it or the B9 anchor.
Reads the existing frozen H5-C2 pilot q manifest and creates only FOUR jobs:
q06+/-, inner_left; q15+/-, inner_right. The opposite inner-subdomain is
independent at fixed prescribed q and need not be rerun.

Windows CMD from ODBS root:
  abaqus python scripts\\65AM_B9A11H5C4_W_Abaqus_q_derivative_reference.py --stage selftest
  abaqus python scripts\\65AM_B9A11H5C4_W_Abaqus_q_derivative_reference.py --stage check
  abaqus python scripts\\65AM_B9A11H5C4_W_Abaqus_q_derivative_reference.py --stage generate
  cd H5_C4_ODB
  abaqus job=H5C4_q06_minus_inner_left input=H5C4_q06_minus_inner_left.inp cpus=4 interactive
  ... other 3 jobs listed in chat ...
  cd ..
  abaqus python scripts\\65AM_B9A11H5C4_W_Abaqus_q_derivative_reference.py --stage verify
  abaqus python scripts\\65AM_B9A11H5C4_W_Abaqus_q_derivative_reference.py --stage extract
  abaqus python scripts\\65AM_B9A11H5C4_W_Abaqus_q_derivative_reference.py --stage package
"""
from __future__ import print_function
import argparse, hashlib, importlib.util, json, shutil, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = ROOT/'H5_C2_probes'/'pilot01'/'manifest.json'
ANCHOR = ROOT/'B9_anchor'/'B9_65V_anchor.npz'
JOB_DIR = ROOT/'H5_C4_ODB'
OUT = ROOT/'H5_C4_exports'
NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
FACES={'inner_left':('left_inner','center_left'), 'inner_right':('center_right','right_inner')}
EXPECTED=(6,15)
STAGE=('selftest','check','generate','verify','extract','package')

def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def load_json(p):return json.loads(Path(p).read_text())

def slices():
    k=0; d={}
    for name,n in zip(NAMES,COUNTS):d[name]=slice(k,k+n); k+=n
    assert k==26
    return d

def b9a3_module():
    p=HERE/'65AM_B9A3_W_reference_NO.py'
    if not p.is_file():raise FileNotFoundError('Required prior script is missing: '+str(p))
    spec=importlib.util.spec_from_file_location('h5c4_trusted_b9a3',str(p))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def job_id(pr):
    region='inner_left' if int(pr['q_index_0based'])==6 else 'inner_right'
    return 'H5C4_'+pr['id']+'_'+region,region

def validate_probes(m,anchor,anchash):
    if m.get('stage')!='H5-C2-plan' or m.get('anchor_sha256')!=anchash:
        raise ValueError('Wrong C2 plan or 65V anchor SHA')
    if m.get('model_variant')!='trained_B5' or list(m.get('indices_0based',[]))!=list(EXPECTED):
        raise ValueError('Only frozen q[6],q[15] H5-C2 pilot is allowed')
    delta=float(m['delta_q_normalized'])
    if abs(delta-.01)>1e-12:raise ValueError('Wrong pilot q step, expected 0.01')
    q0=np.asarray(m['q_base_normalized'],float)
    if q0.shape!=(26,):raise ValueError('Wrong q shape')
    if not np.allclose(m['material_MPa'],anchor['material'],atol=1e-9,rtol=0):
        raise ValueError('Wrong material in C2 plan')
    with np.load(str(ANCHOR),allow_pickle=False) as z:
        scale=np.asarray(z['c_scale'],float)
        if scale.shape!=(26,) or not np.isfinite(scale).all() or (scale<=0).any():
            raise ValueError('Invalid physical 65V coefficient scales')
        ca=np.concatenate([np.asarray(anchor['c_'+name] if 'c_'+name in anchor else anchor[name]['coeff'],float) for name in NAMES])
        if not np.allclose(q0*scale,ca,atol=1e-8,rtol=1e-6):
            raise ValueError('C2 normalized q baseline != original 65V physical PCA coefficients')
    expected_names={'q06_minus','q06_plus','q15_minus','q15_plus'}
    probes=m.get('probes',[])
    if len(probes)!=4 or {p['id'] for p in probes}!=expected_names:
        raise ValueError('Expected exactly four q6/q15 +/- probes')
    for pr in probes:
        idx=int(pr['q_index_0based']);sign=int(pr['sign']);qq=np.asarray(pr['q_normalized'],float)
        if idx not in EXPECTED or sign not in (-1,1):raise ValueError('Bad index/sign')
        v=q0.copy();v[idx]+=sign*delta
        if qq.shape!=(26,) or not np.allclose(v,qq,atol=1e-12,rtol=0):
            raise ValueError('Probe q is not frozen +/- .01: '+pr['id'])
        if pr['id']!='q%02d_%s'%(idx,'plus' if sign==1 else 'minus'):
            raise ValueError('Probe ID does not match sign/index')
    return probes,scale

def load():
    if not PLAN.is_file():raise FileNotFoundError('Copy old H5_C2_probes\\pilot01\\manifest.json to Windows: '+str(PLAN))
    m=load_json(PLAN);b=b9a3_module();anchor,ahash=b.anchor()
    probes,scale=validate_probes(m,anchor,ahash)
    return m,b,anchor,ahash,probes,scale

def scenario(original,pr,scale):
    """Restore physical c=q_norm*c_scale, applying ONLY one q perturbation."""
    d=dict(original)
    sl=slices()
    q=np.asarray(pr['q_normalized'],float)
    for name in NAMES:
        z=dict(original[name]);z['coeff']=(q*scale)[sl[name]].copy()
        z['u']=(np.asarray(z['mean'],float).reshape(-1)+np.asarray(z['basis'],float).dot(z['coeff'])).reshape(112,3)
        d[name]=z
    return d

def expected_jobs(probes):return [(p,)+job_id(p) for p in probes]

def selftest():
    fake={name:{'mean':np.zeros(336),'basis':np.zeros((336,k)), 'coeff':np.ones(k)} for name,k in zip(NAMES,COUNTS)}
    for name,k in zip(NAMES,COUNTS):
        fake[name]['basis'][:k,:]=np.eye(k)
    q=np.zeros(26);q[6]=.01;q[15]=-.01
    d=scenario(fake,{'q_normalized':q.tolist()},np.ones(26))
    assert d['left_inner']['coeff'][2]==.01
    assert d['center_right']['coeff'][2]==-.01
    assert d['left_outer']['coeff'].sum()==0
    assert sum(COUNTS)==26
    print('H5-C4 WINDOWS SELFTEST PASS | fixed physical PCA q conversion | 4 perturbed jobs')

def generate(m,b,anch,ahash,probes,scale):
    if not JOB_DIR.is_dir():raise FileNotFoundError('Create folder first: '+str(JOB_DIR))
    cases=expected_jobs(probes)
    for pr,jid,region in cases:
        if any((JOB_DIR/(jid+ext)).exists() for ext in ('.inp','.odb','.sta')):
            raise FileExistsError('Existing C4 job protected; will not regenerate '+jid)
    for pr,jid,region in cases:
        temp=JOB_DIR/('_tmp_'+pr['id'])
        if temp.exists():raise FileExistsError('Temporary input folder already exists: '+str(temp))
        temp.mkdir()
        try:
            d=scenario(anch,pr,scale)
            if not np.allclose(d['material'],anch['material'],rtol=0,atol=0):raise RuntimeError('Material drift')
            b.grid(d,region)
            previous=b.INP_DIR
            try:
                b.INP_DIR=temp
                generated=b.write_input(region,d,ahash)
            finally:b.INP_DIR=previous
            src=temp/('B9A3_'+region+'.inp');target=JOB_DIR/(jid+'.inp')
            if target.exists():raise FileExistsError(str(target))
            shutil.move(str(src),str(target))
            print('GENERATED',target,'SHA256',sha(target)[:16])
        finally:
            if temp.is_dir() and not list(temp.iterdir()):temp.rmdir()
    print('H5-C4 GENERATE PASS | four ONLY; run Abaqus jobs from H5_C4_ODB')

def verify(probes):
    jobs=[]
    for pr,jid,region in expected_jobs(probes):
        paths={ext:JOB_DIR/(jid+ext) for ext in ('.inp','.odb','.sta')}
        for ext,path in paths.items():
            if not path.is_file():raise FileNotFoundError(jid+' missing '+ext+': '+str(path))
        if 'COMPLETED SUCCESSFULLY' not in paths['.sta'].read_text(errors='ignore').upper():
            raise RuntimeError('Abaqus STA not successful: '+jid)
        jobs.append((pr,jid,region,paths))
    return jobs

def extract_one(b,anch,pr,scale,jid,region,paths):
    from odbAccess import openOdb
    d=scenario(anch,pr,scale)
    desc=b.grid(d,region)
    odb=openOdb(path=str(paths['.odb'].resolve()),readOnly=True)
    try:
        if 'Loading' not in odb.steps:raise RuntimeError(jid+' Loading step missing')
        frame=odb.steps['Loading'].frames[-1]
        if abs(float(frame.frameValue)-1.)>1e-7:raise RuntimeError(jid+' incomplete time')
        for f in ('U','RF','S','LE'):
            if f not in frame.fieldOutputs:raise RuntimeError(jid+' missing field '+f)
        inst=b.get_instance(odb)
        coords={int(n.label):np.asarray(n.coordinates,float) for n in inst.nodes}
        if len(coords)!=1008:raise RuntimeError(jid+' expected exactly 1008 C3D8R nodes')
        fields={}
        for key in ('U','RF'):
            fields[key]={int(v.nodeLabel):np.asarray(v.data,float).reshape(-1)[:3]
                        for v in frame.fieldOutputs[key].getSubset(region=inst).values}
        target=[];nodal={};err_u=0.;err_x=0.
        for side,face in (('left',FACES[region][0]),('right',FACES[region][1])):
            rf=np.full((112,3),np.nan);u=np.full((112,3),np.nan)
            for k,pair in enumerate(desc['map']):
                row=pair[0 if side=='left' else 1];lab=desc['faces'][side][k]
                if lab not in fields['U'] or lab not in fields['RF'] or lab not in coords:
                    raise RuntimeError('Missing constrained node '+str(lab)+' in '+jid)
                rf[row]=fields['RF'][lab];u[row]=fields['U'][lab]
                err_u=max(err_u,float(np.max(abs(u[row]-d[face]['u'][row]))))
                err_x=max(err_x,float(np.max(abs(coords[lab]-d[face]['xyz'][row]))))
            if not np.isfinite(rf).all():raise RuntimeError('Missing nodal RF for '+face)
            B=np.asarray(d[face]['basis'],float);target.extend((B.T.dot(rf.reshape(-1))).tolist())
            nodal[face]=rf
            # virtual work is EXACT for this PCA definition, apart from FP rounding.
            dc=np.linspace(-.0001,.0001,B.shape[1]);gap=abs(float(rf.reshape(-1).dot(B.dot(dc))-(B.T.dot(rf.reshape(-1))).dot(dc)))
            if gap>1e-9:raise RuntimeError('PCA virtual-work audit failed '+face)
        if err_u>1e-5 or err_x>2e-5:raise RuntimeError('Boundary geometry/U mismatch %s: %.4g / %.4g'%(jid,err_x,err_u))
        return np.asarray(target,float),nodal,dict(id=pr['id'],job=jid,region=region,
            q_index_0based=int(pr['q_index_0based']),sign=int(pr['sign']),
            odb_sha256=sha(paths['.odb']),inp_sha256=sha(paths['.inp']),
            max_boundary_U_error_mm=err_u,max_boundary_X_error_mm=err_x,
            time=float(frame.frameValue),n_nodes=len(coords))
    finally:odb.close()

def extract(m,b,anch,ahash,probes,scale):
    jobs=verify(probes)
    if not OUT.is_dir():raise FileNotFoundError('Create export folder first: '+str(OUT))
    target=OUT/'H5C4_true_reference.npz';meta=OUT/'H5C4_windows_summary.json'
    if target.exists() or meta.exists():raise FileExistsError('H5-C4 exports already exist; refusing to overwrite')
    payload={'anchor_sha256':np.asarray(ahash),'C2_manifest_sha256':np.asarray(sha(PLAN)),
             'material_MPa':np.asarray(anch['material'],float),'delta_q_normalized':np.asarray(m['delta_q_normalized'],float),
             'q_base_normalized':np.asarray(m['q_base_normalized'],float)}
    rows=[]
    for pr,jid,region,paths in jobs:
        g,nodal,report=extract_one(b,anch,pr,scale,jid,region,paths)
        if g.size!=sum(COUNTS[NAMES.index(face)] for face in FACES[region]):
            raise RuntimeError('Bad number of PCA force components '+jid)
        payload['g_'+pr['id']]=g
        payload['q_'+pr['id']]=np.asarray(pr['q_normalized'],float)
        for face,rf in nodal.items():payload['nodal_RF_'+pr['id']+'_'+face]=rf
        rows.append(report);print('EXTRACTED',jid,'U-gap(mm)',report['max_boundary_U_error_mm'])
    np.savez_compressed(str(target),**payload)
    summary={'stage':'B9A11-H5-C4-W','anchor_sha256':ahash,
      'C2_manifest_sha256':sha(PLAN),'reference_sha256':sha(target),
      'material_MPa':np.asarray(anch['material'],float).tolist(),
      'delta_q_normalized':float(m['delta_q_normalized']),
      'jobs':rows,'jobs_passed':len(rows),'independent_inner_Abaqus_jobs':4,
      'no_original_checkpoints_modified':True,
      'not_full_coupling_validation':True}
    meta.write_text(json.dumps(summary,indent=2)+'\n')
    print('H5-C4 EXTRACT PASS',target,'+',meta)

def package():
    a=OUT/'H5C4_true_reference.npz';b=OUT/'H5C4_windows_summary.json'
    if not a.is_file() or not b.is_file():raise FileNotFoundError('Run --stage extract first')
    if sha(a)!=load_json(b).get('reference_sha256'):raise ValueError('Export file checksum changed')
    dest=ROOT/'H5C4_Abaqus_reference.zip'
    if dest.exists():raise FileExistsError('Protected archive exists: '+str(dest))
    with zipfile.ZipFile(str(dest),'w',zipfile.ZIP_DEFLATED) as z:
        for p in (a,b):z.write(str(p),arcname='H5_C4_exports/'+p.name)
    print('H5-C4 PACKAGED',dest)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=STAGE)
    ar=ap.parse_args()
    if ar.stage=='selftest':selftest();return
    m,b,d,ahash,probes,scale=load()
    print('H5-C4 CHECK PASS | frozen C2 q[6],q[15] +/- 0.01 | same material | 4 jobs')
    if ar.stage=='check':return
    if ar.stage=='generate':return generate(m,b,d,ahash,probes,scale)
    if ar.stage=='verify':verify(probes);print('H5-C4 VERIFY PASS | four successfully completed ODBs');return
    if ar.stage=='extract':return extract(m,b,d,ahash,probes,scale)
    if ar.stage=='package':verify(probes);return package()

if __name__=='__main__':main()
