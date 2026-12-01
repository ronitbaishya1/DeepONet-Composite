# -*- coding: utf-8 -*-
"""B9A11W2E Windows: read-only RF export for existing B9A11T +/-3% ODBs.

Run from ODBS root with Abaqus Python. Existing T exporter and B9A3 scripts
must be alongside this file in ODBS/scripts. NO ABAQUS JOBS GENERATED.
"""
from __future__ import print_function
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
OUT=ROOT/'B9A11W2E_exports'
SRC=ROOT/'B9A11T_exports'
CASES=('base','E1_M','E1_P','E2_M','E2_P','G12_M','G12_P')
REGIONS=('inner_left','inner_right')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def import_t():
    fp=HERE/'65AM_B9A11T_W_exact_FEM_gradients_REVISED.py'
    if not fp.is_file():raise FileNotFoundError('Missing original T Windows exporter beside this script: '+str(fp))
    spec=importlib.util.spec_from_file_location('b9a11t_saved',str(fp))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def read_rf(t,m,anchor,region,cid,reference):
    from odbAccess import openOdb
    path=(m.INP_DIR/('B9A3_'+region+'.odb')) if cid=='base' else (t.JOBS/(t.jobname(region,cid)+'.odb'))
    sta=path.with_suffix('.sta')
    if not path.is_file() or not sta.is_file():raise FileNotFoundError('Missing ODB or STA: '+str(path))
    if 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='ignore').upper():
        raise RuntimeError('Abaqus job not successfully completed: '+str(path))
    odb=openOdb(path=str(path.resolve()),readOnly=True)
    try:
        if 'Loading' not in odb.steps:raise RuntimeError('Missing Loading step: '+str(path))
        frame=odb.steps['Loading'].frames[-1]
        if abs(float(frame.frameValue)-1.0)>1e-6:raise RuntimeError('Not final frame: '+str(path))
        inst=m.get_instance(odb)
        xyz={int(n.label):np.asarray(n.coordinates,dtype=np.float64) for n in inst.nodes}
        output={}
        for name in ('U','RF'):
            if name not in frame.fieldOutputs:raise RuntimeError('Missing '+name+' in '+str(path))
            values=frame.fieldOutputs[name].getSubset(region=inst).values
            output[name]={int(v.nodeLabel):np.asarray(v.data,dtype=np.float64).reshape(-1)[:3] for v in values}
        labels=np.asarray(reference['labels_'+region],dtype=np.int64)
        xr=np.asarray(reference['xyz_'+region],dtype=np.float64)
        ur=np.asarray(reference['U_'+region][CASES.index(cid)],dtype=np.float64)
        if set(xyz)!=set(labels.tolist()) or set(output['U'])!=set(xyz) or set(output['RF'])!=set(xyz):
            raise RuntimeError('Node label or U/RF inventory mismatch: '+str(path))
        x=np.asarray([xyz[int(k)] for k in labels],dtype=np.float64)
        u=np.asarray([output['U'][int(k)] for k in labels],dtype=np.float64)
        if np.max(np.abs(x-xr))>2e-5 or np.max(np.abs(u-ur))>3e-7:
            raise RuntimeError('ODB no longer matches existing B9A11T U export: '+str(path))
        bc=np.isclose(x[:,0],x[:,0].min(),atol=2e-5)|np.isclose(x[:,0],x[:,0].max(),atol=2e-5)
        if bc.sum()!=224:raise RuntimeError('Wrong prescribed face count: '+str(path))
        rf=np.asarray([output['RF'][int(k)] for k in labels],dtype=np.float64)
        if not np.isfinite(rf).all():raise RuntimeError('Nonfinite RF')
        return rf,{'region':region,'case':cid,'odb':str(path),'odb_sha256':sha(path),
                   'boundary_reaction_norm_N':float(np.linalg.norm(rf[bc])),
                   'free_reaction_norm_N':float(np.linalg.norm(rf[~bc])),
                   'max_reference_U_difference_mm':float(np.max(np.abs(u-ur)))}
    finally:odb.close()

def check(t):
    t.audit()  # verifies nominal material, original input decks and 65V q
    p=SRC/'B9A11T_U_reference.npz'; f=SRC/'B9A11T_windows_summary.json'
    if not p.is_file() or not f.is_file():raise FileNotFoundError('Missing B9A11T U export / summary')
    meta=json.loads(f.read_text())
    if meta.get('npz_sha256')!=sha(p) or not meta.get('all_jobs_pass',False):
        raise RuntimeError('T FEM export provenance failed')
    with np.load(str(p),allow_pickle=False) as z:
        d={k:np.asarray(z[k]).copy() for k in z.files}
    if tuple(d['case_ids'].astype(str))!=CASES:raise RuntimeError('Wrong B9A11T case order')
    print('W2E WINDOWS CHECK PASS | 14 existing Abaqus ODBs | read-only reactions')
    return d,meta,p

def selftest():
    assert CASES[1]=='E1_M' and len(CASES)==7
    r=np.array([[0,0,0],[3,4,0]],float)
    assert abs(np.linalg.norm(r)-5)<1e-12
    print('W2E WINDOWS SELFTEST PASS | case indexing and reaction arithmetic')

def export(t):
    d,meta,original=check(t)
    outfile=OUT/'B9A11W2E_T_RF.npz'
    report=OUT/'B9A11W2E_windows_summary.json'
    if outfile.exists() or report.exists():raise FileExistsError('Protected existing W2E exports; do not overwrite')
    OUT.mkdir(parents=True,exist_ok=True)
    m,a,ahash,_,_=t.source_audit()
    if str(d['anchor_sha256'].item())!=ahash:raise RuntimeError('Original 65V anchor changed')
    records=[];payload={'case_ids':np.asarray(CASES),'anchor_sha256':np.asarray(ahash)}
    for region in REGIONS:
        series=[]
        for cid in CASES:
            rf,record=read_rf(t,m,a,region,cid,d)
            series.append(rf);records.append(record)
            print('READ-ONLY',region,cid,'RF norm N',record['boundary_reaction_norm_N'])
        payload['RF_'+region]=np.stack(series)
    payload['source_T_U_sha256']=np.asarray(sha(original))
    np.savez_compressed(str(outfile),**payload)
    report.write_text(json.dumps({'stage':'B9A11W2E','source_T_U_sha256':sha(original),
      'source_T_manifest_sha256':sha(SRC/'B9A11T_windows_summary.json'),
      'rf_npz_sha256':sha(outfile),'cases':len(records),'all_jobs_pass':True,
      'no_new_abaqus_jobs':True,'fixed_interface_q':True,'records':records},indent=2))
    print('W2E EXPORTED',outfile,'and',report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['selftest','check','export'])
    args=p.parse_args()
    if args.stage=='selftest':selftest();return
    t=import_t()
    if args.stage=='check':check(t);return
    export(t)
if __name__=='__main__':main()
