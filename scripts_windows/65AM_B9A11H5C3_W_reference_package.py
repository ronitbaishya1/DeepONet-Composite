# -*- coding: utf-8 -*-
"""H5-C3 Windows: verify/package EXISTING B9A3 same-q Abaqus RF references.

NO new Abaqus job. Does not modify ODB, anchor, export, or checkpoints.
Run from ODBS root with Abaqus Python:
  abaqus python scripts\65AM_B9A11H5C3_W_reference_package.py --stage selftest
  abaqus python scripts\65AM_B9A11H5C3_W_reference_package.py --stage check
  abaqus python scripts\65AM_B9A11H5C3_W_reference_package.py --stage package
If the B9A3 export is missing, use the EXISTING B9A3 extractor --stage extract,
provided the two already-run B9A3 ODBs and successful STA logs exist.
"""
from __future__ import print_function
import argparse, hashlib, importlib.util, json, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
TARGET=('left_inner','center_left','center_right','right_inner')
REF=ROOT/'B9A3_exports'/'B9A3_NO_reference.npz'
MAN=ROOT/'B9A3_exports'/'B9A3_windows_summary.json'
OUTPUT=ROOT/'B9A11H5C3_B9A3_reference.zip'

def sha(path):
    h=hashlib.sha256()
    with open(str(path),'rb') as f:
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    return h.hexdigest()

def local_module():
    p=HERE/'65AM_B9A3_W_reference_NO.py'
    if not p.is_file():raise FileNotFoundError('Original B9A3 exporter missing: '+str(p))
    spec=importlib.util.spec_from_file_location('saved_b9a3',str(p))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def selftest():
    a=np.zeros(26);a[4:8]=[1,2,3,4]
    assert sum(COUNTS)==26 and tuple(TARGET)==NAMES[1:5]
    assert np.array_equal(a[4:8],[1,2,3,4])
    print('H5-C3 WINDOWS SELFTEST PASS | 26D indexing | read-only packaging')

def check():
    if not REF.is_file() or not MAN.is_file():
        raise FileNotFoundError('Missing old B9A3 exports. If ODBs are already complete, run: '
            'mkdir B9A3_exports  (only if missing), then '
            'abaqus python scripts\\65AM_B9A3_W_reference_NO.py --stage extract. '
            'Do not rerun Abaqus jobs.')
    a=local_module();anc,anchash=a.anchor()
    meta=json.loads(MAN.read_text())
    if meta.get('stage')!='65AM-B9A3' or meta.get('anchor_sha256')!=anchash or meta.get('export_sha256')!=sha(REF):
        raise RuntimeError('B9A3 export checksum / anchor / stage mismatch')
    if meta.get('geometry_and_displacement_checks') is not True or meta.get('no_65V_change') is not True:
        raise RuntimeError('B9A3 geometry / displacement provenance check absent')
    cases=meta.get('cases',[])
    if {x.get('region') for x in cases}!={'inner_left','inner_right'} or len(cases)!=2:
        raise RuntimeError('B9A3 must contain exactly two matched inner-subdomain cases')
    for case in cases:
        region=case['region']; odb=ROOT/'B9A3_ODB'/('B9A3_'+region+'.odb');sta=odb.with_suffix('.sta')
        if not odb.is_file() or not sta.is_file():raise FileNotFoundError('B9A3 ODB/STA missing: '+str(odb))
        if 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='ignore').upper():
            raise RuntimeError('B9A3 STA does not confirm completed analysis: '+str(sta))
        if sha(odb)!=case.get('odb_sha256'):
            raise RuntimeError('Existing B9A3 reference ODB has changed: '+str(odb))
        if case.get('max_prescribed_U_gap_mm',1)>1e-5 or case.get('max_nodal_coordinate_error_mm',1)>2e-5:
            raise RuntimeError('B9A3 boundary/geometry accuracy failed')
    with np.load(str(REF),allow_pickle=False) as f:
        if str(f['anchor_sha256'].item())!=anchash:raise RuntimeError('Reference NPZ anchor mismatch')
        if not np.allclose(f['material'],anc['material'],rtol=0,atol=1e-7):raise RuntimeError('Wrong material')
        mask=np.asarray(f['reference_mask'],int)
        g=np.asarray(f['reference_NO_g'],float)
        if mask.shape!=(26,) or g.shape!=(26,):raise RuntimeError('Wrong 26D reference shape')
        s=0
        for name,k in zip(NAMES,COUNTS):
            expected=1 if name in TARGET else 0
            if np.any(mask[s:s+k]!=expected):raise RuntimeError('Wrong mask at '+name)
            s+=k
        for name in TARGET:
            rr=np.asarray(f['nodal_RF_'+name],float);uu=np.asarray(f['nodal_U_'+name],float)
            if rr.shape!=(112,3) or uu.shape!=(112,3) or not np.isfinite(rr).all():
                raise RuntimeError('Bad nodal RF/U in '+name)
            expected_u=np.asarray(anc[name]['u'],float)
            if np.max(abs(uu-expected_u))>1e-5:raise RuntimeError('B9A3 q not the saved 65V q')
            basis=anc[name]['basis'];gf=basis.T@rr.reshape(-1)
            index=sum(COUNTS[:NAMES.index(name)])
            if not np.allclose(gf,g[index:index+COUNTS[NAMES.index(name)]],rtol=0,atol=1e-7):
                raise RuntimeError('PCA projection mismatch: '+name)
    print('H5-C3 WINDOWS CHECK PASS | two matched B9A3 ODBs | anchor SHA '+anchash[:16])
    print('No Abaqus jobs required. Four inner-interface FEM RF vectors verified.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['selftest','check','package'],required=True)
    args=parser.parse_args()
    if args.stage=='selftest':selftest();return
    check()
    if args.stage=='check':return
    if OUTPUT.exists():raise FileExistsError('Package already exists; refuse overwrite: '+str(OUTPUT))
    with zipfile.ZipFile(str(OUTPUT),'w',zipfile.ZIP_DEFLATED) as z:
        for src in (REF,MAN):z.write(str(src),arcname='B9A3_exports/'+src.name)
    print('H5-C3 PACKAGED',OUTPUT)

if __name__=='__main__':main()
