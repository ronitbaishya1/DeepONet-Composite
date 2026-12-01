from __future__ import print_function
"""H5-B Windows/abaqus: measure FULL 26D force balance after Mac B5+Galerkin swap.

Consumes Mac H5A_inner_forces.json. Recomputes ALL THREE Abaqus FEM patches,
gets the four old outer NO generalized forces dynamically from original 65L
runtime, replaces ONLY the four inner NO interface vectors from H5-A, and
saves NEW actual complete equilibrium residual. Does not solve for q yet.

Usage: abaqus python scripts\\65AM_B9A11H5B_W_verify_three_patches.py --stage selftest
       abaqus python scripts\\65AM_B9A11H5B_W_verify_three_patches.py --stage check --candidate H5A_inner_forces.json
       abaqus python scripts\\65AM_B9A11H5B_W_verify_three_patches.py --stage evaluate --candidate H5A_inner_forces.json --tag anchor01 --cpus 4
"""
import argparse,hashlib,importlib,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
INNERS=('left_inner','center_left','center_right','right_inner')
OUT=ROOT/'H5_B_three_patch_evaluations'


def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def flatten(g):
    return np.concatenate([np.asarray(g[n],float).ravel() for n in NAMES])

def rms(x):
    a=np.asarray(x,float);return float(np.sqrt(np.mean(a*a)))

def sl_map():
    s={};k=0
    for name,n in zip(NAMES,COUNTS):s[name]=slice(k,k+n);k+=n
    return s

def selftest():
    g={n:np.ones(k) for n,k in zip(NAMES,COUNTS)}
    a=flatten(g); assert len(a)==26
    assert sl_map()['center_left']==slice(8,13)
    assert abs(rms(a)-1)<1e-12
    print('H5-B SELFTEST PASS | force composition | exact PCA ordering')

def inputs(path):
    if not path.is_file():raise FileNotFoundError(str(path))
    a=json.loads(path.read_text())
    if a.get('stage')!='H5-A' or a.get('not_coupled') is not True or a.get('not_Abaqus_verified') is not True:
        raise RuntimeError('Invalid H5-A bridge data/provenance')
    if a.get('model_variant') not in ('original_B5','trained_B5') or not a.get('correction_does_not_use_FEM_truth'):
        raise RuntimeError('Unexpected candidate model/truth provenance')
    f=a.get('frozen',{})
    if f.get('method')!='Galerkin' or f.get('modes')!=6 or abs(f.get('cap_rms_mm',0)-5e-6)>1e-13 or abs(f.get('fd_mm',0)-1e-6)>1e-13 or abs(f.get('ridge',0)-1e-4)>1e-13:
        raise RuntimeError('Frozen H5 configuration changed')
    anchor=ROOT/'B9_anchor'/'B9_65V_anchor.npz'
    meta=ROOT/'B9_anchor'/'B9_65V_anchor_manifest.json'
    if not anchor.is_file() or not meta.is_file():raise FileNotFoundError('Missing Windows B9_anchor NPZ/manifest')
    md=json.loads(meta.read_text())
    if sha(anchor)!=md.get('anchor_sha256') or a['anchor_sha256']!=md['anchor_sha256']:
        raise RuntimeError('Mac/Windows anchor SHA differs')
    with np.load(str(anchor),allow_pickle=False) as z:
        qa=np.asarray(z['q'],float);cscale=np.asarray(z['c_scale'],float)
        fs=np.asarray(z['force_scale'],float)
        old=np.asarray(z['old_NO_g'],float)
        rf=np.asarray(z['normalized_residual'],float)
        mat=np.asarray(z['material'],float)
        own=np.asarray(z['FE_g_inferred'],float)
    q=np.asarray(a['q_normalized'],float)
    if q.shape!=(26,) or not np.isfinite(q).all() or np.max(abs(q))>3. or np.linalg.norm(q-qa)>.20:
        raise RuntimeError('q outside 65V admissible neighborhood')
    if not np.allclose(a['material_MPa'],mat,rtol=0,atol=1e-5):
        raise RuntimeError('Candidate material changed')
    if not np.all(np.asarray(fs)>0) or not np.all(cscale>0):raise RuntimeError('Nonpositive saved scaling')
    if not np.allclose((own+old)/fs,rf,atol=2e-8,rtol=0):raise RuntimeError('65V anchor residual not reproducible algebraically')
    g=a['inner_force_N']
    if set(g)!=set(INNERS):raise RuntimeError('Candidate replaces wrong number of NO interfaces')
    for name in INNERS:
        z=np.asarray(g[name],float).ravel()
        if z.shape!=(COUNTS[NAMES.index(name)],) or not np.isfinite(z).all():
            raise RuntimeError('Inner PCA raw-force vector invalid '+name)
    return a,q,qa,mat,fs,rf,cscale

def evaluate(a,q,qa,mat,force_scale,original_saved,cscale,tag,cpus,manifest):
    folder=OUT/tag
    if folder.exists():raise RuntimeError('Protected tag exists, choose a NEW --tag: '+str(folder))
    folder.mkdir(parents=True)
    # SAME FE patch runtime, interfaces, and dynamic outer NO models as verified 65V.
    if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
    L=importlib.import_module('65L_A_to_D_complete')
    ctx=L.Coupling(mat,str(folder))
    if not np.allclose(ctx.force_scale,force_scale,rtol=1e-6,atol=1e-8):
        raise RuntimeError('Runtime normalized force scales changed!')
    if not np.allclose(ctx.scale,cscale,rtol=1e-7,atol=1e-9):
        raise RuntimeError('Runtime physical PCA coefficient scaling changed!')
    # q scaling is checked via the original runtime, no ad hoc interface conversion.
    if np.max(abs(flatten(ctx.coeffs(q))-q*ctx.scale))>1e-10:
        raise RuntimeError('Original 65L normalized q/physical coeff mapping mismatch')
    hf=ctx.hf(q,cpus=cpus)  # THREE real Abaqus patch jobs + old NO dynamic forces.
    if set(hf['forces'])!=set(NAMES) or set(hf['no_forces'])!=set(NAMES):
        raise RuntimeError('Incomplete three-patch HF generalized forces')
    old=hf['no_forces'];new={n:np.asarray(old[n],float).copy() for n in NAMES}
    for n in INNERS:new[n]=np.asarray(a['inner_force_N'][n],float)
    old_r=(flatten(hf['forces'])+flatten(old))/force_scale
    new_r=(flatten(hf['forces'])+flatten(new))/force_scale
    if np.allclose(q,qa,atol=1e-12,rtol=0):
        repro=rms(old_r-original_saved)
        if repro>1e-3:
            msg={'reason':'Old 65V baseline not reproduced with fresh FE patch evaluations',
                 'old_anchor_rms':rms(original_saved),'old_reproduced_rms':rms(old_r),'vector_rms_difference':repro}
            (folder/'H5B_reproduction_failed.json').write_text(json.dumps(msg,indent=2)+'\n')
            raise RuntimeError('65V original reference reproduction failed, RMS vector gap %.6g'%repro)
    rows=[];s=sl_map()
    for n in NAMES:
        rows.append(dict(interface=n,original_rms=rms(old_r[s[n]]),
                         candidate_rms=rms(new_r[s[n]]),
                         Mac_inner_replaced=n in INNERS))
    result=dict(stage='H5-B',tag=tag,anchor_sha256=a['anchor_sha256'],
                H5A_candidate_sha256=sha(manifest),model_variant=a['model_variant'],
                q_normalized=q.tolist(),material_MPa=mat.tolist(),
                old_reproduced_rms=rms(old_r),candidate_measured_rms=rms(new_r),
                verified_FEM_patch_count=3,candidate_normalized_residual=new_r.tolist(),
                old_normalized_residual=old_r.tolist(),
                interface_audit=rows,FE_patch_forces_N={n:np.asarray(hf['forces'][n],float).tolist() for n in NAMES},
                old_NO_forces_N={n:np.asarray(old[n],float).tolist() for n in NAMES},
                new_NO_forces_N={n:np.asarray(new[n],float).tolist() for n in NAMES},
                force_scales_N=force_scale.tolist(),
                statement='Measured complete 26D residual at supplied q; not yet solved/re-equilibrated to candidate convergence',
                no_q_optimization=True,not_independent_FEM_full_beam_field_validation=True)
    path=folder/'H5B_measured_interface_residual.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print('H5-B three FE patches COMPLETE | q evaluation, NOT solved')
    print('Original 65V-type residual RMS=%.7g | swapped B5+Galerkin RMS=%.7g'%(rms(old_r),rms(new_r)))
    print('Output:',path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('selftest','check','evaluate'))
    p.add_argument('--candidate',help='Full path to Mac H5A_inner_forces.json')
    p.add_argument('--tag',default='anchor01')
    p.add_argument('--cpus',type=int,default=4)
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    if not a.candidate:raise SystemExit('Supply --candidate path to Mac H5A_inner_forces.json')
    cand=Path(a.candidate).resolve();data,q,qa,mat,fs,r0,scale=inputs(cand)
    print('H5-B CHECK PASS | same anchor and material | q distance %.6g | Mac variant %s'%(np.linalg.norm(q-qa),data['model_variant']))
    if a.stage=='check':print('NO Abaqus jobs executed');return
    if a.cpus<1:raise ValueError('--cpus must be >=1')
    evaluate(data,q,qa,mat,fs,r0,scale,a.tag,a.cpus,cand)

if __name__=='__main__':main()
