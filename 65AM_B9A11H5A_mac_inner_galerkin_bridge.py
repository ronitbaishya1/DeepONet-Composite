#!/usr/bin/env python3
"""H5-A: guarded Mac->Windows interface-force bridge for trained B5 + frozen Galerkin.

No Abaqus, no q-equilibrium solve, no checkpoints modified. Generates the
TWO inner neural generalized-force vectors (raw N) at a requested 26D q.
Windows must obtain the other four interface forces from its existing dynamic
NO runtime and recompute three FE patches. Abaqus is the validation oracle.

Requires the existing Mac project and H4/W2G support scripts. The 65V anchor
material is intentionally fixed to the saved (46500,12500,4750) MPa.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np

NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
FACES={'inner_left':('left_inner','center_left'),
       'inner_right':('center_right','right_inner')}
FROZEN=dict(modes=6,cap_rms_mm=5e-6,fd_mm=1e-6,ridge=1e-4,
            training_tag='pilot01',method='Galerkin')


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for a in iter(lambda:f.read(1<<20),b''):h.update(a)
    return h.hexdigest()


def rms(a):
    a=np.asarray(a,float)
    return float(np.sqrt(np.mean(a*a)))


def sl_map():
    off=0;s={}
    for n,k in zip(NAMES,COUNTS):s[n]=slice(off,off+k);off+=k
    assert off==26
    return s


def make_branch(anchor,q,context,region,ds):
    """Convert normalized 65V q to physical PCA coefficients, not an FEM oracle."""
    import torch
    sm=sl_map(); c=np.asarray(q,float)*np.asarray(anchor['c_scale'],float)
    branch=np.zeros((1,ds['branch_inputs'].shape[1]),np.float32)
    branch[0,:3]=np.asarray(anchor['material'],np.float32)
    for side,name in zip(('left','right'),FACES[region]):
        ss=context[side+'_slice']
        if ss.stop-ss.start!=len(c[sm[name]]):raise RuntimeError('Interface slice count mismatch: '+name)
        branch[0,ss]=c[sm[name]].astype(np.float32)
    return branch


def validate_q(anchor,q):
    q=np.asarray(q,float)
    if q.shape!=(26,) or not np.isfinite(q).all():raise RuntimeError('Expected finite 26-vector q')
    if np.max(np.abs(q))>3.:raise RuntimeError('q outside original 65V normalized [-3,3] range')
    dist=float(np.linalg.norm(q-anchor['q']))
    if dist>0.20:raise RuntimeError('q too far from validated 65V anchor (norm %.4g > 0.20)'%dist)
    return dist


def selftest():
    s=sl_map();assert s['center_right']==slice(13,18)
    a={'c_scale':np.arange(1,27,dtype=float),'material':np.array([46500,12500,4750]),'q':np.zeros(26)}
    class Obj:pass
    x={'left_slice':slice(3,7),'right_slice':slice(7,12)}
    ds={'branch_inputs':np.zeros((6,12))}
    b=make_branch(a,np.arange(26)*.003,x,'inner_left',ds)
    assert np.allclose(b[0,3:7],np.arange(4,8)*np.arange(5,9)*.003)
    assert np.allclose(b[0,7:12],np.arange(8,13)*np.arange(9,14)*.003)
    assert validate_q(a,np.arange(26)*.002)<.2
    try:validate_q(a,np.ones(26))
    except RuntimeError:pass
    else:raise AssertionError('Drift guard failed')
    print('H5-A SELFTEST PASS | 26D physical PCA mapping | scope limits')


def compute(root,q,model_variant):
    import torch
    from scipy.spatial import cKDTree
    from src.hard_interface_compatibility_7region import apply_hard_compatibility_7region
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    E=importlib.import_module('65AM_B9A11W2E_mac_force_tangent_audit')
    B9=importlib.import_module('65AM_B9_mac_saved_state')
    B5=importlib.import_module('65AM_B5_common')
    B6=importlib.import_module('65AM_B6_mac')
    W2=importlib.import_module('65AM_B9A11W2_guarded_equilibrium_refinement')
    G=importlib.import_module('65AM_B9A11W2G_projected_residual_audit')
    anch,meta=B9.load_anchor(root)
    validate_q(anch,q)
    phys=E.setup(root)  # verified candidate mechanics and force/reference provenance
    if not np.allclose(anch['material'],phys['T']['material_MPa'][0],rtol=0,atol=1e-5):
        raise RuntimeError('FEM setup and 65V material mismatch')
    material=np.asarray(anch['material'],float)
    results={}; checks=[]
    for region,letter in [('inner_left','L'),('inner_right','R')]:
        d,mu,sd=B5.prepare(root,region)
        model,_=B5.load_model(root,'centered','grad',region,d,mu,sd,torch.device('cpu'))
        if model_variant=='trained_B5':
            path=root/'results'/'65AM_B9A11U_sensitivity_finetune'/FROZEN['training_tag']/region/'B9A11U_best_candidate.pt'
            if not path.is_file():raise FileNotFoundError('Trained checkpoint missing: '+str(path))
            package=torch.load(path,map_location='cpu',weights_only=False) # trusted local project only
            ck=B5.ck_path(root,'centered','grad',region)
            if package.get('region')!=region or package.get('source_checkpoint_sha256')!=sha(ck):
                raise RuntimeError('Trained B5 checkpoint SHA/region mismatch')
            model.load_state_dict(package['state_dict'],strict=True)
        model.eval()
        ds=d['ds'];ds['_b9_region']=region
        ctx=B6.b.CO.interface_context(root,ds,torch.device('cpu'))
        for side,name in zip(('left','right'),FACES[region]):B9.check_pca(anch,ctx,side,name)
        branch=make_branch(anch,q,ctx,region,ds)
        with torch.no_grad():
            lifting=apply_hard_compatibility_7region(
                torch.zeros((1,len(ds['coordinates']),3),dtype=torch.float32),
                torch.as_tensor(branch,dtype=torch.float32),ctx).cpu().numpy()
            upred=B6.predict_b5(d,model,branch,lifting,torch.device('cpu'))[0]
        # Coordinates of old B9A9 FEM ODB are used ONLY to define geometry,
        # mesh ordering, force projection. FEM displacement truth is never read.
        demo=phys['H'].make_case(phys['A'],'B9A9_'+letter+'01')
        distance,idx=cKDTree(np.asarray(ds['coordinates'],float)).query(demo['X'],k=1)
        if float(distance.max())>2e-5 or len(np.unique(idx))!=len(idx):
            raise RuntimeError('B5/FEM mesh mismatch in '+region)
        bc=phys['H'].boundary(demo['X'])
        u=np.asarray(upred[idx],float)
        lift=np.asarray(lifting[0,idx],float)
        harderr=float(np.max(np.abs(u[bc]-lift[bc])))
        if harderr>2e-5:raise RuntimeError('B5 hard interface violated: '+region)
        V=W2.make_basis(d['basis'],idx,bc,FROZEN['modes'])
        m=phys['models'][region]
        mat=torch.as_tensor(material,dtype=torch.float64)
        def force(u):
            with torch.no_grad():y=m(torch.as_tensor(np.asarray(u,float),dtype=torch.float64),mat)
            z=y.cpu().numpy()
            if not np.isfinite(z).all():raise RuntimeError('Nonfinite force')
            return z
        J=W2.numerical_force_jacobian(force,u,V,bc,FROZEN['fd_mm'])
        cand,diag=G.physics_candidates(u,V,bc,force,FROZEN['cap_rms_mm'],FROZEN['fd_mm'],FROZEN['ridge'],J)
        delta=cand['Galerkin']
        if delta is None:raise RuntimeError('Galerkin solve failed')
        if np.max(abs(delta[bc]))>1e-11 or rms(delta)>FROZEN['cap_rms_mm']*(1+1e-8):
            raise RuntimeError('Galerkin changed prescribed q/correction cap')
        corrected=u+delta
        f=force(corrected)
        for interface in FACES[region]:
            # RAW generalized force in N (not divided by 65V scaling).
            g,_=phys['H'].pca_force(demo,f,anch,interface)
            if len(g)!=COUNTS[NAMES.index(interface)]:raise RuntimeError('PCA coefficient count mismatch')
            results[interface]=np.asarray(g,float).tolist()
        checks.append(dict(region=region,mesh_max_distance_mm=float(distance.max()),
            boundary_mismatch_mm=harderr,correction_rms_mm=rms(delta),
            free_node_force_before_N=float(np.linalg.norm(force(u)[~bc])),
            free_node_force_after_N=float(np.linalg.norm(f[~bc])),
            reduced_gram_condition=float(diag['gram_condition'])))
    return anch,meta,results,checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','check','export'],required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--tag',default='anchor01')
    p.add_argument('--model',choices=['trained_B5','original_B5'],default='trained_B5')
    p.add_argument('--q-json',help='Optional Windows/solver request JSON containing q_normalized')
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    root=Path(a.project).expanduser().resolve()
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    B9=importlib.import_module('65AM_B9_mac_saved_state')
    anch,md=B9.load_anchor(root)
    request=None
    if a.q_json:
        request=json.loads(Path(a.q_json).read_text())
        if request.get('anchor_sha256')!=md['anchor_sha256']:raise RuntimeError('q request anchor SHA mismatch')
        q=np.asarray(request['q_normalized'],float)
    else:q=np.asarray(anch['q'],float)
    validate_q(anch,q)
    saved_c=np.concatenate([np.asarray(anch["c_"+name],float).ravel() for name in NAMES])
    if not np.allclose(saved_c,anch["q"]*anch["c_scale"],rtol=1e-6,atol=1e-8):
        raise RuntimeError("65V saved physical PCA coefficients do not match c_scale*q")
    anch,md,result,checks=compute(root,q,a.model)
    old=np.asarray(anch['old_NO_g'],float).copy();fe=np.asarray(anch['FE_g_inferred'],float)
    slices=sl_map();now=old.copy()
    for face,g in result.items():now[slices[face]]=g
    fixed_est=(fe+now)/np.asarray(anch['force_scale'],float)
    report=dict(stage='H5-A',anchor_sha256=md['anchor_sha256'],
        q_normalized=q.tolist(),material_MPa=np.asarray(anch['material'],float).tolist(),
        model_variant=a.model,frozen=FROZEN,inner_force_N=result,
        outer_force_source='Windows old NO at this q; anchor estimates only at anchor q',
        per_region_checks=checks,correction_does_not_use_FEM_truth=True,
        not_coupled=True,not_Abaqus_verified=True,
        anchor_old_RMS=rms(anch['normalized_residual']),
        anchor_candidate_frozen_FE_RMS_ESTIMATE=rms(fixed_est) if np.allclose(q,anch['q'],rtol=0,atol=1e-12) else None,
        statement='Only Windows complete three-FE-patch evaluation can verify new interface equilibrium')
    print('H5-A CHECK PASS | regions:',len(checks),'model:',a.model)
    for ch in checks:print(ch['region'],'cap_rms=',ch['correction_rms_mm'],'free_N=',ch['free_node_force_after_N'])
    if report['anchor_candidate_frozen_FE_RMS_ESTIMATE'] is not None:
        print('OLD verified RMS %.7g | new FROZEN-FE estimate %.7g | NOT coupled'%(report['anchor_old_RMS'],report['anchor_candidate_frozen_FE_RMS_ESTIMATE']))
    if a.stage=='check':print('CHECK ONLY. No output written.');return
    target=root/'H5_bridge'/(a.tag+'_'+a.model)
    if target.exists():raise FileExistsError('Protected output exists: '+str(target))
    target.mkdir(parents=True)
    path=target/'H5A_inner_forces.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print('EXPORTED',path)

if __name__=='__main__':main()
