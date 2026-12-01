#!/usr/bin/env python3
"""B9A11W2-H4: fixed-known-q material-sensitivity preservation after Galerkin.

Read-only diagnostic on previously inspected B9A11T +/-3% Abaqus subdomains.
Compared predictions: original B5, trained B5 (B9A11U pilot01), and the
SAME frozen W2-G Galerkin refinement applied separately to each of seven
material states. Known FEM U/RF is used ONLY for quality control and scoring,
NEVER for the correction solve, loss function, line-search, or model selection.

This is NOT seven-region coupling, calibrated UQ, damage identification,
independent material-sensitivity holdout, or a deployable inverse solver.

Required Mac project files/modules:
  B9A11T_exports/{B9A11T_U_reference.npz,B9A11T_windows_summary.json,
                   B9A11T_FEM_quality.json}
  B9A11W2E_exports/{B9A11W2E_T_RF.npz,B9A11W2E_windows_summary.json}
  65AM_B9A11T_M_exact_FEM_vs_B5_REVISED.py
  65AM_B9A11W2E_mac_force_tangent_audit.py
  65AM_B9A11W2G_projected_residual_audit.py
  65AM_B9A11W2_guarded_equilibrium_refinement.py
  and the existing B5/B9A11U/B9A11R checkpoint, sensor design and data files.

Example:
  python3 65AM_B9A11W2H4_mac_material_sensitivity.py --stage selftest
  python3 65AM_B9A11W2H4_mac_material_sensitivity.py --stage check --project .
  python3 65AM_B9A11W2H4_mac_material_sensitivity.py --stage run --project . --tag run01
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np

REGIONS = (("inner_left", "L"), ("inner_right", "R"))
PROPS = ("E1", "E2", "G12")
STATE_NAMES = ("base", "E1_M", "E1_P", "E2_M", "E2_P", "G12_M", "G12_P")
MODEL_NAMES = ("original_B5", "original_B5_plus_Galerkin",
               "trained_B5", "trained_B5_plus_Galerkin")
LAYOUTS = ("baseline", "optimized", "full_subdomain_diagnostic")
OUT = "65AM_B9A11W2H4_material_sensitivity"
FROZEN = dict(candidate_tag="pilot01", modes=6, cap_rms_mm=5e-6,
              fd_mm=1e-6, ridge=1e-4, method="Galerkin")
FRACTION = .03


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rms(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a * a)))


def relative_change(after, before):
    if before <= 1e-16:
        return None
    return 100.0 * (float(after) / float(before) - 1.0)


def vector_metrics(reference, candidate):
    a = np.asarray(reference, float).reshape(-1)
    b = np.asarray(candidate, float).reshape(-1)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.shape != b.shape:
        raise ValueError("Invalid matched derivative arrays")
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    return dict(relative_error_pct=100. * float(np.linalg.norm(b - a)) / max(na, 1e-13),
                cosine=float(a @ b / max(na * nb, 1e-24)),
                amplitude_ratio=nb / max(na, 1e-13),
                reference_norm=na, model_norm=nb)


def deriv(seq, j):
    """d(response)/d(log property), symmetric +/-3% baseline perturbation.

    A 3%-response shift is FRACTION * deriv(seq,j).
    """
    seq = np.asarray(seq, float)
    if seq.shape[0] != 7:
        raise ValueError("Expected 7 material states")
    return (seq[2 + 2*j] - seq[1 + 2*j]) / (2. * FRACTION)


def noise_jacobian(U, indices, sigma):
    """Columns = normalized displacement response to a +3% material change."""
    if sigma <= 0: raise ValueError("sigma must be positive")
    U = np.asarray(U, float)[:, indices, :]
    return np.stack([(FRACTION * deriv(U,j) / sigma).reshape(-1)
                     for j in range(3)], axis=1)


def jac_stats(J):
    s = np.linalg.svd(np.asarray(J,float), compute_uv=False)
    return dict(min_singular=float(s[-1]), max_singular=float(s[0]),
                condition=float(s[0]/max(s[-1],1e-14)),
                rank=int(np.linalg.matrix_rank(J)))


def save_csv(path, records):
    if not records: raise RuntimeError("Empty table " + str(path))
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0].keys()))
        writer.writeheader();writer.writerows(records)


def selftest():
    A=np.zeros((7,5,3))
    rng=np.random.default_rng(31);base=rng.normal(size=(5,3));grad=rng.normal(size=(3,5,3))
    A[0]=base
    for j in range(3):
        A[1+2*j]=base-FRACTION*grad[j]
        A[2+2*j]=base+FRACTION*grad[j]
    for j in range(3):
        assert np.max(abs(deriv(A,j)-grad[j]))<1e-12
    J=noise_jacobian(A,np.arange(5),.0002)
    assert np.allclose(J,np.stack([FRACTION*grad[j].reshape(-1)/.0002 for j in range(3)],1))
    assert jac_stats(J)['rank']==3
    assert abs(vector_metrics([1,2],[1,2])['relative_error_pct'])<1e-12
    assert np.isclose(vector_metrics([1,2],[1,2])['cosine'],1.)
    assert abs(relative_change(.9,1.)+10.)<1e-12
    assert list(FROZEN)==['candidate_tag','modes','cap_rms_mm','fd_mm','ridge','method']
    print('B9A11W2H4 SELFTEST PASS | paired 3% derivatives | Jacobians | fixed Galerkin settings')


def load_context(root, design_tag):
    """Load existing FEM and B5 validated provenance; no output writes."""
    import torch
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    for name in ('65AM_B9A11T_M_exact_FEM_vs_B5_REVISED',
                 '65AM_B9A11W2E_mac_force_tangent_audit',
                 '65AM_B9A11W2G_projected_residual_audit',
                 '65AM_B9A11W2_guarded_equilibrium_refinement',
                 '65AM_B5_common','65AM_B9A10H_mac_weakform_validation'):
        if not (root/(name+'.py')).is_file():
            raise FileNotFoundError('Required previous script missing: '+name+'.py')
    T=importlib.import_module('65AM_B9A11T_M_exact_FEM_vs_B5_REVISED')
    E=importlib.import_module('65AM_B9A11W2E_mac_force_tangent_audit')
    G=importlib.import_module('65AM_B9A11W2G_projected_residual_audit')
    W2=importlib.import_module('65AM_B9A11W2_guarded_equilibrium_refinement')
    B5=importlib.import_module('65AM_B5_common')
    Targs=argparse.Namespace(project=str(root),design_tag=design_tag)
    r,b6,b9,anchor,td,tmeta,info=T.context(Targs)
    c=E.setup(root)
    if not np.array_equal(td['material_MPa'],c['T']['material_MPa']):
        raise RuntimeError('B9A11T and W2E FEM input arrays disagree')
    if str(td['anchor_sha256'].item())!=str(c['T']['anchor_sha256'].item()):
        raise RuntimeError('Anchor provenance mismatch')
    for reg,letter in REGIONS:
        if not np.array_equal(td['labels_'+reg],c['T']['labels_'+reg]) or \
           np.max(abs(td['xyz_'+reg]-c['T']['xyz_'+reg]))>1e-9:
            raise RuntimeError('W2E reaction mesh does not match T displacement mesh '+reg)
        demo=c['H'].make_case(c['A'],'B9A9_'+letter+'01')
        bc=c['H'].boundary(demo['X'])
        if np.max(abs(c['T']['U_'+reg][:,bc]-c['T']['U_'+reg][0,bc]))>2e-5:
            raise RuntimeError('T material perturbations do not preserve q: '+reg)
        if len(np.unique(info[reg]['indices']))!=len(info[reg]['indices']):
            raise RuntimeError('B5/FEM map not bijective '+reg)
        if not np.array_equal(np.sort(info[reg]['indices']),np.arange(1008)):
            raise RuntimeError('B5/FEM node order not complete '+reg)
    return dict(root=root,torch=torch,T=T,E=E,G=G,W2=W2,B5=B5,b6=b6,b9=b9,
                anchor=anchor,Tfields=td,Tmeta=tmeta,info=info,phys=c)


def get_predictions(ctx,reg):
    """Seven states x both frozen B5 versions, SAME fixed q as Abaqus."""
    B5=ctx['B5'];T=ctx['T'];torch=ctx['torch'];root=ctx['root'];info=ctx['info'][reg]
    original_pred,original_lift_error=T.predict_all(root,ctx['b6'],ctx['b9'],ctx['anchor'],
                                                     ctx['Tfields'],reg,info)
    d,mu,sd=B5.prepare(root,reg)
    ckpath=B5.ck_path(root,'centered','grad',reg)
    trained,_=B5.load_model(root,'centered','grad',reg,d,mu,sd,torch.device('cpu'))
    candidate=root/'results'/'65AM_B9A11U_sensitivity_finetune'/FROZEN['candidate_tag']/reg/'B9A11U_best_candidate.pt'
    if not candidate.is_file():raise FileNotFoundError(str(candidate))
    pack=torch.load(candidate,map_location='cpu',weights_only=False)  # TRUSTED local checkpoint only
    if pack.get('region')!=reg or pack.get('source_checkpoint_sha256')!=sha256(ckpath):
        raise RuntimeError('Sensitivity-trained checkpoint provenance mismatch '+reg)
    trained.load_state_dict(pack['state_dict'],strict=True);trained.eval()
    for key in ('fixed','basis','branch_mean','branch_std'):
        if not np.allclose(np.asarray(d[key]),np.asarray(info['d'][key]),rtol=0,atol=1e-10):
            raise RuntimeError('B5 loaded differently for trained and original: '+key)
    packed=dict(info);packed['model']=trained
    trained_pred,trained_lift_error=T.predict_all(root,ctx['b6'],ctx['b9'],ctx['anchor'],
                                                   ctx['Tfields'],reg,packed)
    return original_pred,trained_pred,max(original_lift_error,trained_lift_error)


def build_case_force(ctx, region, material):
    """Same approximate C3D8R+HG model as W2G, evaluated at arbitrary U."""
    torch=ctx['torch'];model=ctx['phys']['models'][region]
    mat=torch.as_tensor(np.asarray(material,float),dtype=torch.float64)
    def force(u):
        U=np.asarray(u,float)
        with torch.no_grad():
            ret=model(torch.as_tensor(U,dtype=torch.float64),mat)
        out=ret.detach().cpu().numpy()
        if not np.isfinite(out).all(): raise RuntimeError('Nonfinite model forces')
        return out
    return force


def calculate(ctx,write,tag,sigma_u,max_ref_force_pct,max_ref_free_pct):
    phys=ctx['phys'];T=ctx['T'];G=ctx['G'];W2=ctx['W2'];fields=ctx['Tfields']
    coords=np.asarray(fields['material_MPa'],float)
    out=ctx['root']/'results'/OUT/tag
    if write and out.exists():
        raise FileExistsError('Results protected. Use a new --tag: '+str(out))
    all_case=[];all_deriv=[];all_force=[];all_id=[]
    for reg,letter in REGIONS:
        demo=phys['H'].make_case(phys['A'],'B9A9_'+letter+'01')
        bc=phys['H'].boundary(demo['X'])
        info=ctx['info'][reg];inverse_map=np.argsort(info['indices'])
        predicted_original,predicted_trained,lift_err=get_predictions(ctx,reg)
        raw_preds={'original_B5':predicted_original[:,inverse_map,:],
                   'trained_B5':predicted_trained[:,inverse_map,:]}
        Uref=np.asarray(fields['U_'+reg],float)
        RFref=np.asarray(phys['R']['RF_'+reg],float)
        if Uref.shape!=(7,1008,3) or RFref.shape!=(7,1008,3):
            raise RuntimeError('Unexpected FEM shapes '+reg)
        # Set fixed boundary node agreement against every predicted state.
        max_bc=max(float(np.max(abs(raw_preds[key][:,bc,:]-Uref[:,bc,:]))) for key in raw_preds)
        if max_bc>2e-5:
            raise RuntimeError('Prescribed q changed between B5 and FEM '+reg+' '+str(max_bc))
        V=W2.make_basis(info['d']['basis'],inverse_map,bc,FROZEN['modes'])
        states={m:[] for m in MODEL_NAMES}; forces={m:[] for m in MODEL_NAMES}
        ref_forces=[]
        for i,case in enumerate(STATE_NAMES):
            femu=Uref[i];femrf=RFref[i]
            material=coords[i];force=build_case_force(ctx,reg,material)
            control=phys['W0'].metrics(force(femu),femrf,bc)
            if control['force_gap_pct']>max_ref_force_pct or control['force_free_gap_pct']>max_ref_free_pct:
                raise RuntimeError('FEM force-law control failed: %s %s total %.5f free %.5f'%(
                    reg,case,control['force_gap_pct'],control['force_free_gap_pct']))
            reference_pca=phys['E'].projected(phys,demo,femrf,letter)
            ref_forces.append(reference_pca)
            for raw_name in ('original_B5','trained_B5'):
                raw=np.asarray(raw_preds[raw_name][i],float)
                fraw=force(raw)
                J=W2.numerical_force_jacobian(force,raw,V,bc,FROZEN['fd_mm'])
                candidates,diag=G.physics_candidates(raw,V,bc,force,FROZEN['cap_rms_mm'],
                    FROZEN['fd_mm'],FROZEN['ridge'],J)
                correction=candidates['Galerkin']
                if correction is None:raise RuntimeError('Galerkin solve unavailable '+reg+case+raw_name)
                corrected=raw+correction
                if rms(correction)>FROZEN['cap_rms_mm']*(1+1e-7) or np.max(abs(correction[bc]))>1e-11:
                    raise RuntimeError('Gal correction changed q or cap')
                fcorr=force(corrected)
                for name,u,f in ((raw_name,raw,fraw),(raw_name+'_plus_Galerkin',corrected,fcorr)):
                    states[name].append(u)
                    pca=phys['E'].projected(phys,demo,f,letter)
                    forces[name].append(pca)
                    row=dict(region=reg,case=case,model=name,
                         material_E1_MPa=float(material[0]),material_E2_MPa=float(material[1]),
                         material_G12_MPa=float(material[2]),
                         U_RMSE_mm=rms(u-femu),
                         interface_generalized_RMS=rms(pca-reference_pca),
                         free_force_norm_N=float(np.linalg.norm(f[~bc])),
                         known_q_mismatch_mm=float(np.max(abs(u[bc]-femu[bc]))),
                         FEM_reference_force_gap_pct=control['force_gap_pct'],
                         FEM_reference_free_gap_pct=control['force_free_gap_pct'],
                         correction_cap_rms_mm=FROZEN['cap_rms_mm'],
                         applied_correction_rms_mm=(rms(correction) if name.endswith('_plus_Galerkin') else 0.),
                         reduced_stiffness_condition=(diag['gram_condition'] if name.endswith('_plus_Galerkin') else None))
                    all_case.append(row)
            print('H4',reg,case,'Gal verified; FEM used for evaluation only',flush=True)
        ref_forces=np.asarray(ref_forces,float)
        for k in states:
            states[k]=np.stack(states[k]);forces[k]=np.stack(forces[k])
        for layout in LAYOUTS:
            if layout=='full_subdomain_diagnostic':ids=np.arange(len(demo['X']),dtype=int)
            else:
                # Existing 20-sensor nodes are indices in B5 order; convert to FEM order.
                ids=info['indices'][info['layouts'][layout]]
            for j,prop in enumerate(PROPS):
                truth=deriv(Uref[:,ids,:],j)
                for model in MODEL_NAMES:
                    pred=deriv(states[model][:,ids,:],j)
                    stats=vector_metrics(truth,pred)
                    all_deriv.append(dict(region=reg,layout=layout,property=prop,model=model,
                      n_sensors=int(len(ids)),measurement_sigma_u_mm=float(sigma_u),
                      FEM_rms_3pct_shift_over_sigma=rms(FRACTION*truth/sigma_u),
                      model_rms_3pct_shift_over_sigma=rms(FRACTION*pred/sigma_u),
                      **stats))
            if layout != 'full_subdomain_diagnostic':
                Jref=noise_jacobian(Uref,ids,sigma_u)
                for model in MODEL_NAMES:
                    Jp=noise_jacobian(states[model],ids,sigma_u)
                    st=jac_stats(Jp)
                    all_id.append(dict(region=reg,layout=layout,model=model,
                       FEM_min_singular=jac_stats(Jref)['min_singular'],
                       FEM_condition=jac_stats(Jref)['condition'],
                       candidate_min_singular=st['min_singular'],
                       candidate_condition=st['condition'],
                       candidate_rank=st['rank'],
                       Jacobian_relative_error_Fro_pct=100*float(np.linalg.norm(Jp-Jref))/max(float(np.linalg.norm(Jref)),1e-13),
                       third_singular_ratio_to_FEM=st['min_singular']/max(jac_stats(Jref)['min_singular'],1e-13)))
        for j,prop in enumerate(PROPS):
            truth=deriv(ref_forces,j)
            for model in MODEL_NAMES:
                pred=deriv(forces[model],j)
                all_force.append(dict(region=reg,property=prop,model=model,
                    source='B9A11T Abaqus nodal RF PCA generalized forces',
                    **vector_metrics(truth,pred),
                    FEM_rms_3pct_shift=rms(FRACTION*truth),
                    model_rms_3pct_shift=rms(FRACTION*pred)))
        print('H4 region complete',reg,'states',len(states['original_B5']),flush=True)
    if not write:
        print('B9A11W2H4 CHECK PASS | T reference/material grid, trained checkpoint, fixed q,\n'
              'Abaqus RF, Galerkin, 20 sensors and 7 states per region')
        return
    # Calculate everything before first write; use output-tag protection.
    out.mkdir(parents=True)
    save_csv(out/'B9A11W2H4_case_forward.csv',all_case)
    save_csv(out/'B9A11W2H4_displacement_sensitivities.csv',all_deriv)
    save_csv(out/'B9A11W2H4_force_sensitivities.csv',all_force)
    save_csv(out/'B9A11W2H4_identifiability.csv',all_id)
    report={'stage':'B9A11W2-H4', 'scope':'Previously inspected B9A11T +/-3% fixed-q FEM data',
       'settings_frozen':FROZEN, 'cases_per_region':7, 'regions':len(REGIONS),
       'FEM_case_truth_only_for_scoring':True, 'no_model_retraining':True,
       'no_full_seven_region_coupling':True,'not_independent_derivative_validation':True,
       'noise_U_sigma_mm_assumed':sigma_u,
       'source_T_U_sha256':sha256(ctx['root']/'B9A11T_exports/B9A11T_U_reference.npz'),
       'source_T_RF_sha256':sha256(ctx['root']/'B9A11W2E_exports/B9A11W2E_T_RF.npz'),
       'metrics':{}}
    for reg,_ in REGIONS:
        report['metrics'][reg]={}
        for prefix,rs in [('U',all_deriv),('force',all_force)]:
            q=[x for x in rs if x['region']==reg and (prefix=='force' or x['layout']=='optimized')]
            report['metrics'][reg][prefix]={}
            for model in MODEL_NAMES:
                r=[x for x in q if x['model']==model]
                report['metrics'][reg][prefix][model]={
                  'mean_relative_derivative_error_pct':float(np.mean([x['relative_error_pct'] for x in r])),
                  'mean_cosine':float(np.mean([x['cosine'] for x in r]))}
    (out/'B9A11W2H4_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    plot_results(out,all_deriv,all_force,all_case,all_id)
    print('B9A11W2H4 DONE:',out)
    print('UPLOAD: B9A11W2H4_summary.json, B9A11W2H4_case_forward.csv, '
          'B9A11W2H4_displacement_sensitivities.csv, '
          'B9A11W2H4_force_sensitivities.csv, B9A11W2H4_identifiability.csv and 4 PNG figures')


def plot_results(out,derivs,force,case,ident):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(3);w=.18
    for data,label,filename in ((derivs,'Displacement: optimized 20 sensors','B9A11W2H4_displacement_derivative_error.png'),
                                (force,'Generalized interface reaction forces','B9A11W2H4_force_derivative_error.png')):
        fig,axes=plt.subplots(1,2,figsize=(13,5.0),sharey=True)
        for ax,(reg,_) in zip(axes,REGIONS):
            q=[r for r in data if r['region']==reg and (data is force or r['layout']=='optimized')]
            for k,model in enumerate(MODEL_NAMES):
                vals=[next(r['relative_error_pct'] for r in q if r['model']==model and r['property']==p) for p in PROPS]
                ax.bar(x+(k-1.5)*w,vals,w,label=model.replace('_',' '))
            ax.set_xticks(x,PROPS);ax.set_title(reg)
            ax.set_ylabel('Relative derivative error vs Abaqus (%)')
            ax.grid(axis='y',alpha=.2)
        axes[1].legend(fontsize=7,loc='upper right')
        fig.suptitle('B9A11W2-H4 | '+label+' | frozen Galerkin, fixed FEM q')
        fig.tight_layout();fig.savefig(out/filename,dpi=175);plt.close(fig)
    # Physically interpretable measurement importance: predicted RMS response to
    # a +3% property shift / assumed single-state displacement noise (not
    # universal causal feature importance). Use EXACT same 20 optimized sensors.
    fig,axs=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,(reg,_) in zip(axs,REGIONS):
        q=[r for r in derivs if r['region']==reg and r['layout']=='optimized']
        reference=[next(r['FEM_rms_3pct_shift_over_sigma'] for r in q if r['property']==p) for p in PROPS]
        ax.bar(x-2*w,reference,w,label='Abaqus FEM')
        for k,model in enumerate(MODEL_NAMES):
            vals=[next(r['model_rms_3pct_shift_over_sigma'] for r in q
                       if r['property']==p and r['model']==model) for p in PROPS]
            ax.bar(x+(k-1)*w,vals,w,label=model.replace('_',' '))
        ax.set_xticks(x,PROPS);ax.set_title(reg)
        ax.set_ylabel('RMS 3% displacement response / assumed sensor noise')
        ax.grid(axis='y',alpha=.15)
    axs[1].legend(fontsize=7)
    fig.suptitle('H4 property importance at 20 optimized sensors | known q | relative +3% changes')
    fig.tight_layout();fig.savefig(out/'B9A11W2H4_property_importance.png',dpi=175);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,(reg,_) in zip(axs,REGIONS):
        for name,marker in (('original_B5','o'),('trained_B5','s')):
            raw=[r for r in case if r['region']==reg and r['model']==name]
            corr=[r for r in case if r['region']==reg and r['model']==name+'_plus_Galerkin']
            points=[]
            for a,b in zip(raw,corr):
                if a['case']!=b['case']:raise RuntimeError('Case rows not paired')
                points.append((relative_change(b['U_RMSE_mm'],a['U_RMSE_mm']),
                               relative_change(b['interface_generalized_RMS'],a['interface_generalized_RMS'])))
            ax.scatter([p[0] for p in points],[p[1] for p in points],marker=marker,label=name)
        ax.axhline(0,color='grey',linewidth=.75);ax.axvline(0,color='grey',linewidth=.75)
        ax.set_xlabel('Change in U RMSE after Galerkin (%)')
        ax.set_ylabel('Change in Abaqus interface-force RMS (%)')
        ax.set_title(reg);ax.grid(alpha=.18);ax.legend(fontsize=8)
    fig.suptitle('H4 forward trade-off | 7 known-q materials | lower-left improves')
    fig.tight_layout();fig.savefig(out/'B9A11W2H4_forward_tradeoff.png',dpi=175);plt.close(fig)


def check_numerical(ctx,max_ref_force_pct,max_ref_free_pct):
    """Gate data and model once per region, rather than recomputing 28 corrections."""
    T=ctx['T'];E=ctx['E'];W2=ctx['W2'];G=ctx['G'];phys=ctx['phys']
    for reg,letter in REGIONS:
        demo=phys['H'].make_case(phys['A'],'B9A9_'+letter+'01')
        bc=phys['H'].boundary(demo['X'])
        info=ctx['info'][reg]
        inverse=np.argsort(info['indices'])
        u0,u1,lift_error=get_predictions(ctx,reg)
        if u0.shape!=(7,1008,3) or u1.shape!=u0.shape:
            raise RuntimeError('Wrong B5 prediction shapes for '+reg)
        target=np.asarray(ctx['Tfields']['U_'+reg][0],float)
        reference_rf=np.asarray(phys['R']['RF_'+reg][0],float)
        force=build_case_force(ctx,reg,ctx['Tfields']['material_MPa'][0])
        screen=phys['W0'].metrics(force(target),reference_rf,bc)
        if screen['force_gap_pct']>max_ref_force_pct or screen['force_free_gap_pct']>max_ref_free_pct:
            raise RuntimeError('Baseline force control failed '+reg+' '+str(screen))
        U=u0[0,inverse,:]
        if np.max(abs(U[bc]-target[bc]))>2e-5:
            raise RuntimeError('Known q mismatch on baseline '+reg)
        V=W2.make_basis(info['d']['basis'],inverse,bc,FROZEN['modes'])
        J=W2.numerical_force_jacobian(force,U,V,bc,FROZEN['fd_mm'])
        candidate,diag=G.physics_candidates(U,V,bc,force,FROZEN['cap_rms_mm'],
                                           FROZEN['fd_mm'],FROZEN['ridge'],J)
        dc=candidate['Galerkin']
        if dc is None or np.max(abs(dc[bc]))>1e-11:raise RuntimeError('Invalid Galerkin '+reg)
        if len(info['layouts']['optimized'])!=20:
            raise RuntimeError('Wrong optimized B9A11R sensor count '+reg)
        print('H4 CHECK PASS',reg,'FE/B5 q mismatch',float(np.max(abs(U[bc]-target[bc]))),
              'force gap %.4f%%'%screen['force_gap_pct'],
              'reduced condition %.3f'%diag['gram_condition'],
              'trained checkpoint loaded',flush=True)
    print('B9A11W2H4 CHECK COMPLETE | ready for run; no outputs written')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('selftest','check','run'),required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--tag',default='run01')
    p.add_argument('--design-tag',default='pilot01')
    p.add_argument('--sigma-u-mm',type=float,default=.0002)
    p.add_argument('--max-reference-force-pct',type=float,default=.5)
    p.add_argument('--max-reference-free-pct',type=float,default=.5)
    args=p.parse_args()
    if args.stage=='selftest':return selftest()
    if args.sigma_u_mm<=0 or args.max_reference_force_pct<=0 or args.max_reference_free_pct<=0:
        raise ValueError('Positive noise and force gates required')
    root=Path(args.project).expanduser().resolve()
    ctx=load_context(root,args.design_tag)
    if args.stage=='check':
        return check_numerical(ctx,args.max_reference_force_pct,args.max_reference_free_pct)
    calculate(ctx,True,args.tag,args.sigma_u_mm,
              args.max_reference_force_pct,args.max_reference_free_pct)


if __name__=='__main__': main()
