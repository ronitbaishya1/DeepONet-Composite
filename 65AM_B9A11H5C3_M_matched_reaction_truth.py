#!/usr/bin/env python3
"""H5-C3 Mac: compare saved 65V old NO vs trained B5+Galerkin to REAL
independently solved B9A3 inner Abaqus RF under identical prescribed q.

Read-only input. No FEM oracle is fed back into model or optimizer.
Outputs per-interface/per-coefficient force errors and fixed-q virtual work audit.
Use: python3 65AM_B9A11H5C3_M_matched_reaction_truth.py --stage selftest
     python3 65AM_B9A11H5C3_M_matched_reaction_truth.py --stage check --project .
     python3 65AM_B9A11H5C3_M_matched_reaction_truth.py --stage run --project . --tag matched01
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
INNER=('left_inner','center_left','center_right','right_inner')
RESULTS='results/65AM_B9A11H5C3_matched_reaction_truth'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for t in iter(lambda:f.read(1<<20),b''):h.update(t)
    return h.hexdigest()

def rms(a):
    a=np.asarray(a,float)
    return float(np.sqrt(np.mean(a*a)))

def err(a,b):
    return float(100*np.linalg.norm(np.asarray(a)-np.asarray(b))/max(np.linalg.norm(b),1e-12))

def cos(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-20))

def slices():
    j=0;res={}
    for n,k in zip(NAMES,COUNTS):res[n]=slice(j,j+k);j+=k
    return res

def selftest():
    assert sum(COUNTS)==26
    s=slices();assert s['center_right']==slice(13,18)
    rng=np.random.default_rng(49)
    B=rng.normal(size=(336,5));rf=rng.normal(size=336);dc=rng.normal(size=5)
    g=B.T@rf
    assert abs(float(rf@(B@dc)-g@dc))<1e-11
    ref=np.array([1.,2.,3.]);old=ref.copy();new=ref+[0.,1.,0.]
    assert err(old,ref)==0 and err(new,ref)>0
    assert rms((ref-ref)/2.)==0
    print('H5-C3 MAC SELFTEST PASS | projection virtual work | raw N / scale | 26D')

def load(root,a):
    anchor_npz=root/'B9_coupled_anchor'/'B9_65V_anchor.npz'
    anchor_man=root/'B9_coupled_anchor'/'B9_65V_anchor_manifest.json'
    ref_npz=root/a.reference_dir/'B9A3_NO_reference.npz'
    ref_man=root/a.reference_dir/'B9A3_windows_summary.json'
    h5a=root/a.candidate;h5b=root/a.measured
    for p in [anchor_npz,anchor_man,ref_npz,ref_man,h5a,h5b]:
        if not p.is_file():raise FileNotFoundError('Missing: '+str(p))
    anchor_meta=json.loads(anchor_man.read_text());ref_meta=json.loads(ref_man.read_text())
    A=json.loads(h5a.read_text());B=json.loads(h5b.read_text())
    anchor_hash=sha(anchor_npz)
    if anchor_hash!=anchor_meta.get('anchor_sha256') or anchor_hash!=ref_meta.get('anchor_sha256'):
        raise RuntimeError('Saved 65V anchor mismatch with B9A3 reference')
    if ref_meta.get('export_sha256')!=sha(ref_npz) or ref_meta.get('stage')!='65AM-B9A3':
        raise RuntimeError('Reference Abaqus RF export provenance mismatch')
    if ref_meta.get('geometry_and_displacement_checks') is not True:
        raise RuntimeError('Reference did not pass geometry/BC checks')
    if A.get('anchor_sha256')!=anchor_hash or B.get('anchor_sha256')!=anchor_hash:
        raise RuntimeError('H5 anchor mismatch')
    if B.get('H5A_candidate_sha256')!=sha(h5a):
        raise RuntimeError('H5-B does not match supplied H5-A candidate bytes')
    if A.get('model_variant')!=B.get('model_variant') or A.get('model_variant')!='trained_B5':
        raise RuntimeError('Expected trained B5 candidate used for H5-C2')
    if not np.allclose(A.get('q_normalized'),B.get('q_normalized'),rtol=0,atol=1e-12):
        raise RuntimeError('H5-A/B input q differs')
    with np.load(anchor_npz,allow_pickle=False) as z:
        anchor={k:np.asarray(z[k]).copy() for k in z.files}
    if not np.allclose(A['q_normalized'],anchor['q'],rtol=0,atol=1e-12):
        raise RuntimeError('H5 q not EXACT saved 65V anchor; independent B9A3 refs invalid')
    if not np.allclose(A['material_MPa'],anchor['material'],rtol=0,atol=1e-7):
        raise RuntimeError('H5 material not same as B9A3')
    if not np.allclose(B['force_scales_N'],anchor['force_scale'],rtol=0,atol=1e-8):
        raise RuntimeError('H5 force scales differ from anchor')
    if not np.allclose((anchor['old_NO_g']+anchor['FE_g_inferred'])/anchor['force_scale'],
                       anchor['normalized_residual'],rtol=0,atol=2e-8):
        raise RuntimeError('Anchor original residual not reproduced')
    with np.load(ref_npz,allow_pickle=False) as z:
        ref={k:np.asarray(z[k]).copy() for k in z.files}
    if str(np.asarray(ref['anchor_sha256']).item())!=anchor_hash:
        raise RuntimeError('NPZ reference anchor mismatch')
    if not np.allclose(ref['material'],anchor['material'],rtol=0,atol=1e-7):
        raise RuntimeError('Reference material mismatch')
    sf=slices(); mask=np.asarray(ref['reference_mask'],int)
    g=np.asarray(ref['reference_NO_g'],float)
    if mask.shape!=(26,) or g.shape!=(26,):raise RuntimeError('Reference shape not 26')
    for name in NAMES:
        s=sf[name]
        if not np.all(mask[s]==int(name in INNER)):
            raise RuntimeError('B9A3 reference interface mask mismatch '+name)
    for name in INNER:
        R=np.asarray(ref['nodal_RF_'+name],float); U=np.asarray(ref['nodal_U_'+name],float)
        basis=np.asarray(anchor['pca_basis_'+name],float)
        mean=np.asarray(anchor['pca_mean_'+name],float).reshape(-1)
        coeff=np.asarray(anchor['c_'+name],float).reshape(-1)
        if R.shape!=(112,3) or U.shape!=(112,3) or basis.shape!=(336,COUNTS[NAMES.index(name)]):
            raise RuntimeError('Nodal RF/U or PCA basis shape mismatch: '+name)
        u_ref=(mean+basis@coeff).reshape(112,3)
        maxgap=np.max(abs(U-u_ref))
        if maxgap>1e-5:raise RuntimeError('B9A3 displacement q not identical: '+name)
        if not np.allclose(basis.T@R.reshape(-1),g[sf[name]],rtol=0,atol=1e-7):
            raise RuntimeError('Wrong nodal-RF to PCA-work projection: '+name)
    if len(ref_meta.get('cases',[]))!=2 or {c.get('region') for c in ref_meta['cases']}!={'inner_left','inner_right'}:
        raise RuntimeError('B9A3 reference must be two inner Abaqus subdomains')
    for case in ref_meta['cases']:
        if case.get('max_prescribed_U_gap_mm',float('inf'))>1e-5 or case.get('max_nodal_coordinate_error_mm',float('inf'))>2e-5:
            raise RuntimeError('B9A3 geometry/q mismatch recorded in reference manifest')
    for name in NAMES:
        k=COUNTS[NAMES.index(name)]
        for kind in ['FE_patch_forces_N','old_NO_forces_N','new_NO_forces_N']:
            x=np.asarray(B[kind][name],float)
            if x.shape!=(k,) or not np.isfinite(x).all():
                raise RuntimeError('H5-B wrong raw force dimensions: '+kind+' / '+name)
        if name in INNER and not np.allclose(B['new_NO_forces_N'][name],A['inner_force_N'][name],atol=1e-7,rtol=0):
            raise RuntimeError('H5-A/B predicted generalized force mismatch '+name)
    fep=np.concatenate([B['FE_patch_forces_N'][n] for n in NAMES])
    noold=np.concatenate([B['old_NO_forces_N'][n] for n in NAMES])
    nonew=np.concatenate([B['new_NO_forces_N'][n] for n in NAMES])
    s=np.asarray(anchor['force_scale'],float)
    if not np.allclose(noold,anchor['old_NO_g'],rtol=0,atol=1e-5):
        raise RuntimeError('H5-B old NO forces do not match saved anchor')
    if not np.allclose((fep+noold)/s,B['old_normalized_residual'],rtol=0,atol=2e-6):
        raise RuntimeError('H5-B original full residual not reproduced')
    if not np.allclose((fep+nonew)/s,B['candidate_normalized_residual'],rtol=0,atol=2e-6):
        raise RuntimeError('H5-B new full residual not reproduced')
    return anchor,ref,A,B,{'anchor_sha256':anchor_hash,'reference_sha256':sha(ref_npz),'H5A_sha256':sha(h5a),'H5B_sha256':sha(h5b)}

def analyze(anchor,ref,A,B,provenance):
    sc=np.asarray(anchor['force_scale'],float)
    S=slices()
    rf=np.asarray(ref['reference_NO_g'],float)
    fe=np.concatenate([np.asarray(B['FE_patch_forces_N'][n],float) for n in NAMES])
    old=np.concatenate([np.asarray(B['old_NO_forces_N'][n],float) for n in NAMES])
    new=np.concatenate([np.asarray(B['new_NO_forces_N'][n],float) for n in NAMES])
    truth=old.copy()
    for n in INNER:truth[S[n]]=rf[S[n]]
    rows=[];comp=[];work=[]
    for n in INNER:
        sl=S[n];g=rf[sl];o=old[sl];v=new[sl];ss=sc[sl]
        eo=err(o,g);en=err(v,g)
        # No automatic sign reversal: this is an explicit audit of sign convention.
        e_reverse_old=err(-o,g);e_reverse_new=err(-v,g)
        rows.append({'interface':n,'n_modes':len(g),'reference_norm_N':float(np.linalg.norm(g)),
            'old_rel_error_pct':eo,'new_rel_error_pct':en,'improvement_error_pct_points':eo-en,
            'old_normalized_error_rms':rms((o-g)/ss),'new_normalized_error_rms':rms((v-g)/ss),
            'old_force_direction_cosine':cos(o,g),'new_force_direction_cosine':cos(v,g),
            'opposite_sign_old_rel_error_pct':e_reverse_old,
            'opposite_sign_new_rel_error_pct':e_reverse_new,
            'improved_vs_reference':bool(en<eo)})
        r=np.asarray(ref['nodal_RF_'+n],float).reshape(-1)
        bb=np.asarray(anchor['pca_basis_'+n],float)
        # delta_c is physical displacement amplitude in PCA coefficient units.
        qtest=np.linspace(-.002,.003,len(g))
        work_nodes=float(r@(bb@qtest));work_modes=float(g@qtest)
        gap=abs(work_nodes-work_modes)
        if gap>1e-8*max(1,abs(work_nodes)):
            raise RuntimeError('Virtual work conjugacy fails at '+n)
        work.append({'interface':n,'nodal_virtual_work_N_mm':work_nodes,
                     'pca_virtual_work_N_mm':work_modes,'absolute_gap_N_mm':gap})
        for j,(refval,oval,nval,sval) in enumerate(zip(g,o,v,ss)):
            comp.append({'interface':n,'local_mode':j,'global_q_index':sl.start+j,
                'reference_abaqus_RF_N':float(refval),'old_NO_N':float(oval),
                'new_B5_Galerkin_N':float(nval),'old_minus_reference_N':float(oval-refval),
                'new_minus_reference_N':float(nval-refval),
                'force_scale_N':float(sval),
                'old_normalized_error':float((oval-refval)/sval),
                'new_normalized_error':float((nval-refval)/sval)})
    idx=np.concatenate([np.arange(S[n].start,S[n].stop) for n in INNER]);refall=rf[idx]
    es_old=err(old[idx],refall);es_new=err(new[idx],refall)
    global_bal=lambda g:rms((fe+g)/sc)
    summary={'stage':'H5-C3','status':'PASS','model':'trained_B5+frozen_Galerkin',
        'reference':'independent Abaqus B9A3 nodal RF, projected on frozen 65V PCA modes',
        'matched_q':True,'matched_material':True,'no_new_Abaqus_jobs':True,
        'four_inner_interfaces':len(INNER),'inner_reference_dimension':len(idx),
        'old_rel_error_all_inner_pct':es_old,'new_rel_error_all_inner_pct':es_new,
        'old_normalized_error_all_inner_rms':rms((old[idx]-refall)/sc[idx]),
        'new_normalized_error_all_inner_rms':rms((new[idx]-refall)/sc[idx]),
        'interfaces_improved_count':sum(int(x['improved_vs_reference']) for x in rows),
        'old_fixed_q_coupling_rms':global_bal(old),
        'candidate_fixed_q_coupling_rms':global_bal(new),
        'Abaqus_reference_substituted_fixed_q_coupling_rms':global_bal(truth),
        'sign_convention_warning':any(x['opposite_sign_old_rel_error_pct']<x['old_rel_error_pct']/2 or
                                      x['opposite_sign_new_rel_error_pct']<x['new_rel_error_pct']/2 for x in rows),
        'provenance':provenance,
        'caveat':'Reference 65V q is supplied. This diagnoses generalized inner interface reactions only; it is NOT a converged coupled solution.'}
    return summary,rows,comp,work

def dump_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plots(folder,rows,comp,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[x['interface'].replace('_',' ') for x in rows]
    xs=np.arange(len(names));wid=.36
    fig,ax=plt.subplots(figsize=(10,5.2));ax.bar(xs-wid/2,[x['old_rel_error_pct'] for x in rows],wid,label='Original 65V NO')
    ax.bar(xs+wid/2,[x['new_rel_error_pct'] for x in rows],wid,label='Trained B5 + Galerkin')
    ax.set_xticks(xs,names);ax.set_ylabel('Relative generalized-force error vs B9A3 Abaqus (%)');ax.set_title('H5-C3: same-q Abaqus reaction reference (lower is better)');ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(folder/'H5C3_matched_interface_force_error.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.9));ix=np.arange(len(comp));ax.axhline(0,color='0.4',linewidth=.8)
    ax.plot(ix,[x['old_normalized_error'] for x in comp],'o-',label='Original NO – Abaqus')
    ax.plot(ix,[x['new_normalized_error'] for x in comp],'s-',label='B5+Galerkin – Abaqus')
    ax.set_xlabel('Global PCA interface coefficient (18 matched inner modes)');
    ax.set_xticks(ix,[str(x['global_q_index']) for x in comp]);ax.set_ylabel('Force error / original component scale')
    ax.set_title('H5-C3: individual matched PCA reaction components');ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(folder/'H5C3_component_force_errors.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.9));keys=['Original NO','B5+Galerkin','B9A3 reference']
    y=[summary['old_fixed_q_coupling_rms'],summary['candidate_fixed_q_coupling_rms'],summary['Abaqus_reference_substituted_fixed_q_coupling_rms']]
    ax.bar(keys,y);ax.set_ylabel('26D interface residual RMS at saved 65V q');ax.set_title('H5-C3: fixed-q substituted-force comparison (NOT re-equilibrated)')
    ax.tick_params(axis='x',rotation=15);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(folder/'H5C3_fixed_q_coupling_balance.png',dpi=200);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['selftest','check','run'])
    p.add_argument('--project',default='.')
    p.add_argument('--reference-dir',default='B9A3_exports')
    p.add_argument('--candidate',default='H5A_inner_forces.json')
    p.add_argument('--measured',default='H5B_measured_interface_residual.json')
    p.add_argument('--tag',default='matched01')
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    root=Path(a.project).expanduser().resolve()
    anchor,ref,A,B,provenance=load(root,a)
    summary,rows,comp,work=analyze(anchor,ref,A,B,provenance)
    print('H5-C3 CHECK PASS | 18 reference DOFs | 65V q and material identical')
    print('Original NO relative error vs Abaqus: %.5f%%'%summary['old_rel_error_all_inner_pct'])
    print('Trained B5+Galerkin relative error: %.5f%%'%summary['new_rel_error_all_inner_pct'])
    print('Interfaces improved %d/4'%summary['interfaces_improved_count'])
    if summary['sign_convention_warning']:
        print('WARNING: opposite sign fits one or more faces materially better; inspect sign conventions before interpreting accuracy.')
    if a.stage=='check':print('CHECK ONLY; nothing written');return
    folder=root/RESULTS/a.tag
    if folder.exists():raise FileExistsError('Protected output already exists: '+str(folder))
    folder.mkdir(parents=True)
    (folder/'H5C3_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    dump_csv(folder/'H5C3_interface_truth.csv',rows)
    dump_csv(folder/'H5C3_component_truth.csv',comp)
    dump_csv(folder/'H5C3_virtual_work_audit.csv',work)
    plots(folder,rows,comp,summary)
    print('H5-C3 COMPLETE: '+str(folder))

if __name__=='__main__':main()
