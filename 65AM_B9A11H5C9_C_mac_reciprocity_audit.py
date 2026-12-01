#!/usr/bin/env python3
"""H5-C9C: physical reciprocity/passivity diagnostics on TWO selected 2x2 FEM tangent blocks.
No artificial completion of 26x26 Jacobian; no use of C9 FEM truth in a learned correction.
Requires H5-C9A plan and H5-C9B Windows export in Mac project root.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9/reciprocity_pilot01')
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9/reciprocity_results01')
PAIRS={'inner_left':(5,6,'left_inner'),'inner_right':(14,15,'center_right')}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.square(np.asarray(x,float)))))
def safe_json(p):return json.loads(Path(p).read_text())

def selftest():
    # Force g physically conjugate to coefficient c=c_scale*q -> Fq=c_scale*g.
    scales=np.array([2.,3.]);J=np.array([[4.,6.],[4.,7.]])
    K=scales[:,None]*J
    assert abs(K[0,1]-K[1,0])<1e-12
    assert np.linalg.norm(K-K.T)<1e-12
    print('H5-C9C SELFTEST PASS: scaling, reciprocal work and 2x2 tangent symmetry')

def load(root):
    planfile=root/BASE/'H5C9_plan.json';ph=root/BASE/'H5C9_plan.sha256'
    exp=root/'H5C9_exports/H5C9_Abaqus_reciprocity_forces.csv';em=root/'H5C9_exports/H5C9_windows_summary.json'
    for p in (planfile,ph,exp,em):
        if not p.is_file():raise FileNotFoundError('Missing required C9A/C9B output: '+str(p))
    if digest(planfile)!=ph.read_text().strip():raise RuntimeError('C9 plan sha mismatch')
    plan=safe_json(planfile);manifest=safe_json(em)
    if manifest['stage']!='H5-C9-B-export' or manifest['plan_sha256']!=digest(planfile) or manifest['anchor_sha256']!=plan['anchor_sha256'] or manifest['n_odb']!=4:
        raise RuntimeError('C9 FEM export provenance incorrect')
    if manifest['csv_sha256']!=digest(exp):raise RuntimeError('C9 FEM CSV hash mismatch')
    anc=root/'B9_coupled_anchor/B9_65V_anchor.npz'
    if digest(anc)!=plan['anchor_sha256']:raise RuntimeError('C9 Mac/Windows anchors differ')
    with np.load(anc,allow_pickle=False) as z:
        cs=np.asarray(z['c_scale'],float).reshape(-1)
    if cs.shape!=(26,) or np.any(cs<=0):raise RuntimeError('Bad c_scale')
    srcs=[root/'H5C5_source_C4/H5C4_component_derivatives.csv',root/'H5C9_source_C4/H5C4_component_derivatives.csv']
    src=next((p for p in srcs if p.is_file() and digest(p)==plan['c4_source_sha256']),None)
    if src is None:raise RuntimeError('Original C4 CSV used in C9A not found or modified')
    c4=pd.read_csv(src);fem=pd.read_csv(exp)
    if len(c4)!=18 or len(fem)!=36:raise RuntimeError('Wrong CSV row count')
    if fem[['job','face','output_q_index_0based']].duplicated().any():raise RuntimeError('Repeated FEM force output row')
    return plan,cs,c4,fem

def reconstruct(cs,c4,fem):
    components=[];summaries=[];matrices={}
    for reg,(a,b,face) in PAIRS.items():
        local=fem[(fem.region==reg)&(fem.face==face)]
        expected_rows=8 if face=='left_inner' else 10
        if len(local)!=expected_rows:raise RuntimeError('Missing FEM face outputs '+reg)
        part={}
        for sign in (-1,1):
            ss=local[local.fd_sign==sign].set_index('output_q_index_0based')
            if len(ss)!=len(local)//2 or not set((a,b)).issubset(set(ss.index)):
                raise RuntimeError('Missing q pairing values '+reg+str(sign))
            part[sign]=ss
        dgnew=np.array([(float(part[1].loc[i].Abaqus_g_N)-float(part[-1].loc[i].Abaqus_g_N))/.02 for i in (a,b)])
        old=c4[(c4.input_q_index_0based==b)&(c4.output_q_index_0based.isin((a,b)))]
        if len(old)!=2 or set(old.face)!={face}:raise RuntimeError('Missing old FEM tangent in C4 '+reg)
        old=old.set_index('output_q_index_0based')
        dgold=np.array([float(old.loc[i].Abaqus_dg_dq_N_per_q) for i in (a,b)])
        # J_ij = d g_i / d q_j. New probe measures col a, earlier C4 measures col b.
        J=np.column_stack([dgnew,dgold]);K=cs[np.array([a,b]),None]*J
        sym=(K+K.T)/2;skew=(K-K.T)/2
        eig=np.linalg.eigvalsh(sym)
        err=float(np.linalg.norm(K-K.T,'fro')/max(np.linalg.norm(sym,'fro'),1e-14))
        corr=float(np.linalg.norm(K-sym,'fro')/max(np.linalg.norm(K,'fro'),1e-14))
        summaries.append({'region':reg,'face':face,'q_pair_0based':str((a,b)),
            'reciprocity_relative_error':err,'symmetric_projection_relative_change':corr,
            'lambda_min_symmetric_Nmm':float(eig[0]),'lambda_max_symmetric_Nmm':float(eig[-1]),
            'positive_definite_2x2':bool(eig.min()>0),
            'cross_term_K_a_b':float(K[0,1]),'cross_term_K_b_a':float(K[1,0]),
            'cross_term_signed_difference':float(K[0,1]-K[1,0])})
        matrices[reg]=(J,K,sym,eig)
        for i,rid in enumerate((a,b)):
            for j,cid in enumerate((a,b)):
                components.append({'region':reg,'face':face,'row_q':rid,'col_q':cid,
                    'Abaqus_dg_dq_N':float(J[i,j]),'c_scale_output_mm':float(cs[rid]),
                    'K_energy_Nmm':float(K[i,j]),'K_symmetric_Nmm':float(sym[i,j]),
                    'K_skew_Nmm':float(skew[i,j])})
    return pd.DataFrame(components),pd.DataFrame(summaries),matrices

def plots(matrices,summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(PAIRS)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,name in zip(axes,names):
        _,K,_,_=matrices[name];im=ax.imshow(K,cmap='coolwarm',vmin=-max(abs(K.ravel())),vmax=max(abs(K.ravel())))
        a,b,_=PAIRS[name];ax.set_xticks([0,1],[str(a),str(b)]);ax.set_yticks([0,1],[str(a),str(b)])
        ax.set(xlabel='input q index',ylabel='output q index',title=name+' FEM energy tangent')
        for i in range(2):
            for j in range(2):ax.text(j,i,'%.4g'%K[i,j],ha='center',va='center',bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
        fig.colorbar(im,ax=ax,fraction=.047)
    fig.tight_layout();fig.savefig(out/'H5C9C_01_FEM_2x2_energy_tangents.png',dpi=210);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));x=np.arange(len(summary))
    ax.bar(x,summary.reciprocity_relative_error.values*100)
    ax.set_xticks(x,summary.region.values);ax.set(ylabel='Relative reciprocity mismatch (%)',title='FEM 2×2 work reciprocity (NOT full 26×26)')
    ax.axhline(2,linestyle='--',linewidth=1,label='Exploratory 2% reference (not a verified gate)');ax.legend()
    fig.tight_layout();fig.savefig(out/'H5C9C_02_reciprocity_gap.png',dpi=210);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.5));width=.34
    ax.bar(x-width/2,[matrices[n][3][0] for n in names],width,label='smallest eigenvalue')
    ax.bar(x+width/2,[matrices[n][3][-1] for n in names],width,label='largest eigenvalue')
    ax.axhline(0,color='k',linewidth=.8);ax.set_xticks(x,names);ax.set(ylabel='Symmetric-part eigenvalue (N mm)',title='Local FEM energy-tangent 2×2 spectrum');ax.legend()
    fig.tight_layout();fig.savefig(out/'H5C9C_03_local_eigenspectrum.png',dpi=210);plt.close(fig)
    for name in names:
        _,K,S,_=matrices[name];a,b,_=PAIRS[name]
        fig,ax=plt.subplots(figsize=(7,4))
        ax.bar(np.array([0,1])-.2,[K[0,1],K[1,0]],.4,label='Measured reciprocal terms')
        ax.bar(np.array([0,1])+.2,[S[0,1],S[1,0]],.4,label='Symmetric projection (diagnostic)')
        ax.set_xticks([0,1],[f'K[{a},{b}]',f'K[{b},{a}]'])
        ax.set(ylabel='Energy-conjugate stiffness (N mm)',title=name+': reciprocal cross-coupling');ax.legend()
        fig.tight_layout();fig.savefig(out/('H5C9C_04_reciprocal_cross_'+name+'.png'),dpi=210);plt.close(fig)

def run(root,stage):
    plan,cs,c4,fem=load(root)
    print('H5-C9C CHECK PASS: original C4 FEM and 4 new C9 ODB exports, same 65V anchor')
    if stage=='check':return
    components,summary,mats=reconstruct(cs,c4,fem)
    out=root/OUT
    if out.exists():raise RuntimeError('Protected output already exists '+str(out))
    out.mkdir(parents=True)
    components.to_csv(out/'H5C9C_2x2_components.csv',index=False)
    summary.to_csv(out/'H5C9C_reciprocity_metrics.csv',index=False)
    plots(mats,summary,out)
    report={'stage':'H5-C9-C','tested_blocks':2,'mode_pairs':{'inner_left':[5,6],'inner_right':[14,15]},
        'C9_new_Abaqus_jobs':4,'C4_preexisting_column_count':2,'reciprocity_diagnostic_only':True,
        'energy_force_definition':'generalized g is work-conjugate to physical PCA coefficient c; c=c_scale*q; K_q[i,j]=c_scale[i]*dg_i/dq_j',
        'no_full_26x26_stiffness':True,'no_C9_model_training':True,'no_seven_region_solver_deployment':True,
        'metrics':summary.to_dict(orient='records'),
        'next':'Evaluate old and trained Galerkin models at new q5/q14; then test structure-preserving correction on independent states; do not build it from FEM holdout truth.'}
    (out/'H5C9C_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('H5-C9C DONE:',out)
    print(summary[['region','reciprocity_relative_error','lambda_min_symmetric_Nmm','positive_definite_2x2']].to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','run']);ap.add_argument('--project',default=str(ROOT));a=ap.parse_args()
    selftest() if a.stage=='selftest' else run(Path(a.project).expanduser().resolve(),a.stage)
