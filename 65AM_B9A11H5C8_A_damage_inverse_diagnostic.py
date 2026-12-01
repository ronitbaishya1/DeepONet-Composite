#!/usr/bin/env python3
"""H5-C8A: READ-ONLY forensic diagnosis of H5-C7E joint inverse failure.

Runs on Mac from DeepONet_Composite project root. Reuses the FROZEN H5-C7C
healthy-material local Jacobian, B9A11M damage interpolation, and four historical
reserved full-FEM damage cases. Never optimizes or calibrates to reserved cases.
This is a diagnostic of a previously inspected holdout cohort, NOT new unseen
validation and NOT a fully coupled seven-region FE-NO damage inverse.

Stages: selftest, check, run. All important commands provided in chat.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
E_NAME = '65AM_B9A11H5C7_E_joint_material_damage.py'
C7_SUMMARY = Path('results/65AM_B9_coupled_feasibility/B9A11H5C7/joint_damage01/H5C7_joint_inverse_summary.json')
OUT = Path('results/65AM_B9_coupled_feasibility/B9A11H5C8')
HOLD = ('I_DMG_X05_D03','I_DMG_X05_D04','I_DMG_X06_D03','I_DMG_X06_D04')
TRUTH = {'I_DMG_X05_D03':(-6.,.20),'I_DMG_X05_D04':(-6.,.30),
         'I_DMG_X06_D03':(6.,.20),'I_DMG_X06_D04':(6.,.30)}


def rms(v):
    v=np.asarray(v,float)
    return float(np.sqrt(np.mean(v*v)))


def cosine(a,b):
    a=np.asarray(a,float).ravel();b=np.asarray(b,float).ravel()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-15))


def load_module(path, name):
    if not path.is_file():
        raise FileNotFoundError('Missing existing project script: '+str(path))
    spec=importlib.util.spec_from_file_location(name,str(path))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def context(root, tag, read_holdouts):
    E=load_module(root/E_NAME, 'h5c8_frozen_h5c7e')
    a,d,M,feature,gap=E.load(root,tag,holdout=read_holdouts)
    A=np.asarray(a['J'],float)/np.asarray(a['sigma'],float)[:,None]
    sigma=np.asarray(a['sigma'],float).ravel()
    if A.shape!=(100,9) or sigma.shape!=(100,):
        raise RuntimeError('Unexpected nine-property model dimensions')
    if np.any(sigma<=0) or not np.isfinite(A).all():
        raise RuntimeError('Invalid noise model')
    if gap>.01:
        raise RuntimeError('Healthy reference mismatch: '+str(gap))
    grid,pred=E.candidates(M,d,sigma)
    if grid.shape!=(297,2) or pred.shape!=(297,100):
        raise RuntimeError('Unexpected frozen damage candidates')
    summary_file=root/C7_SUMMARY
    if not summary_file.is_file():
        raise FileNotFoundError('Need locked H5C7 joint inverse summary: '+str(summary_file))
    summary=json.loads(summary_file.read_text())
    if summary.get('stage')!='H5-C7-E' or summary.get('calibrated_with_heldouts') is not False:
        raise RuntimeError('Unexpected H5C7 calibration provenance')
    threshold=float(summary['healthy_threshold'])
    return E,a,d,M,feature,A,sigma,grid,pred,threshold


def evaluate_one(E,a,d,M,feature,A,sigma,grid,pred,name,threshold):
    b=(np.asarray(feature(name),float).ravel()-np.asarray(a['base'],float).ravel())/sigma
    n=len(b)
    z=np.zeros((1,n))
    c0,coef0=E.nuisance_cost(b,z,A)
    cb,coefb=E.nuisance_cost(b,pred,A)
    ib=int(np.argmin(cb))
    if name in TRUTH:
        x,dmg=TRUTH[name]
        true=M.model_predict(x,dmg,d['anchor_x'],d['anchor_d'],d['delta_20']).reshape(-1)/sigma
        ctrue,coeftrue=E.nuisance_cost(b,true[None,:],A)
        raw_res=b-true
        true_observation_error=rms(raw_res)
        true_observation_cosine=cosine(b,true)
        ratio=float(np.linalg.norm(raw_res)/max(np.linalg.norm(b),1e-14))
        true_gain=float(c0[0]-ctrue[0])
        true_cost=float(ctrue[0]);mx=float(np.max(np.abs(coeftrue[0])))
        true_strength=rms(true)
    else:
        x=dmg=None
        true_observation_error=true_observation_cosine=ratio=true_gain=true_cost=mx=true_strength=None
    return {
      'case_id':name,'known_x_mm':x,'known_damage_E2_fraction':dmg,
      'observed_damage_RMS_sigma':rms(b),
      'true_template_RMS_sigma':true_strength,
      'true_template_mismatch_RMS_sigma':true_observation_error,
      'true_template_mismatch_relative_norm':ratio,
      'true_template_observation_cosine':true_observation_cosine,
      'healthy_profiled_penalized_cost':float(c0[0]),
      'true_damage_profiled_penalized_cost':true_cost,
      'best_damage_profiled_penalized_cost':float(cb[ib]),
      'true_damage_gain_over_healthy':true_gain,
      'best_damage_gain_over_healthy':float(c0[0]-cb[ib]),
      'healthy_only_threshold_fixed_C7E':threshold,
      'best_detected_under_frozen_C7E_threshold':bool(c0[0]-cb[ib]>threshold),
      'best_template_x_mm':float(grid[ib,0]),
      'best_template_severity':float(grid[ib,1]),
      'best_max_abs_material_nuisance':float(np.max(np.abs(coefb[ib]))),
      'true_max_abs_material_nuisance':mx,
      'selected_template_not_true_location':None if x is None else bool(abs(grid[ib,0]-x)>0.25),
      'n_observations':n
    }



# Figures are generated from the same frozen evaluations as the CSV table.
# These are explanatory DIAGNOSTIC plots, not heldout-driven model selection.
PROPERTIES = ('E1','E2','E3','nu12','nu13','nu23','G12','G13','G23')
COMPONENTS = ('LE22','LE12','U1','U2','U3')


def case_data(E, a, d, M, feature, A, sigma, grid, pred, name):
    """Recompute the exact existing C7E profiled inverse, without retraining."""
    b=(np.asarray(feature(name),float).reshape(-1)-np.asarray(a['base'],float).reshape(-1))/sigma
    bestcost, coefficients=E.nuisance_cost(b,pred,A)
    ib=int(np.argmin(bestcost))
    selected=coefficients[ib]
    healthycost, healthcoef=E.nuisance_cost(b,np.zeros((1,len(b))),A)
    truth=None
    if name in TRUTH:
        xx,ss=TRUTH[name]
        true=M.model_predict(xx,ss,d['anchor_x'],d['anchor_d'],d['delta_20']).reshape(-1)/sigma
        truthcost, truecoef=E.nuisance_cost(b,true[None,:],A)
        truth=dict(template=true,coef=truecoef[0],cost=float(truthcost[0]))
    return dict(b=b,best=pred[ib],bestcoef=selected,grid=grid[ib],
                healthycoef=healthcoef[0],healthycost=float(healthycost[0]),truth=truth)


def build_property_tables(A, cases):
    if A.shape[1]!=len(PROPERTIES):raise RuntimeError('Nine material tangent columns expected')
    fem_effect=.05*np.sqrt(np.mean(A*A,axis=0))
    rows=[]
    for name,case in cases.items():
        if name not in TRUTH: continue
        for j,prop in enumerate(PROPERTIES):
            shift=float(case['bestcoef'][j])
            rows.append(dict(case_id=name,property=prop,
                FEM_forward_5pct_shift_RMS_sigma=float(fem_effect[j]),
                inverse_fitted_fractional_shift=shift,
                inverse_fitted_shift_pct=100*shift,
                inverse_fitted_effect_RMS_sigma=abs(shift)*float(np.sqrt(np.mean(A[:,j]**2))),
                note='Inverse fitted nuisance contribution is NOT universal property importance'))
    norms=np.linalg.norm(A,axis=0)
    if np.any(norms<=1e-12):raise RuntimeError('Unobservable FEM material sensitivity column')
    corr=(A.T@A)/(norms[:,None]*norms[None,:])
    if not np.isfinite(corr).all():raise RuntimeError('Degenerate FEM material sensitivity column')
    return pd.DataFrame(rows),pd.DataFrame(corr,index=PROPERTIES,columns=PROPERTIES)


def save_plots(output, frame, cases, prop, corr, threshold):
    """Create publication-readable plots with units and carefully named quantities."""
    png=[]
    events=frame[frame['case_id']!='healthy'].copy().set_index('case_id').loc[list(HOLD)]
    labels=['-6 mm / 20%','-6 mm / 30%','+6 mm / 20%','+6 mm / 30%']
    idx=np.arange(len(events));width=.27
    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.bar(idx-width,events['observed_damage_RMS_sigma'],width,label='Abaqus response change')
    ax.bar(idx,events['true_template_RMS_sigma'],width,label='Interpolated template at true (x,d)')
    ax.bar(idx+width,events['true_template_mismatch_RMS_sigma'],width,label='Abaqus minus template')
    ax.set_xticks(idx,labels);ax.set_ylabel('RMS of 100 whitened observations (noise σ)')
    ax.set_title('H5-C8A | FEM damage vs frozen interpolation')
    ax.grid(axis='y',alpha=.22);ax.legend(fontsize=9)
    fig.tight_layout();p=output/'H5C8A_01_damage_signal_vs_template.png';fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.bar(idx-.2,events['best_damage_gain_over_healthy'],.4,label='Best candidate gain')
    ax.bar(idx+.2,events['true_damage_gain_over_healthy'],.4,label='Gain using known (x,d): diagnostic')
    ax.axhline(threshold,linestyle='--',linewidth=1.6,label='Frozen C7E healthy threshold')
    ax.set_xticks(idx,labels);ax.set_ylabel('Reduction in profiled penalized cost')
    ax.set_title('H5-C8A | Why simulated damaged cases were not detected')
    ax.grid(axis='y',alpha=.22);ax.legend(fontsize=9)
    fig.tight_layout();p=output/'H5C8A_02_detection_gain_threshold.png';fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    fig,ax=plt.subplots(figsize=(7,6))
    ax.plot([-8,8],[-8,8],ls='--',lw=1,label='Perfect localization')
    for i,(name,row) in enumerate(events.iterrows()):
        ax.scatter([row['known_x_mm']],[row['best_template_x_mm']],s=90,
                   marker=['o','s','^','D'][i],label=labels[i])
    ax.set(xlim=(-8.5,8.5),ylim=(-8.5,8.5),xlabel='Known FEM damage position x (mm)',
           ylabel='Inverse best-template position x (mm)',title='H5-C8A | Damage position diagnostic')
    ax.grid(alpha=.25);ax.legend(fontsize=9,loc='best')
    fig.tight_layout();p=output/'H5C8A_03_damage_location.png';fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    fig,ax=plt.subplots(figsize=(7,6))
    ax.plot([0,.4],[0,.4],ls='--',lw=1,label='Perfect severity')
    for i,(name,row) in enumerate(events.iterrows()):
        ax.scatter([row['known_damage_E2_fraction']],[row['best_template_severity']],s=90,
                   marker=['o','s','^','D'][i],label=labels[i])
    ax.set(xlim=(.10,.38),ylim=(.10,.38),xlabel='Known FEM local E2 stiffness reduction',
           ylabel='Best-template inferred E2 reduction',title='H5-C8A | Damage severity diagnostic')
    ax.grid(alpha=.25);ax.legend(fontsize=9,loc='best')
    fig.tight_layout();p=output/'H5C8A_04_damage_severity.png';fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    group=prop.groupby('property',sort=False).agg(
        FEM=('FEM_forward_5pct_shift_RMS_sigma','mean'),
        INV=('inverse_fitted_effect_RMS_sigma','mean')).reindex(PROPERTIES)
    if group.isna().any().any():raise RuntimeError('Incomplete 9-property plot data')
    fig,ax=plt.subplots(figsize=(10,6))
    yy=np.arange(len(PROPERTIES))
    ax.barh(yy-.18,group['FEM'],.35,label='FEM local response to +5% property')
    ax.barh(yy+.18,group['INV'],.35,label='Inverse nuisance contribution (mean, four cases)')
    ax.set_yticks(yy,PROPERTIES);ax.invert_yaxis()
    ax.set_xlabel('RMS response magnitude in assumed noise σ units')
    ax.set_title('H5-C8A | FEM forward sensitivity vs fitted material response')
    ax.grid(axis='x',alpha=.22);ax.legend(fontsize=9)
    fig.text(.11,.01,'The inverse contribution measures a fitted response, NOT parameter identifiability or causal importance.',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1));p=output/'H5C8A_05_FEM_vs_inverse_property_contributions.png'
    fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    table=prop.pivot(index='property',columns='case_id',values='inverse_fitted_shift_pct').reindex(PROPERTIES)[list(HOLD)]
    fig,ax=plt.subplots(figsize=(9.2,5.6))
    vmax=max(1.,float(np.max(np.abs(table.to_numpy()))))
    im=ax.imshow(table.to_numpy(),cmap='coolwarm',vmin=-vmax,vmax=vmax,aspect='auto')
    ax.set_yticks(np.arange(len(PROPERTIES)),PROPERTIES);ax.set_xticks(idx,labels)
    ax.set_title('H5-C8A | Material shifts used by inverse (percent of nominal)')
    fig.colorbar(im,ax=ax,label='Fitted fractional material change (%)')
    fig.tight_layout();p=output/'H5C8A_06_inverse_material_shifts.png';fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    fig,ax=plt.subplots(figsize=(8,6.6))
    im=ax.imshow(corr.to_numpy(),cmap='coolwarm',vmin=-1,vmax=1)
    ax.set_xticks(np.arange(9),PROPERTIES,rotation=35,ha='right');ax.set_yticks(np.arange(9),PROPERTIES)
    ax.set_title('H5-C8A | FEM material sensitivity similarity')
    fig.colorbar(im,ax=ax,label='Cosine similarity between whitened material columns')
    fig.tight_layout();p=output/'H5C8A_07_FEM_parameter_confounding.png';fig.savefig(p,dpi=190);plt.close(fig);png.append(p.name)

    for name in HOLD:
        case=cases[name];t=case['truth']['template'];b=case['b']
        fig,axes=plt.subplots(5,1,figsize=(10,11),sharex=True)
        x=np.arange(1,21)
        # The full beam arrays are stored in interleaved [site,component] order.
        b2=b.reshape(20,5);t2=t.reshape(20,5)
        for j,ax in enumerate(axes):
            ax.plot(x,b2[:,j],marker='o',markersize=2.7,label='Abaqus FEM')
            ax.plot(x,t2[:,j],marker='s',markersize=2.7,label='Damage interpolation at true x,d')
            ax.set_ylabel(COMPONENTS[j]+' / σ')
            ax.grid(alpha=.2)
            if j==0:ax.legend(fontsize=8)
        axes[-1].set_xlabel('Locked virtual-sensor index (1–20)')
        fig.suptitle('H5-C8A | FEM versus damage interpolation: '+name)
        fig.tight_layout(rect=(0,0,1,.97))
        p=output/('H5C8A_08_sensor_FEM_vs_model_'+name+'.png')
        fig.savefig(p,dpi=170);plt.close(fig);png.append(p.name)
    return png


def plot_selftest():
    # Test headless figure writing without running the project or reading holdouts.
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        fig,ax=plt.subplots();ax.plot([0,1],[0,1]);fig.savefig(Path(t)/'plot.png');plt.close(fig)
        assert (Path(t)/'plot.png').stat().st_size>100

def selftest():
    assert abs(rms([3.,4.])-np.sqrt(12.5))<1e-12
    assert abs(cosine([1,2],[2,4])-1)<1e-12
    # Synthetic independent full-column material tangent plus a distinct damage template
    A=np.column_stack([np.ones(10),np.linspace(-1,1,10)])
    u=np.linspace(0,2,10)**2
    d=u-A@np.linalg.lstsq(A,u,rcond=None)[0]
    assert np.linalg.norm(d)>0 and np.isfinite(d).all()
    plot_selftest()
    print('H5C8A UPDATED SELFTEST PASS: normalized misfit, identifiability, headless figure generation')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=('selftest','check','run'))
    ap.add_argument('--project',default=str(ROOT))
    ap.add_argument('--damage-tag',default='run01')
    ap.add_argument('--tag',default='diagnostic_plots01',help='New immutable output tag; do not overwrite older diagnostics')
    args=ap.parse_args()
    if args.stage=='selftest':
        selftest();return
    root=Path(args.project).expanduser().resolve()
    E,a,d,M,feature,A,sigma,grid,pred,threshold=context(root,args.damage_tag,args.stage=='run')
    if args.stage=='check':
        print('H5C8A CHECK PASS: unchanged nine-property model, locked sensors, damage templates and C7E detection threshold')
        print('Saved H5C7E threshold:',threshold)
        print('No reserved holdout FEM response read in check stage')
        return
    output=root/OUT/args.tag
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Existing diagnostic output protected: '+str(output))
    rows=[evaluate_one(E,a,d,M,feature,A,sigma,grid,pred,name,threshold) for name in ('healthy',)+HOLD]
    frame=pd.DataFrame(rows)
    output.mkdir(parents=True,exist_ok=False)
    frame.to_csv(output/'H5C8A_model_mismatch_and_gain.csv',index=False)
    data={name:case_data(E,a,d,M,feature,A,sigma,grid,pred,name) for name in ('healthy',)+HOLD}
    property_frame,correlations=build_property_tables(A,data)
    property_frame.to_csv(output/'H5C8A_FEM_vs_inverse_properties.csv',index=False)
    correlations.to_csv(output/'H5C8A_FEM_material_correlation.csv')
    plot_files=save_plots(output,frame,data,property_frame,correlations,threshold)
    report={'stage':'H5-C8A','diagnostic_only':True,
      'existing_holdouts_previously_examined':list(HOLD),
      'no_new_FEM_jobs':True,'no_training_or_recalibration':True,
      'noise_threshold_same_as_H5C7E':threshold,
      'models':'Existing H5C7 local whole-beam healthy-material tangent + B9A11M interpolated damage response',
      'purpose':'Check FEM-vs-interpolated damage template consistency and material-nuisance profiling at known heldout damage positions without altering model',
      'limits':['Not new independent validation: four previously evaluated holdouts',
       'Assumed independent Gaussian errors and virtual strain observations',
       'Still not a fully re-equilibrated 7-region FE-NO inverse',
       'Comparing known holdout truth is FOR DIAGNOSIS ONLY; do not tune existing damage fit or detection thresholds on it'],
      'records':len(frame),
      'property_forward_metric':'RMS of whitened FEM local response for 5% fractional material-property change',
      'property_inverse_metric':'mean across inspected holdouts of RMS whitened response from fitted individual nuisance coefficient; NOT causal importance',
      'plots':plot_files,
      'plot_count':len(plot_files),
      'plots_use_previously_inspected_holdouts_for_explanation_not_model_selection':True}
    (output/'H5C8A_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('H5C8A DIAGNOSTIC COMPLETE')
    print(frame[['case_id','observed_damage_RMS_sigma','true_template_mismatch_RMS_sigma',
       'true_template_observation_cosine','true_damage_gain_over_healthy',
       'best_damage_gain_over_healthy','best_template_x_mm','best_template_severity']].to_string(index=False))
    print('Saved',len(plot_files),'PNG plots, 3 CSV tables and H5C8A_summary.json')
    print('Output:',output)

if __name__=='__main__':main()
