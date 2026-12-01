#!/usr/bin/env python3
"""B9A11W2-H3A: create frozen, unseen fixed-q subdomain validation cases.

Requires existing W0/B9A9 Mac project assets. Writes only new H3 plan files.
H3 cases must NEVER be used to choose cap, modes, ridge, or any other hyperparameters.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np

OUT='B9A11W2H3_plan'
REGIONS=('inner_left','inner_right')
FACES={'inner_left':('left_inner','center_left'),'inner_right':('center_right','right_inner')}
GROUPS=['material','material','interface','interface','combined','combined']
SEED=659113

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def selftest():
    rng=np.random.default_rng(SEED)
    z=rng.uniform(-1,1,(3000,9))
    assert np.max(z)<1 and np.min(z)>-1
    assert len(GROUPS)==6 and set(GROUPS)=={'material','interface','combined'}
    fake={'ds':{'branch_inputs':np.ones((60,12)),
                'splits':{'train':np.arange(56)}},
          'fit':np.arange(44),'tune':np.arange(44,56),
          'branch_std':np.ones(12)}
    _,xx,tt,scale=training_features(fake,'selftest')
    assert xx.shape==(60,12) and tt.shape==(56,12) and scale.shape==(12,)
    print('H3 PLAN SELFTEST PASS | real B5 schema | 56 TRAIN IDs | normalized exclusion')

def training_features(prepared, region):
    """Read the actual frozen B5/64J dataset schema (not the older B9A9 schema).

    64J stores features in ds['branch_inputs'] and split IDs in ds['splits'];
    B5 stores its training-only normalization in prepared['branch_std'].
    We exclude ALL existing 64J inputs from H3, including validation/test.
    """
    ds = prepared['ds']
    features = np.asarray(ds['branch_inputs'], dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 12 or not np.all(np.isfinite(features)):
        raise RuntimeError('Unexpected B5/64J branch_inputs in ' + region + ': ' + str(features.shape))
    train_ids = np.asarray(ds['splits']['train'], dtype=np.int64)
    if len(train_ids) != 56 or np.any(train_ids < 0) or np.any(train_ids >= len(features)):
        raise RuntimeError('Unexpected original 64J TRAIN split in ' + region)
    if len(np.unique(train_ids)) != len(train_ids):
        raise RuntimeError('Duplicate TRAIN IDs in ' + region)
    expected_ids = np.r_[np.asarray(prepared['fit'], dtype=int), np.asarray(prepared['tune'], dtype=int)]
    if set(map(int, train_ids)) != set(map(int, expected_ids)):
        raise RuntimeError('B5 internal fit/tune IDs do not reconstruct the original TRAIN split in ' + region)
    scale = np.asarray(prepared['branch_std'], dtype=np.float64).reshape(-1)
    if scale.shape != (12,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise RuntimeError('Invalid frozen B5 normalization in ' + region)
    return ds, features, features[train_ids], scale


def generate(root,write):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    W0=importlib.import_module('65AM_B9A11W0_weak_form_gate')
    beta=W0.require(root)
    B5=importlib.import_module('65AM_B5_common')
    B9=importlib.import_module('65AM_B9_mac_saved_state')
    anchor,_=B9.load_anchor(root)
    anchor_path=root/'B9_coupled_anchor/B9_65V_anchor.npz'
    prior_path=root/W0.PLAN
    rng=np.random.default_rng(SEED)
    with np.load(prior_path,allow_pickle=False) as zz:prior={k:np.asarray(zz[k]).copy() for k in zz.files}
    mats=np.asarray(anchor['material'],float).reshape(-1)
    if mats.shape!=(3,):raise RuntimeError('Saved nominal material is not E1,E2,G12')
    datasets={}; lows=[]; highs=[]; stds=[]
    for reg in REGIONS:
        d,_,_=B5.prepare(root,reg)
        ds, all_features, train, scale = training_features(d, reg)
        datasets[reg]=(all_features, train, scale)
        lows.append(train[:,:3].min(0)); highs.append(train[:,:3].max(0))
        stds.append(train[:,:3].std(0))
    lo=np.max(lows,axis=0);hi=np.min(highs,axis=0)
    sd=np.min(stds,axis=0)
    if np.any(lo>=hi) or np.any(mats<=lo) or np.any(mats>=hi):
        raise RuntimeError('Nominal material outside overlapping training bounds')
    cases={};rows=[]
    for reg in REGIONS:
        all_features, train, scale = datasets[reg]
        q0=np.concatenate([np.asarray(anchor['c_'+f],float).ravel() for f in FACES[reg]])
        if len(q0)!=9:raise RuntimeError('Expected nine PCA interface coordinates')
        baseline=np.r_[mats,q0]
        qsd=np.maximum(train[:,3:].std(0),1e-10)
        qlo=train[:,3:].min(0);qhi=train[:,3:].max(0)
        # Exclude full original dataset and the 12 previously inspected B9A9 cases.
        previous=np.asarray(prior['x_'+reg],dtype=np.float64)
        if previous.shape!=(12,12) or not np.isfinite(previous).all():
            raise RuntimeError('Original B9A9 plan is incomplete for '+reg)
        excluded=np.vstack([all_features,previous])
        created=[]
        for i,grp in enumerate(GROUPS):
            for attempt in range(2000):
                if grp=='interface':mat=mats.copy()
                else:
                    delta=rng.uniform(-.70,.70,3)*(.45*sd)
                    mat=np.clip(mats+delta,lo+.02*(hi-lo),hi-.02*(hi-lo))
                if grp=='material':q=q0.copy()
                else:
                    delta=rng.uniform(-1,1,9)*(.32*qsd)
                    q=np.clip(q0+delta,qlo+.02*(qhi-qlo),qhi-.02*(qhi-qlo))
                x=np.r_[mat,q]
                if len(x)!=12 or not np.isfinite(x).all() or np.min(x[:3])<=0:continue
                if np.min(np.linalg.norm((excluded-x)/scale,axis=1))<.020:continue
                if np.linalg.norm((x-baseline)/scale)<.030:continue
                if created and np.min(np.linalg.norm((np.array(created)-x)/scale,axis=1))<.020:continue
                created.append(x)
                rows.append(dict(region=reg,job=f'H3_{"L" if reg=="inner_left" else "R"}{i+1:02d}',
                     group=grp,E1_MPa=float(x[0]),E2_MPa=float(x[1]),G12_MPa=float(x[2]),
                     nearest_existing_normalized=float(np.min(np.linalg.norm((excluded-x)/scale,axis=1)))))
                break
            else:raise RuntimeError('Could not find distinct unseen candidate for '+reg+' '+grp)
        cases[reg]=np.array(created,float)
    target=root/OUT
    npz=target/'B9A11W2H3_plan.npz';man=target/'B9A11W2H3_manifest.json'
    if write:
        target.mkdir(exist_ok=True)
        if npz.exists() or man.exists():raise FileExistsError('Frozen H3 plan exists. Never overwrite it: '+str(target))
        np.savez_compressed(npz,anchor_sha256=np.asarray(sha(anchor_path)),
            case_ids=np.asarray([f'H3_{i:02d}' for i in range(1,7)]),
            class_names=np.asarray(GROUPS), x_inner_left=cases['inner_left'], x_inner_right=cases['inner_right'])
        report=dict(stage='B9A11W2-H3',role='PRE-REGISTERED untouched independent fixed-q validation',
            seed=SEED,cases_per_region=6,case_count=12,anchor_sha256=sha(anchor_path),
            source_B9A9_plan_sha256=sha(prior_path),h3_plan_sha256=sha(npz),
            fixed_config=dict(method='Galerkin',modes=6,cap_rms_mm=5e-6,fd_mm=1e-6,ridge=1e-4,
                candidate_tag='pilot01'),rows=rows,locked=True,
            no_holdout_evaluation_or_tuning_during_planning=True)
        man.write_text(json.dumps(report,indent=2))
        print('H3 PLAN FROZEN:',npz,'\nMANIFEST:',man)
    else:
        print('H3 PLAN CHECK PASS | 12 unseen branch states | old B9A9 and B5 datasets excluded')
        for reg in REGIONS:
            print(reg,'E1/E2/G12 ranges',cases[reg][:,:3].min(0),cases[reg][:,:3].max(0))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('selftest','check','plan'),required=True)
    p.add_argument('--project',default='.')
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:generate(Path(a.project).expanduser().resolve(),a.stage=='plan')
if __name__=='__main__':main()
