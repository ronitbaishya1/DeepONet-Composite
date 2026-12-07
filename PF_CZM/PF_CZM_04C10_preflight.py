#!/usr/bin/env python3
"""Inspect existing 04C9 trajectory artifacts without loading object arrays or training.
This is a schema inventory, not a data split, validation result, or proof of independence.
"""
import argparse,csv,json,re,zipfile
from pathlib import Path
from numpy.lib import format as fmt

KNOWN=('BASE','Z8','S80','S120','SLOW','PREUR','POSTUR','G75','G125')

def tag(path):
    # Exact tokens only. Avoid claiming unknown cases are independent simulations.
    tokens=re.split(r'[^A-Z0-9]+',str(path).upper())
    found=[v for v in KNOWN if v in tokens]
    return found[0] if len(found)==1 else None

def headers(path):
    result=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('.npy'):continue
            with z.open(name) as f:
                version=fmt.read_magic(f)
                if version==(1,0):shape,order,dtype=fmt.read_array_header_1_0(f)
                elif version==(2,0):shape,order,dtype=fmt.read_array_header_2_0(f)
                else:shape,order,dtype=fmt._read_array_header(f,version)
            result.append(dict(key=name[:-4],shape=list(shape),dtype=str(dtype),object_dtype=bool(dtype.hasobject)))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not a.results.is_dir():raise FileNotFoundError(a.results)
    if a.out.exists() and any(a.out.iterdir()):raise RuntimeError('Protected nonempty output '+str(a.out))
    roots=sorted(x for x in a.results.iterdir() if x.is_dir() and re.match(r'PF_CZM_04C9[A-D](?:_|$)',x.name,re.I)); files=[]; manifests=[]; errors=[]
    for root in roots:
        for f in sorted(root.rglob('*.npz')):
            if f.name.startswith('._') or '__MACOSX' in f.parts:continue
            rel=str(f.relative_to(a.results));case=tag(rel)
            try:keys=headers(f)
            except Exception as e:errors.append(dict(path=rel,error=str(e)));continue
            files.append(dict(path=rel,stage=root.name,case_hint=case,group_hint='BASE_resolution_family' if case in ('BASE','Z8') else case,bytes=f.stat().st_size,arrays=keys))
        for f in sorted(root.rglob('*.json')):
            if 'manifest' in f.name.lower() or 'summary' in f.name.lower() or 'plan' in f.name.lower():manifests.append(str(f.relative_to(a.results)))
    protocol=dict(scope='Future benchmark after fracture validation; no network trained; grouping labels need manifest verification',comparisons=[
        dict(id='B0',model='Persistence or local constitutive baseline',graph=False,physics=False),
        dict(id='B1',model='Reduced-order model',graph=False,physics='as existing'),
        dict(id='B2',model='Conventional history-aware DeepONet',graph=False,physics=False),
        dict(id='B3',model='Graph-DeepONet, physical edges',graph=True,physics=False),
        dict(id='B4',model='Graph-DeepONet, degree-matched shuffled edges',graph='shuffled control',physics=False),
        dict(id='B5',model='Physics-informed conventional DeepONet',graph=False,physics=True),
        dict(id='B6',model='Physics-informed Graph-DeepONet',graph=True,physics=True)],
        controls=['Same causal history, parameters, loading, outputs and target trajectories','Same train/validation/test physical groups, random seeds and comparable parameter counts/training budgets','BASE and Z8 and other remeshes or time resamplings of same case must share group','No target-frame quantities, future true damage or future FEM responses as inputs','Compare one-step AND free-running rollout','No fitting scalers, hyperparameters or thresholds on test groups','Report model count, wall time, inference time and per-trajectory metrics','Test on genuinely held-out randomized physical cases, not node/frame splits'],
        metrics=['damage RMSE and relative L2','damage increment error and onset timing','localization/IoU with fixed damage threshold','damage gradient and crack-front error','irreversibility/energy residual','finite-difference response sensitivities','interface residual and FEM fraction for separate adaptive allocation experiment'],
        next='Inspect inventory and manifests, harmonize common causal feature schema and identify independent simulation families; then lock splits and train baselines.')
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'trajectory_inventory.json').write_text(json.dumps(dict(roots=[str(r) for r in roots],files=files,manifest_paths=manifests,errors=errors,physical_independence_verified=False,training_ready=False),indent=2)+'\n')
    (a.out/'graph_deeponet_benchmark_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    with (a.out/'array_inventory.csv').open('w',newline='') as f:
        fields=['path','stage','case_hint','group_hint','key','shape','dtype','object_dtype'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for doc in files:
            for k in doc['arrays']:w.writerow({**{v:doc[v] for v in fields[:4]},**k,'shape':str(k['shape'])})
    with zipfile.ZipFile(a.out/'PF_CZM_04C10_preflight_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(a.out.iterdir()):
            if f.suffix!='.zip':z.write(f,f.name)
    print('Stage directories:',len(roots),'NPZ artifacts:',len(files),'Read errors:',len(errors))
    print('Case hints (NOT independent counts):',sorted(set(x['case_hint'] for x in files if x['case_hint'])))
    print('Training-ready: False; verify manifests and physical grouping first.')
    if not files:print('No matching stage artifacts: verify local folder names and source locations.')
if __name__=='__main__':main()
