"""Predictive mesh selection: offline replay of EC04A3D3, group-disjoint calibration."""
import argparse,csv,json,zipfile,io,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
M=(8,16,32); E=['trace_error','physical_balance','reaction_error','energy_error']; T=np.array([.0015,.0016,.01,.005])
def risk(r): return max(np.array([r[k] for k in E])/T)
def write(p,rs):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();o=a.out
    if o.exists() and any(o.iterdir()):raise ValueError('Protected nonempty output')
    (o/'plots').mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.input) as z:
        summary=json.loads(z.read('summary.json')); raw=list(csv.DictReader(io.StringIO(z.read('comparison.csv').decode())))
    if not summary['numerical_pass']:raise ValueError('Source numerical audit failed')
    groups=defaultdict(dict)
    for r in raw:
        if r['method']!='corrected':continue
        for k in E+['cost_s','mechanical_indicator','ec_indicator']:r[k]=float(r[k])
        for k in ['mesh','side','trace_nodes']:r[k]=int(r[k])
        key=(r['split'],r['realization'],r['side'],r['trace_nodes'],r['load']);groups[key][r['mesh']]=r
    assert all(set(g)==set(M) for g in groups.values())
    val=[g for k,g in groups.items() if k[0]=='validation'];test=[g for k,g in groups.items() if k[0]=='test']
    ids=sorted({g[8]['realization'] for g in val}); assert not set(ids)&{g[8]['realization'] for g in test}
    # Stratified deterministic group split; no load/side leakage.
    fam=defaultdict(list)
    for rid in ids:fam[next(g[8]['family'] for g in val if g[8]['realization']==rid)].append(rid)
    fitids=set();calids=set()
    for v in fam.values():
        fitids.update(v[::2]);calids.update(v[1::2])
    if not calids:raise ValueError('Need at least two validation realizations in one family')
    train=[g for g in val if g[8]['realization'] in fitids];cal=[g for g in val if g[8]['realization'] in calids]
    cats={k:sorted({g[8][k] for g in train}) for k in ('family','load','side','trace_nodes')}
    def feat(g):return np.array([1.]+[float(g[8][k]==v) for k,vs in cats.items() for v in vs])
    X=np.array([feat(g) for g in train]); models={}; margins={}; gates={}; calibration=[]
    for n in M:
        Y=np.log(np.maximum(np.array([[g[n][k] for k in E] for g in train])/T,1e-12)); reg=np.eye(X.shape[1]);reg[0,0]=0
        models[n]=np.linalg.solve(X.T@X+reg,X.T@Y)
        # One-sided empirical worst calibration residual, not a certified bound.
        margins[n]=max(0.,max(float(np.max(np.log(np.maximum(np.array([g[n][k] for k in E])/T,1e-12))-feat(g)@models[n])) for g in cal))
        for mode in ('mechanical','ec'):
            def ind(r):return r['mechanical_indicator'] if mode=='mechanical' else max(r['mechanical_indicator'],r['ec_indicator'])
            bad=[ind(g[n]) for g in cal if risk(g[n])>1];gates[n,mode]=min(bad) if bad else float('inf')
        calibration.append(dict(mesh=n,log_margin=margins[n],mechanical_gate=gates[n,'mechanical'],ec_gate=gates[n,'ec'],fit_groups=len(fitids),calibration_groups=len(calids)))
    rows=[]
    modes=['fixed8','fixed16','fixed32','reactive_mechanical','reactive_ec','predictive','predictive_mechanical','predictive_ec','oracle']
    for g in test:
        t=time.perf_counter();x=feat(g);scores={n:float(np.max(x@models[n])+margins[n]) for n in M};start=next((n for n in M if scores[n]<=0),32);predict_s=time.perf_counter()-t
        for mode in modes:
            overhead=0.; attempted=[]
            if mode.startswith('fixed'):attempted=[int(mode[5:])]
            elif mode=='oracle':attempted=[min((n for n in M if risk(g[n])<=1),key=lambda n:g[n]['cost_s'],default=32)]
            elif mode=='predictive':attempted=[start];overhead=predict_s
            else:
                initial=start if mode.startswith('predictive') else 8;overhead=predict_s if mode.startswith('predictive') else 0.
                kind='ec' if mode.endswith('ec') else 'mechanical'
                for n in M[M.index(initial):]:
                    attempted.append(n);r=g[n];v=r['mechanical_indicator'] if kind=='mechanical' else max(r['mechanical_indicator'],r['ec_indicator'])
                    if n==32 or v<gates[n,kind]:break
            n=attempted[-1];r=g[n];rows.append(dict(method=mode,realization=r['realization'],family=r['family'],side=r['side'],trace_nodes=r['trace_nodes'],load=r['load'],initial_mesh=attempted[0],selected_mesh=n,attempted=';'.join(map(str,attempted)),failure=int(risk(r)>1),early_failure=int(n<32 and risk(r)>1),estimated_cost_s=sum(g[j]['cost_s'] for j in attempted)+overhead,predict_s=overhead,**{k:r[k] for k in E}))
    agg=[]
    for mode in modes:
        rr=[r for r in rows if r['method']==mode];agg.append(dict(method=mode,count=len(rr),failure_rate=float(np.mean([r['failure'] for r in rr])),early_failures=sum(r['early_failure'] for r in rr),mean_cost_s=float(np.mean([r['estimated_cost_s'] for r in rr])),**{k:float(np.mean([r[k] for r in rr])) for k in E},**{f'mesh{n}':sum(r['selected_mesh']==n for r in rr) for n in M}))
    write(o/'adaptive.csv',rows);write(o/'aggregate.csv',agg);write(o/'calibration.csv',calibration)
    for k in E+['failure_rate','mean_cost_s']:
        fig,ax=plt.subplots(figsize=(10,4));ax.bar([r['method'] for r in agg],[r[k]*(1000 if k=='mean_cost_s' else 100) for r in agg]);ax.set_ylabel(k+(' (ms)' if k=='mean_cost_s' else ' (%)'));ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(o/'plots'/f'{k}.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));bottom=np.zeros(len(agg))
    for n in M:
        v=np.array([r[f'mesh{n}'] for r in agg]);ax.bar([r['method'] for r in agg],v,bottom=bottom,label=str(n));bottom+=v
    ax.legend();ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(o/'plots/selection.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots();ax.scatter([r['mean_cost_s']*1000 for r in agg],[r['failure_rate']*100 for r in agg]);
    for r in agg:ax.annotate(r['method'],(r['mean_cost_s']*1000,r['failure_rate']*100),fontsize=7)
    ax.set(xlabel='Estimated cost (ms)',ylabel='Target violations (%)');fig.tight_layout();fig.savefig(o/'plots/cost_reliability.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,2));ax.axis('off');ax.text(.5,.5,'Input descriptors → predicted mesh → mechanical / EC gate → accept or escalate',ha='center',va='center',bbox=dict(boxstyle='round',facecolor='white'));fig.savefig(o/'plots/method_diagram.png',dpi=130);plt.close(fig)
    s=dict(stage='EC04A3D3B',study=summary['study'],numerical_pass=bool(all(np.isfinite(r[k]) for r in rows for k in E+['estimated_cost_s'])),fit_ids=sorted(fitids),calibration_ids=sorted(calids),test_ids=sorted({g[8]['realization'] for g in test}),aggregate=agg,limitations='Offline replay; categorical descriptors only; upstream operator tuning used all validation groups; empirical margins not certified; oracle defaults to 32 if no feasible mesh; costs include recorded indicator costs even for fixed and predictive-only methods.')
    (o/'summary.json').write_text(json.dumps(s,indent=2));
    with zipfile.ZipFile(o/'EC04A3D3B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in list(o.glob('*.csv'))+list(o.glob('*.json'))+list((o/'plots').glob('*.png')):z.write(f,f.relative_to(o))
    print(json.dumps(s,indent=2))
if __name__=='__main__':main()
