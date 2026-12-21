"""Predictive mesh selection: offline replay of EC04A3D3, group-disjoint calibration."""
import argparse,csv,json,zipfile,io,time,inspect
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
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--bounds',nargs=4,type=float,required=True,metavar=('XMIN','XMAX','YMIN','YMAX'));a=p.parse_args();o=a.out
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
    from EC04A2B3A1A_randomized_dataset import fields
    with zipfile.ZipFile(a.dataset) as z:
        manifest=json.loads(z.read('manifest.json'))
    params={g['realization']:g['parameters'] for g in manifest}
    cache={}; feature_rows=[]; feature_times={}
    xmin,xmax,ymin,ymax=a.bounds
    if not xmin<xmax or not ymin<ymax:raise ValueError('Invalid bounds')
    x=np.linspace(xmin,xmax,17);y=np.linspace(ymin,ymax,17);dx=x[1]-x[0];dy=y[1]-y[0]
    for rid in sorted({g[8]['realization'] for g in val+test}):
        t=time.perf_counter()
        # Scalar evaluation uses the same constitutive callback as the FE solver.
        c=np.array([[np.asarray(fields(float(xx),float(yy),params[rid])[1],dtype=float) for xx in x] for yy in y])
        if c.shape!=(17,17,3,3) or not np.isfinite(c).all():raise ValueError(f'Unexpected constitutive shape {rid}: {c.shape}')
        if np.min(np.linalg.eigvalsh(c))<=0:raise ValueError(f'Nonpositive stiffness {rid}')
        v=c[:,:,np.triu_indices(3)[0],np.triu_indices(3)[1]];scale=max(np.linalg.norm(v.mean((0,1))),1e-30);v=v/scale
        eig=np.linalg.eigvalsh(c);stat=np.r_[np.log(scale),v.mean((0,1)),v.std((0,1)),np.log(eig[:,:,-1]/eig[:,:,0]).mean()]
        gy,gx=np.gradient(v,dy,dx,axis=(0,1));grad=np.r_[np.sqrt(np.mean(gx**2,axis=(0,1))),np.sqrt(np.mean(gy**2,axis=(0,1)))]
        # Oriented edge differences with rectangular-grid dual/primal weights.
        ex=np.diff(v,axis=1);ey=np.diff(v,axis=0)
        wx=np.ones((17,1));wx[[0,-1]]=0.5;wy=np.ones((1,17));wy[:,[0,-1]]=0.5
        for side in (0,1):
            # Both boundary strips retained; no assumption about side numbering.
            ec=np.r_[np.sqrt(np.sum(ex**2*wx[:,:,None],axis=(0,1))*dy/dx),np.sqrt(np.sum(ey**2*wy[:,:,None],axis=(0,1))*dx/dy),np.sqrt(np.mean(ex[:,:4]**2,axis=(0,1))),np.sqrt(np.mean(ex[:,-4:]**2,axis=(0,1)))]
            cache[rid,side]=(stat,grad,ec)
        feature_times[rid]=time.perf_counter()-t
        feature_rows.append(dict(realization=rid,feature_s=feature_times[rid],**{f'f{i}':float(v) for i,v in enumerate(np.r_[stat,grad,ec])}))
    write(o/'features.csv',feature_rows)
    rows=[];calibration=[]
    modes=['fixed8','fixed16','fixed32','oracle']+[f'{m}_{gate}' for m in 'ABCDE' for gate in ('direct','mechanical','ec')]
    for model in 'ABCDE':
        def feat(g):
            r=g[8];s,d,e=cache[r['realization'],r['side']];base=[float(r[k]==v) for k,vs in cats.items() for v in vs]
            return np.r_[base, *({'A':[],'B':[s],'C':[s,d],'D':[s,e],'E':[s,d,e]}[model])]
        X=np.array([feat(g) for g in train]);mu=X.mean(0);sd=X.std(0);sd[sd<1e-10]=1
        def design(g):return np.r_[1.,np.clip((feat(g)-mu)/sd,-10,10)]
        X=np.array([design(g) for g in train]);models={};margins={};gates={}
        for n in M:
            Y=np.log(np.maximum(np.array([[g[n][k] for k in E] for g in train])/T,1e-12));reg=np.eye(X.shape[1])*10;reg[0,0]=0
            models[n]=np.linalg.solve(X.T@X+reg,X.T@Y)
            margins[n]=max(0.,max(float(np.max(np.log(np.maximum(np.array([g[n][k] for k in E])/T,1e-12))-design(g)@models[n])) for g in cal))
            for kind in ('mechanical','ec'):
                def ind(r):return r['mechanical_indicator'] if kind=='mechanical' else max(r['mechanical_indicator'],r['ec_indicator'])
                bad=[ind(g[n]) for g in cal if risk(g[n])>1];gates[n,kind]=min(bad) if bad else float('inf')
            calibration.append(dict(model=model,mesh=n,log_margin=margins[n],mechanical_gate=gates[n,'mechanical'],ec_gate=gates[n,'ec']))
        for g in test:
            t=time.perf_counter();xx=design(g);start=next((n for n in M if np.max(xx@models[n])+margins[n]<=0),32);predict_s=time.perf_counter()-t
            for mode in ([f'{model}_{k}' for k in ('direct','mechanical','ec')]+(modes[:4] if model=='A' else [])):
                overhead=0.;attempted=[]
                if mode.startswith('fixed'):attempted=[int(mode[5:])]
                elif mode=='oracle':attempted=[min((n for n in M if risk(g[n])<=1),key=lambda n:g[n]['cost_s'],default=32)]
                else:
                    overhead=predict_s+(feature_times[g[8]['realization']] if model!='A' else 0.)
                    kind=mode.split('_')[1]
                    for n in M[M.index(start):]:
                        attempted.append(n);r=g[n]
                        if kind=='direct' or n==32:break
                        v=r['mechanical_indicator'] if kind=='mechanical' else max(r['mechanical_indicator'],r['ec_indicator'])
                        if v<gates[n,kind]:break
                n=attempted[-1];r=g[n];rows.append(dict(method=mode,realization=r['realization'],family=r['family'],side=r['side'],trace_nodes=r['trace_nodes'],load=r['load'],initial_mesh=attempted[0],selected_mesh=n,attempted=';'.join(map(str,attempted)),failure=int(risk(r)>1),early_failure=int(n<32 and risk(r)>1),estimated_cost_s=sum(g[j]['cost_s'] for j in attempted)+overhead,predict_s=overhead,**{k:r[k] for k in E}))
    agg=[]
    for mode in modes:
        rr=[r for r in rows if r['method']==mode];agg.append(dict(method=mode,count=len(rr),failure_rate=float(np.mean([r['failure'] for r in rr])),early_failures=sum(r['early_failure'] for r in rr),mean_cost_s=float(np.mean([r['estimated_cost_s'] for r in rr])),**{k:float(np.mean([r[k] for r in rr])) for k in E},**{f'mesh{n}':sum(r['selected_mesh']==n for r in rr) for n in M}))
    write(o/'adaptive.csv',rows);write(o/'aggregate.csv',agg);write(o/'calibration.csv',calibration)
    for k in E+['failure_rate','mean_cost_s']:
        fig,ax=plt.subplots(figsize=(15,5));ax.bar([r['method'] for r in agg],[r[k]*(1000 if k=='mean_cost_s' else 100) for r in agg]);ax.set_ylabel(k+(' (ms)' if k=='mean_cost_s' else ' (%)'));ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(o/'plots'/f'{k}.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,5));bottom=np.zeros(len(agg))
    for n in M:
        v=np.array([r[f'mesh{n}'] for r in agg]);ax.bar([r['method'] for r in agg],v,bottom=bottom,label=str(n));bottom+=v
    ax.legend();ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(o/'plots/selection.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots();ax.scatter([r['mean_cost_s']*1000 for r in agg],[r['failure_rate']*100 for r in agg]);
    for r in agg:ax.annotate(r['method'],(r['mean_cost_s']*1000,r['failure_rate']*100),fontsize=7)
    ax.set(xlabel='Estimated cost (ms)',ylabel='Target violations (%)');fig.tight_layout();fig.savefig(o/'plots/cost_reliability.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,2));ax.axis('off');ax.text(.5,.5,'Material statistics / edge features → predicted mesh → mechanical / EC gate → accept or escalate',ha='center',va='center',bbox=dict(boxstyle='round',facecolor='white'));fig.savefig(o/'plots/method_diagram.png',dpi=130);plt.close(fig)
    s=dict(stage='EC04A3D3C',study=summary['study'],numerical_pass=bool(all(np.isfinite(r[k]) for r in rows for k in E+['estimated_cost_s'])),fit_ids=sorted(fitids),calibration_ids=sorted(calids),test_ids=sorted({g[8]['realization'] for g in test}),aggregate=agg,limitations='Offline replay; sampled constitutive features; full feature extraction charged per configuration; rectangular grid edge metrics, not a full elasticity complex; upstream operator tuning used all validation groups; empirical margins not certified; oracle defaults to 32 if no feasible mesh; costs include recorded indicator costs even for fixed and predictive-only methods.')
    (o/'summary.json').write_text(json.dumps(s,indent=2));
    with zipfile.ZipFile(o/'EC04A3D3C_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in list(o.glob('*.csv'))+list(o.glob('*.json'))+list((o/'plots').glob('*.png')):z.write(f,f.relative_to(o))
    print(json.dumps(s,indent=2))
if __name__=='__main__':main()
