"""EC04A3D4. Offline assignment of K11 solids using saved causal forecasts.
Run python replay.py. The default destination is a fresh, dated folder beside this file.
Dependencies: Python >=3.9, numpy. Matplotlib is optional for the figure.
"""
from pathlib import Path
import argparse, csv, datetime, hashlib, json, zipfile
import numpy as np

HOME = Path(__file__).resolve().parent
TOL = 1.e-4
BUDGET = 1944
FACETS = np.array([[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
SHAPES = ('pinned','x','xy')
RULES = ('fixed','history','lag','point','graph','graph_ec')

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def load_inputs(path=HOME/'inputs'):
    info = json.loads((path/'sources.json').read_text())
    check(info['active_threshold']==TOL, 'Incorrect activity threshold')
    files = []
    for key in ['mesh','POSTUR','SLOW']:
        f = path/(key+'.npz')
        check(hashlib.sha256(f.read_bytes()).hexdigest()==info['input_sha256'][f.name],
              'Bundled input changed: '+f.name)
        with np.load(f,allow_pickle=False) as z:
            files.append(dict(z))
    return files[0],dict(zip(['POSTUR','SLOW'],files[1:]))

class Mesh:
    def __init__(self,data):
        self.data = data
        self.xyz, self.conn = data['xyz'],data['conn']
        self.base = data['FIXED']
        self.area = data['area_mm2']
        self.xz = data['coords_xz_mm']
        self.ij = data['edge_index']
        self.w = data['edge_geometric_weight']
        self.deg = np.bincount(self.ij.ravel(),weights=np.tile(self.w,2),minlength=576)
        check(len(self.w)==1004 and np.all(self.deg>0) and np.isclose(self.area.sum(),192),
              'Cohesive graph dimensions')
        d = abs(self.xz[self.ij[1]]-self.xz[self.ij[0]])
        check(np.allclose(d[:,0]*6+d[:,1]/2,1,atol=1e-6)
              and np.allclose(self.w,np.where(d[:,0]>0.05,12,1/12))
              and len(np.unique(np.sort(self.ij.T,axis=1),axis=0))==1004, 'Metric graph changed')
        self.tile = np.floor(self.xz[:,0]*2).astype(int)
        c = self.xyz[self.conn[:9216]].mean(1)
        self.stile = np.floor(c[:,0]*2).astype(int)
        self.layer = np.floor(np.abs(c[:,1]-2)*4).astype(int)+1
        check(np.all(np.bincount(self.tile)==12) and
              np.all(np.bincount(self.stile*8+self.layer-1)==24), 'Expected K11 tiles')
        # Fixed comparison depends exclusively on roller locations at 4, 12 and 20 mm.
        x = (np.arange(48)+.5)/2.
        self.distance = np.minimum(abs(x-8.),abs(x-16.))
        self.pinned = np.unique(self.stile[self.base])
        self.cache = {}
        # Use shared node IDs, never coordinate matching across the paired plies.
        sides = {}
        shared = []
        for i,cn in enumerate(self.conn[:9216]):
            for f in cn[FACETS]:
                key = tuple(sorted(f))
                if key in sides:
                    shared.append([sides.pop(key),i,*key])
                else:
                    sides[key] = i
        pairs = np.array(shared)
        self.shared_i,self.shared_j = pairs[:,:2].T
        spans = np.ptp(self.xyz[pairs[:,2:]],axis=1)
        self.face_area = np.prod(np.sort(spans,axis=1)[:,1:],axis=1)
        self.support = np.array([[sides[tuple(sorted(f))] for f in cn.reshape(2,4)]
                                 for cn in self.conn[9216:]])
        self.nodes_per_elem = self.conn.ravel()
        self.total = np.bincount(self.nodes_per_elem,minlength=len(self.xyz))
        self.reference_checks()

    def reference_checks(self):
        for tag,expected in [('FIXED',(1584,132,300,228,92)),
                             ('LOCAL_ONLY',(1944,168,390,296,120)),
                             ('GRAPH',(1944,144,285,212,92))]:
            coh,cut,nf,area = self.geometry(self.data[tag])
            check(np.allclose([self.data[tag].sum(),coh.sum(),len(cut),nf,area],expected),
                  'R5H-B geometry check failed '+tag)
            if tag=='FIXED':
                check(np.array_equal(cut,np.sort(self.data['base_cut'])) and
                      np.array_equal(np.flatnonzero(coh)+9217,np.sort(self.data['base_coh'])),
                      'Original K11 cut not recovered')

    def geometry(self,solids):
        key = np.packbits(solids).tobytes()
        if key not in self.cache:
            a,b = solids[self.support].T
            check(np.array_equal(a,b), 'Split cohesive pair')
            local = np.concatenate([solids,a])
            cnt = np.bincount(self.conn[local].ravel(),minlength=len(self.total))
            cut = np.flatnonzero((cnt>0)&(cnt<self.total)).astype(np.int32)
            faces = solids[self.shared_i] != solids[self.shared_j]
            self.cache[key] = (a,cut,int(faces.sum()),float(self.face_area[faces].sum()))
        return self.cache[key]

    def smooth(self,v):
        # One explicit normalized step of K = d0.T @ diag(w) @ d0 on the interface.
        # The metric is fixed. This only smooths a risk score, never the damage field.
        i,j = self.ij
        flux = self.w*(v[i]-v[j])
        kv = np.bincount(i,weights=flux,minlength=576)-np.bincount(j,weights=flux,minlength=576)
        return v - 0.25*kv/self.deg

    def place(self, scores, plan, ntiles=36):
        check(scores.shape==(576,) and np.isfinite(scores).all(), 'Bad scores')
        score = np.bincount(self.tile,weights=self.area*scores,minlength=48)
        order = np.lexsort((np.arange(48),self.distance,-score))
        h = np.zeros(48,dtype=np.uint8)
        if plan=='pinned':
            # Retain the 1,584 original solids and add exactly 360 in five tiles.
            order = order[~np.isin(order,self.pinned)]
            h[order[:5]] = 3
        elif plan=='x':
            h[order[:27]] = 3
        elif plan=='xy':
            check(4<=ntiles<=48 and ntiles%4==0, 'Choose a multiple of four tiles')
            h[order[:ntiles]] = 2
            h[order[:ntiles//4]] = 3
        else:
            raise ValueError(plan)
        result = self.layer <= h[self.stile]
        if plan=='pinned':
            result |= self.base
        check(result.sum()==(54*ntiles if plan=="xy" else BUDGET),'Unequal solid budget')
        return result

def scores(mesh,current,point,graph):
    # The function has no next-state argument. Each row only sees state n, the
    # preceding state if present, and the saved one-step predictions made at n.
    d = current[:,:,1].astype(float)
    q = current[:,:,2].astype(float)
    check(d.shape==point.shape==graph.shape and np.isfinite(current).all(), 'Invalid inputs')
    check((np.diff(d,axis=0)>=-1e-7).all() and (np.diff(q,axis=0)>=-1e-7).all(),
          'Non-monotone reference history')
    lag = np.maximum(0,np.diff(d,axis=0,prepend=d[:1]))
    gn = np.maximum(0,graph-d)
    return dict(fixed=np.zeros_like(d),history=q*(1-d),lag=lag,
                point=np.maximum(0,point-d),graph=gn,graph_ec=np.array([mesh.smooth(x) for x in gn]))

def schedule(mesh,plan,risk,ntiles=36):
    return np.stack([mesh.place(row,plan,ntiles) for row in risk])

def fraction(num,den):
    return float(num/den) if den>0 else None

def evaluate(mesh,case,plan,rule,solids,t,delta):
    # Targets are used only in this evaluation and in the labelled offline oracle.
    active = delta>TOL
    mass = delta*mesh.area[None,:]
    rows,old,prior = [],None,None
    for n,solid in enumerate(solids):
        keep,cut,nf,area = mesh.geometry(solid)
        changed = 0 if old is None else int(np.count_nonzero(solid!=old))
        moved = 0 if prior is None else int(np.count_nonzero(keep!=prior))
        rows.append(dict(case=case,plan=plan,rule=rule,n=n,t_s=float(t[n]),next_s=float(t[n+1]),
                         fe_solids=int(solid.sum()),coh_cells=int(keep.sum()),cut_nodes=len(cut),
                         cut_faces=nf,cut_mm2=area,switched_solids=changed,switched_coh=moved,
                         active=int(active[n].sum()),covered_active=int((active[n]&keep).sum()),
                         total_increment=float(mass[n].sum()),covered_increment=float(mass[n,keep].sum())))
        old,prior = solid,keep
    def arr(k):
        return np.array([r[k] for r in rows])
    hit,total = arr('covered_active'),arr('active')
    numer,denom = arr('covered_increment'),arr('total_increment')
    onset = np.flatnonzero(total)
    changing = arr('switched_solids')
    summary = dict(case=case,plan=plan,rule=rule,steps=len(rows),fe_solids=rows[0]['fe_solids'],
                   coh_cells=rows[0]['coh_cells'],capture=fraction(numer.sum(),denom.sum()),
                   active_recall=fraction(hit.sum(),total.sum()),
                   onset_recall=fraction(hit[onset[0]],total[onset[0]]) if len(onset) else None,
                   active_frames_missed=int(np.sum((total>0)&(hit==0))),
                   cut_nodes_mean=float(arr('cut_nodes').mean()),cut_nodes_max=int(arr('cut_nodes').max()),
                   cut_faces_mean=float(arr('cut_faces').mean()),cut_mm2_mean=float(arr('cut_mm2').mean()),
                   changes=int((changing>0).sum()),switched_solids_mean=float(changing[1:].mean()),
                   moved_coh_total=int(arr('switched_coh').sum()))
    return summary, rows

def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def replay(mesh,cases):
    summaries,details,plans,sweep = [],[],{},[]
    for name,case in cases.items():
        t = case['times']
        now = case['current']
        check(len(t)==len(now)+1 and (np.diff(t)>0).all(),'Time steps')
        risk = scores(mesh,now,case['point'],case['graph'])
        # Freeze all causal choices before using any evaluation label.
        masks = {(p,r):schedule(mesh,p,risk[r]) for p in SHAPES for r in RULES}
        smaller = {(k,r):schedule(mesh,'xy',risk[r],k)
                   for k in range(4,36,4) for r in RULES}
        for ref in ('FIXED','LOCAL_ONLY','GRAPH'):
            masks['archive',ref] = np.broadcast_to(mesh.data[ref],(len(now),9216))
        truth = case['truth']
        check(np.allclose(now[1:],truth[:-1],atol=1e-7) and np.isfinite(truth).all(),'Label shift')
        delta = truth[:,:,1].astype(float)-now[:,:,1]
        check(delta.min()>=-1.e-7 and truth[:,:,1].max()<=1.000001,'Invalid reference increment')
        delta = np.maximum(delta,0)
        for p in SHAPES:
            masks[p,'oracle'] = schedule(mesh,p,delta)
        for (plan,rule),solid in masks.items():
            s,rows = evaluate(mesh,name,plan,rule,solid,t,delta)
            summaries.append(s)
            details.extend(rows)
            if rule!='oracle':
                plans[name+'__'+plan+'__'+rule]=np.packbits(solid,axis=1)
        for p in SHAPES:
            subset=[s for s in summaries if s['case']==name and s['plan']==p]
            ceiling=next(s['capture'] for s in subset if s['rule']=='oracle')
            check(all(s['capture']<=ceiling+1e-10 for s in subset),'Oracle dominance')
        for k in range(4,37,4):
            for rule in RULES+('oracle',):
                if k==36:
                    vals=next(r for r in summaries if r['case']==name and r['plan']=='xy' and r['rule']==rule)
                else:
                    sol = schedule(mesh,'xy',delta,k) if rule=='oracle' else smaller[k,rule]
                    vals,_ = evaluate(mesh,name,'xy',rule,sol,t,delta)
                    if rule!='oracle':
                        plans[name+'__xy'+str(54*k)+'__'+rule] = np.packbits(sol,axis=1)
                sweep.append(vals)
            best=sweep[-1]['capture']
            check(all(r['capture']<=best+1e-10 for r in sweep[-7:]),'Sweep oracle dominance')
    return summaries,details,plans,sweep

def report(rows,out):
    lines=['# K11 two-ply allocation replay','',
           'These are conditional one-step forecasts on two held-out histories, seed 11. '
           'Capture is the share of the area-weighted increase in maximum integration-point SDEG inside the selected FE footprint. '
           'Recall counts cell transitions with an increase above 0.0001. '
           'Switches count both incoming and outgoing solids, averaged over changes of time step including zero changes.','',
           'All new masks have 1,944 solids. The archived FIXED mask has 1,584. '
           'Oracle sees the next frame and bounds capture within each layout. '
           'The 3D reference uses conventional cohesive elements. No PF-CZM field, hybrid equilibrium or solve time is inferred here.','']
    for name in ('POSTUR','SLOW'):
        lines.extend(['## '+name,'','| Layout | Rule | Cells | Capture | Recall | First active step recall | Mean cut nodes | Mean switches |',
                     '|---|---|---:|---:|---:|---:|---:|---:|'])
        for r in rows:
            if r['case']==name:
                lines.append('| {plan} | {rule} | {coh_cells} | {capture:.2%} | {active_recall:.2%} | {onset_recall:.2%} | {cut_nodes_mean:.1f} | {switched_solids_mean:.1f} |'.format(**r))
        lines.append('')
    (out/'summary.md').write_text('\n'.join(lines),encoding='utf8')

def plot(rows,sweep,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained',sharex=True)
    colors=['#87663a','#226996','#118373']
    for j,case in enumerate(['POSTUR','SLOW']):
        for k,plan in enumerate(SHAPES):
            data=[r for r in rows if r['case']==case and r['plan']==plan and r['rule']!='oracle']
            for i,field in enumerate(['capture','cut_nodes_mean']):
                a=ax[i,j]
                a.bar(np.arange(len(data))+.245*(k-1),[r[field] for r in data],width=.235,
                      label=['Original core + 360','Mobile X','Mobile X and Y'][k],color=colors[k])
                a.set_axisbelow(True)
                a.grid(axis='y',color='#e2e7e6')
                a.spines[['top','right','left']].set_visible(False)
        ax[0,j].set_title(case,weight='bold')
        ax[0,j].set_ylim(0,1.04)
        ax[0,j].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax[1,j].set_xticks(np.arange(len(RULES)),['Fixed','History','Lag','Point','Graph','Graph + EC'],rotation=22,ha='right')
    ax[0,0].set_ylabel('Damage increment captured')
    ax[1,0].set_ylabel('Mean nodes on artificial cuts')
    ax[0,0].legend(loc='lower center',fontsize=9,frameon=False,ncol=3,bbox_to_anchor=(1.05,1.13))
    fig.suptitle('Two-ply K11  /  1,944 FE solids per assignment',weight='bold',fontsize=15)
    fig.savefig(out/'allocation.png',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(11.2,7.3),layout='constrained',sharex=True)
    for j,case in enumerate(['POSTUR','SLOW']):
        for rule,title,color,fmt in [
            ('fixed','Fixed','#91734c','o--'),('history','History','#778698','d:'),
            ('lag','Previous increment','#643982','s-'),('point','Pointwise','#c15e34','^--'),
            ('graph','Graph','#1e65a1','o-'),('graph_ec','Graph + EC','#08765c','x-')]:
            rr=[r for r in sweep if r['case']==case and r['rule']==rule]
            for i,key in enumerate(['capture','cut_nodes_mean']):
                a=ax[i,j]
                a.plot([r['fe_solids'] for r in rr],[r[key] for r in rr],fmt,ms=4,lw=1.65,
                       label=title,color=color)
                a.grid(color='#e3e8e8')
                a.spines[['top','right','left']].set_visible(False)
        ax[0,j].set_title(case,weight='bold')
        ax[0,j].set_ylim(0,1.04)
        ax[0,j].yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax[1,j].set_xticks(np.arange(216,1945,216))
        ax[1,j].tick_params(axis='x',labelsize=8,rotation=25)
        ax[1,j].set_xlabel('FE solids out of 9,216')
    ax[0,0].set_ylabel('Damage increment captured')
    ax[1,0].set_ylabel('Mean nodes on artificial cuts')
    ax[0,0].legend(loc='lower center',fontsize=9,frameon=False,ncol=6,bbox_to_anchor=(1.04,1.13))
    fig.suptitle('X–Y allocation across nine FE budgets',weight='bold',fontsize=15)
    fig.savefig(out/'budgets.png',dpi=160)
    plt.close(fig)

def layouts(data,case,plans,out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    # Only the choice of frame to illustrate is retrospective.
    inc=case['truth'][:,:,1]-case['current'][:,:,1]
    n=int(np.argmax(inc@data['area_mm2']))
    coords=data['xyz'][data['conn'][:9216]].mean(1)
    ix=np.floor(coords[:,0]*6).astype(int)
    iy=np.floor(coords[:,1]*4).astype(int)
    jx=np.floor(data['coords_xz_mm'][:,0]*6).astype(int)
    tt=case['times'][n:n+2]*1000
    fig,axes=plt.subplots(4,1,figsize=(11,8.8),layout='constrained',sharex=True)
    fig.suptitle('POSTUR  /  FE placement across both plies',fontsize=16,weight='bold')
    ax=axes[0]
    ax.plot((np.arange(144)+.5)/6,np.bincount(jx,weights=inc[n])/4,color='#ba511d',lw=1.8)
    ax.set_title('Observed increase in maximum SDEG, averaged across Z   •   %.2f to %.2f ms'%(tt[0],tt[1]),
                 loc='left',fontsize=11)
    ax.set_ylabel('Mean increase')
    ax.spines[['top','right']].set_visible(False)
    for a,(key,label) in zip(axes[1:],[
        ('xy1080__graph_ec','Graph + EC  /  1,080 solids'),
        ('xy1512__lag','Previous increment  /  1,512 solids'),
        ('xy__fixed','Fixed  /  1,944 solids')]):
        solid=np.unpackbits(plans['POSTUR__'+key][n])
        image=np.zeros((16,144),int)
        np.add.at(image,(iy,ix),solid)
        check(np.isin(image,[0,4]).all(),'Partial width selected')
        a.imshow(image,extent=(0,24,0,4),origin='lower',aspect='auto',interpolation='nearest',
                 cmap=ListedColormap(['#e3ebef','#14716a']),vmin=0,vmax=4)
        a.axhline(2,lw=1.4,color='#c05119')
        a.set_title(label,loc='left',fontsize=11,weight='bold')
        a.set_ylabel('Y (mm)')
        a.set_yticks([0,1,2,3,4])
        a.set_xlim(0,24)
        a.set_xticks(np.arange(0,25,2))
    axes[-1].set_xlabel('X (mm)')
    fig.supxlabel('Teal = FE    /    Gray = candidate surrogate region    /    Orange = cohesive plane at Y = 2 mm',
                  fontsize=10)
    fig.savefig(out/'layouts.png',dpi=160)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HOME/('run_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    ap.add_argument('--no-plot',action='store_true')
    a=ap.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    data,cases=load_inputs()
    mesh=Mesh(data)
    rows,steps,plans,sweep=replay(mesh,cases)
    table(out/'budget_sweep.csv',sweep)
    table(out/'metrics.csv',rows)
    table(out/'transitions.csv',steps)
    report(rows,out)
    np.savez_compressed(out/'solid_masks.npz',**plans)
    if not a.no_plot:
        try:
            plot(rows,sweep,out)
            layouts(data,cases['POSTUR'],plans,out)
        except ImportError:
            print('Plot skipped. Install matplotlib for the figure.')
    with zipfile.ZipFile(out/'D4_summary.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('summary.md','metrics.csv','allocation.png','budget_sweep.csv','budgets.png','layouts.png'):
            if (out/name).is_file():
                z.write(out/name,name)
    print('K11 checks passed. 228 POSTUR + 108 SLOW transitions.')
    print('Results',out)
    print('Compact report',out/'D4_summary.zip')

if __name__=='__main__':
    main()
