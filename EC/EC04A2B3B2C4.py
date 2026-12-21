#!/usr/bin/env python3
"""EC04A2B3B2C4: discrete-incidence / Hodge-feature ablation for the
33x33 material-to-condensed-operator learning problem.

IMPORTANT SCOPE:
The current learning_targets.npz contains material fields and reduced
log-stiffness targets, not nodal displacement, element strain/stress, mesh
connectivity, or interface traction fields. This script therefore tests a
valid DEC-inspired scalar 0-cochain feature construction on the structured
material grid: D0 m (edge coboundary), and D0^T H1 D0 m (0-form Hodge
Laplacian). It does NOT claim to enforce vector elasticity compatibility,
traction continuity, or FE-NO interface equilibrium. Those require the
actual FE mesh/topology and displacement/traction data.

Models: GNN-33 reference, GNN-33-R2 reference, DEC-Grad-GNN,
DEC-Hodge-GNN, and DEC-Hodge-only-GNN. Validation only; test/calibration
partitions are never loaded.
"""
import argparse, csv, json, math, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn

from EC04A2B3B2B import decode, metrics, require, write

N = 33
CHANNELS = 6
WIDTH = 32


def structured_incidence(n=N):
    """Oriented square-grid edges and faces; verify D1 @ D0 = 0.

    Horizontal edges point right; vertical edges point down. Face boundary
    is bottom + right - top - left, with a consistent orientation.
    """
    node = lambda i, j: i*n+j
    h_id, v_id = {}, {}
    src, dst, axis, hodge = [], [], [], []
    h = 1.0/(n-1)
    e = 0
    for i in range(n):
        for j in range(n-1):
            h_id[(i,j)] = e
            src.append(node(i,j)); dst.append(node(i,j+1)); axis.append(0)
            # Hodge star on a primal 1-cochain: dual-edge/primal-edge length.
            hodge.append(0.5 if i in (0,n-1) else 1.0)
            e += 1
    for i in range(n-1):
        for j in range(n):
            v_id[(i,j)] = e
            src.append(node(i,j)); dst.append(node(i+1,j)); axis.append(1)
            hodge.append(0.5 if j in (0,n-1) else 1.0)
            e += 1
    faces = []
    for i in range(n-1):
        for j in range(n-1):
            # D1 row: bottom + right - top - left.
            faces.append([h_id[(i,j)], v_id[(i,j+1)],
                          h_id[(i+1,j)], v_id[(i,j)]])
    # Each face's D1 D0 row is checked by signed endpoint incidence.
    max_d1d0 = 0.0
    for hb, vr, ht, vl in faces:
        # edge coboundary = value(dst)-value(src). The oriented loop closes.
        s = np.zeros(n*n, dtype=np.float64)
        for eid, sign in ((hb,1),(vr,1),(ht,-1),(vl,-1)):
            s[dst[eid]] += sign
            s[src[eid]] -= sign
        max_d1d0 = max(max_d1d0, float(np.max(np.abs(s))))
    return (np.asarray(src,np.int64), np.asarray(dst,np.int64),
            np.asarray(axis,np.int64), np.asarray(hodge,np.float32),
            max_d1d0, h)


class DECScalarFeatures(nn.Module):
    """Apply D0 to six scalar material 0-cochains and Hodge Laplacian."""
    def __init__(self, n=N):
        super().__init__()
        src,dst,axis,hodge,d1d0,h = structured_incidence(n)
        self.register_buffer('src', torch.tensor(src,dtype=torch.long))
        self.register_buffer('dst', torch.tensor(dst,dtype=torch.long))
        self.register_buffer('axis', torch.tensor(axis,dtype=torch.long))
        self.register_buffer('hodge', torch.tensor(hodge,dtype=torch.float32))
        self.register_buffer('degree', torch.zeros(n*n,dtype=torch.float32).index_add_(
            0,torch.tensor(src,dtype=torch.long),torch.tensor(hodge)).index_add_(
            0,torch.tensor(dst,dtype=torch.long),torch.tensor(hodge)).clamp_min(1e-8))
        self.n=n; self.h=h; self.d1d0=d1d0

    def forward(self, m):
        # m: [batch, nodes, 6], normalized material 0-cochains.
        b, nodes, c = m.shape
        delta = m[:,self.dst,:] - m[:,self.src,:]  # D0 m, edge 1-cochains
        gx = torch.zeros_like(m); gy = torch.zeros_like(m)
        cx = torch.zeros((nodes,1),device=m.device,dtype=m.dtype)
        cy = torch.zeros_like(cx)
        ex = self.axis == 0; ey = self.axis == 1
        # Midpoint-average edge derivatives back to incident nodes for features.
        for mask, out, count in ((ex,gx,cx),(ey,gy,cy)):
            ids = torch.nonzero(mask,as_tuple=False).flatten()
            if ids.numel():
                s=self.src[ids]; d=self.dst[ids]
                val=delta[:,ids,:]/self.h
                out.index_add_(1,s,val); out.index_add_(1,d,val)
                count.index_add_(0,s,torch.ones((len(ids),1),device=m.device,dtype=m.dtype))
                count.index_add_(0,d,torch.ones((len(ids),1),device=m.device,dtype=m.dtype))
        gx=gx/cx.clamp_min(1.0).view(1,nodes,1)
        gy=gy/cy.clamp_min(1.0).view(1,nodes,1)
        # Positive-semidefinite 0-form Hodge Laplacian: D0^T H1 D0.
        weighted=delta*self.hodge.view(1,-1,1)
        lap=torch.zeros_like(m)
        lap.index_add_(1,self.src,-weighted)
        lap.index_add_(1,self.dst, weighted)
        lap=lap/(self.h*self.h)
        return gx, gy, lap


# The grid message block matches the C3 implementation.
def make_grid_edges(n, radius=1):
    src,dst,edge=[],[],[]
    offsets=[]
    for di in range(-radius,radius+1):
        for dj in range(-radius,radius+1):
            if di==0 and dj==0: continue
            if radius==1:
                if abs(di)+abs(dj)!=1: continue
            else:
                if max(abs(di),abs(dj))>radius or abs(di)+abs(dj)>3: continue
            offsets.append((di,dj))
    for i in range(n):
        for j in range(n):
            d=i*n+j
            for di,dj in offsets:
                ii,jj=i+di,j+dj
                if 0<=ii<n and 0<=jj<n:
                    src.append(ii*n+jj); dst.append(d)
                    edge.append([di/(n-1),dj/(n-1)])
    degree=np.bincount(dst,minlength=n*n).astype(np.float32)
    return (torch.tensor(src,dtype=torch.long),torch.tensor(dst,dtype=torch.long),
            torch.tensor(edge,dtype=torch.float32),torch.tensor(degree[None,:,None]))


class GridMessageBlock(nn.Module):
    def __init__(self,width,n,radius=1):
        super().__init__()
        src,dst,edge,degree=make_grid_edges(n,radius)
        self.register_buffer('src',src); self.register_buffer('dst',dst)
        self.register_buffer('edge',edge); self.register_buffer('degree',degree.clamp_min(1))
        self.message=nn.Sequential(nn.Linear(2*width+2,width),nn.ReLU(),nn.Linear(width,width))
        self.update=nn.Sequential(nn.Linear(2*width,width),nn.ReLU(),nn.Linear(width,width))
    def forward(self,h):
        b=h.shape[0]; e=self.edge.unsqueeze(0).expand(b,-1,-1)
        msg=self.message(torch.cat((h[:,self.dst],h[:,self.src],e),dim=-1))
        agg=torch.zeros_like(h).index_add(1,self.dst,msg)/self.degree
        return h+self.update(torch.cat((h,agg),dim=-1))


class MaterialOperatorGNN(nn.Module):
    def __init__(self,kind='base',radius=1,derived_mean=None,derived_std=None):
        super().__init__()
        self.kind=kind; self.radius=radius
        self.dec=DECScalarFeatures(N) if kind!='base' else None
        # Derived features are normalized with training-only statistics.
        if kind!='base':
            self.register_buffer('derived_mean',torch.tensor(derived_mean,dtype=torch.float32).view(1,1,-1))
            self.register_buffer('derived_std',torch.tensor(derived_std,dtype=torch.float32).view(1,1,-1))
        self.lift=nn.Linear(self.input_channels(kind),WIDTH)
        self.blocks=nn.ModuleList([GridMessageBlock(WIDTH,N,radius) for _ in range(3)])
        self.pool=nn.AdaptiveAvgPool2d((4,4))
        self.head=nn.Sequential(nn.Linear(WIDTH*16+1,128),nn.ReLU(),nn.Linear(128,153))
        t=torch.linspace(0,1,N); xx,zz=torch.meshgrid(t,t,indexing='ij')
        self.register_buffer('coords',torch.stack((xx,zz),dim=0)[None])
    @staticmethod
    def input_channels(kind):
        return {'base':9,'grad':21,'hodge':27,'hodge_only':15}[kind]
    def forward(self,x):
        b=x.shape[0]; side=x[:,-1:]
        m=x[:,:-1].reshape(b,N,N,6).permute(0,3,1,2)
        m_nodes=m.permute(0,2,3,1).reshape(b,N*N,6)
        parts=[m_nodes]
        if self.kind!='base':
            gx,gy,lap=self.dec(m_nodes)
            if self.kind=='grad': derived=torch.cat((gx,gy),dim=-1)
            elif self.kind=='hodge': derived=torch.cat((gx,gy,lap),dim=-1)
            elif self.kind=='hodge_only': derived=lap
            derived=(derived-self.derived_mean)/self.derived_std
            parts.append(derived)
        coords=self.coords.expand(b,-1,-1,-1).permute(0,2,3,1).reshape(b,N*N,2)
        side_nodes=side[:,:,None].expand(-1,-1,N*N).transpose(1,2)
        parts.extend((coords,side_nodes))
        h=self.lift(torch.cat(parts,dim=-1)).relu()
        for block in self.blocks: h=block(h)
        h=h.reshape(b,N,N,WIDTH).permute(0,3,1,2)
        return self.head(torch.cat((self.pool(h).flatten(1),side),dim=1))


def derive_numpy_features(xn,kind):
    """Training-statistics helper using exactly the same D0/H1 construction."""
    if kind=='base': return None
    op=DECScalarFeatures(N)
    with torch.no_grad():
        m=torch.tensor(xn.reshape(len(xn),N*N,6),dtype=torch.float32)
        gx,gy,lap=op(m)
        if kind=='grad': z=torch.cat((gx,gy),dim=-1)
        elif kind=='hodge': z=torch.cat((gx,gy,lap),dim=-1)
        else: z=lap
        return z.cpu().numpy()


def build(name,stats=None):
    if name=='GNN-33': return MaterialOperatorGNN('base',1)
    if name=='GNN-33-R2': return MaterialOperatorGNN('base',2)
    if name=='DEC-Grad-GNN': return MaterialOperatorGNN('grad',1,*stats['grad'])
    if name=='DEC-Hodge-GNN': return MaterialOperatorGNN('hodge',1,*stats['hodge'])
    if name=='DEC-Hodge-only-GNN': return MaterialOperatorGNN('hodge_only',1,*stats['hodge_only'])
    raise ValueError(name)


def plot_dec_schematic(plot_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Circle
    # Diagram 1: discrete 0/1/2-cochain sequence on one square cell.
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 2.5); ax.set_aspect('equal'); ax.axis('off')
    pts={(0,0):(0,0),(1,0):(2,0),(0,1):(0,2),(1,1):(2,2)}
    for (i,j),(x,y) in pts.items():
        ax.add_patch(Circle((x,y),0.075,color='#2563eb',zorder=3))
        ax.text(x+0.12,y+0.12,f'$v_{{{i}{j}}}$',fontsize=11)
    edges=[((0,0),(1,0),'$e_1$'),((1,0),(1,1),'$e_2$'),((0,1),(1,1),'$e_3$'),((0,0),(0,1),'$e_4$')]
    for a0,b0,label in edges:
        x1,y1=pts[a0]; x2,y2=pts[b0]
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.8,color='#0d9488'))
        ax.text((x1+x2)/2+0.08,(y1+y2)/2+0.08,label,fontsize=11)
    ax.text(1,1,'$f$',ha='center',va='center',fontsize=17,color='#d97706')
    ax.text(1,-0.38,'$D_0: C^0\\rightarrow C^1$',ha='center',fontsize=12)
    ax.text(1,2.35,'$D_1: C^1\\rightarrow C^2$',ha='center',fontsize=12)
    ax.set_title('Structured-grid incidence complex: $D_1D_0=0$')
    fig.tight_layout(); fig.savefig(plot_dir/'dec_incidence_complex.png',dpi=170); plt.close(fig)
    # Diagram 2: actual feature pipeline implemented in this script.
    fig, ax = plt.subplots(figsize=(10,3.8)); ax.axis('off'); ax.set_xlim(0,10); ax.set_ylim(0,4)
    boxes=[(0.2,1.35,1.65,1.2,'Material field\\n$ m\\in C^0 $'),
           (2.25,1.35,1.65,1.2,'Incidence\\n$D_0m$'),
           (4.3,2.35,1.65,1.0,'Edge coboundary\\nDirectional gradients'),
           (4.3,0.55,1.65,1.0,'Hodge Laplacian\\n$D_0^TH_1D_0m$'),
           (6.4,1.35,1.45,1.2,'Feature fusion\\n+ GNN'),
           (8.25,1.35,1.5,1.2,'Reduced operator\\n153 coefficients')]
    for x,y,w,h0,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h0,boxstyle='round,pad=0.08',fc='#eef4ff',ec='#4776a8',lw=1.2))
        ax.text(x+w/2,y+h0/2,label,ha='center',va='center',fontsize=9.5)
    arrows=[((1.85,1.95),(2.25,1.95)),((3.9,1.95),(4.3,2.85)),((3.9,1.95),(4.3,1.05)),((5.95,2.85),(6.4,2.05)),((5.95,1.05),(6.4,1.75)),((7.85,1.95),(8.25,1.95))]
    for p1,p2 in arrows: ax.annotate('',xy=p2,xytext=p1,arrowprops=dict(arrowstyle='->',lw=1.4,color='#0d9488'))
    ax.set_title('EC04A2B3B2C4: scalar material 0-cochain feature ablation (not full elasticity DEC)')
    fig.tight_layout(); fig.savefig(plot_dir/'dec_feature_pipeline.png',dpi=170); plt.close(fig)


def main(a):
    torch.set_num_threads(a.threads)
    ds_summary=json.loads((a.dataset/'summary.json').read_text())
    require(ds_summary.get('numerical_pass',False),'Parent dataset numerical audit failed')
    if a.study=='standard': require(ds_summary.get('training_dataset_ready',False),'Standard study requires expanded dataset')
    with np.load(a.dataset/'learning_targets.npz',allow_pickle=False) as d:
        split_all=d['split']; mask=np.isin(split_all,['train','validation'])
        split=split_all[mask]; ids=d['realization'][mask]; side=d['side'][mask]
        X=d['features'][mask]; Y=d['log_targets'][mask]
        bases=np.stack([d['basis0'],d['basis1']])
        data_keys=list(d.files)
    tr=split=='train'; va=split=='validation'
    require(tr.any() and va.any(),'Missing train/validation operators')
    require(not set(ids[tr]) & set(ids[va]),'Realization leakage between train and validation')
    require(X.shape[1:]==(N,N,CHANNELS),f'Expected (N,33,33,6), got {X.shape}')
    truth=decode(Y[va],'log')
    ym=Y[tr].mean(0); ys=Y[tr].std(0); ys=np.where(ys>1e-10,ys,1.0)
    ztrain=torch.tensor((Y[tr]-ym)/ys,dtype=torch.float32)
    # Preserve C3 material-channel normalization exactly; coordinates and side
    # retain their original [0,1] / {-1,+1} representations.
    mu=X[tr].mean(axis=(0,1,2)); sd=X[tr].std(axis=(0,1,2)); sd=np.where(sd>1e-12,sd,1.0)
    Xn=(X-mu)/sd
    # Build DEC feature statistics from training operators only.
    kinds=['grad','hodge','hodge_only']; stats={}
    for kind in kinds:
        z=derive_numpy_features(Xn[tr],kind)
        dm=z.mean(axis=(0,1),keepdims=False); ds=z.std(axis=(0,1),keepdims=False)
        ds=np.where(ds>1e-8,ds,1.0); stats[kind]=(dm,ds)
    Xflat=np.column_stack((Xn.reshape(len(Xn),-1),2*side-1))
    xt=torch.tensor(Xflat[tr],dtype=torch.float32); xv=torch.tensor(Xflat[va],dtype=torch.float32)
    out=a.out
    require(not out.exists() or not any(out.iterdir()),f'Output folder already exists and is not empty: {out}')
    out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(); (out/'plots').mkdir()
    plot_dec_schematic(out/'plots')
    names=['GNN-33','GNN-33-R2','DEC-Grad-GNN','DEC-Hodge-GNN','DEC-Hodge-only-GNN']
    seeds=[42] if a.study=='check' else [42,43,44]
    epochs=5 if a.study=='check' else a.epochs
    batch=16; rows=[]; runrows=[]; hist=[]
    for name in names:
        for seed in seeds:
            torch.manual_seed(seed)
            model=build(name,stats)
            opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
            rng=torch.Generator().manual_seed(seed); best=None; start=time.perf_counter()
            for ep in range(1,epochs+1):
                model.train(); perm=torch.randperm(len(xt),generator=rng); tsum=0.0
                for ix in perm.split(batch):
                    opt.zero_grad(set_to_none=True); pred=model(xt[ix]); loss=(pred-ztrain[ix]).square().mean()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
                    tsum+=float(loss.detach())*len(ix)
                if ep==1 or ep%5==0 or ep==epochs:
                    model.eval()
                    with torch.no_grad(): pz=torch.cat([model(v) for v in xv.split(batch)]).cpu().numpy()
                    pred=decode(pz*ys+ym,'log')
                    rr=[dict(realization=str(r),side=int(si),family=str(r).rsplit('_',1)[0],
                             **metrics(pp,tt,bases[si])) for r,si,pp,tt in zip(ids[va],side[va],pred,truth)]
                    score=float(np.mean([r['worst_energy'] for r in rr]))
                    hist.append(dict(model=name,seed=seed,epoch=ep,train_loss=tsum/len(xt),validation_score=score))
                    if best is None or score<best[0]:
                        best=(score,ep,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},rr)
            fit=time.perf_counter()-start; score,bep,state,bestrows=best; model.load_state_dict(state); model.eval()
            with torch.no_grad():
                _=model(xv[:min(batch,len(xv))]); t0=time.perf_counter()
                for _ in range(10): _=torch.cat([model(v) for v in xv.split(batch)])
                infer=(time.perf_counter()-t0)/(10*len(xv))
            params=sum(p.numel() for p in model.parameters())
            torch.save(dict(state=state,model=name,feature_mean=mu,feature_std=sd,target_mean=ym,
                            target_std=ys,bases=bases,seed=seed,derived_stats={k:{'mean':v[0],'std':v[1]} for k,v in stats.items()},
                            dec_hodge='dual-edge/primal-edge; boundary dual lengths halved',grid_resolution=N),
                       out/'models'/f'{name}_{seed}.pt')
            rows.extend(dict(model=name,seed=seed,**r) for r in bestrows)
            runrows.append(dict(model=name,seed=seed,best_epoch=bep,parameters=params,fit_seconds=fit,
                inference_seconds_per_operator=infer,
                **{k:float(np.mean([r[k] for r in bestrows])) for k in ['stiffness','reaction','displacement','energy','worst_energy']},
                max_worst_energy=max(r['worst_energy'] for r in bestrows),
                max_symmetry=max(r['symmetry'] for r in bestrows),max_rigid=max(r['rigid'] for r in bestrows),
                min_eigenvalue=min(r['min_eigenvalue'] for r in bestrows)))
            print(f'{name} seed={seed} best_epoch={bep} mean_generalized_energy={score:.6f} params={params}',flush=True)
    write(out/'validation.csv',rows); write(out/'runs.csv',runrows); write(out/'history.csv',hist)
    aggregate=[]; family=[]
    for name in names:
        q=[r for r in runrows if r['model']==name]
        aggregate.append(dict(model=name,seeds=len(q),parameters=q[0]['parameters'],
            **{k:float(np.mean([r[k] for r in q])) for k in ['stiffness','reaction','displacement','energy','worst_energy','inference_seconds_per_operator']},
            worst_energy_seed_std=float(np.std([r['worst_energy'] for r in q])),
            max_worst_energy=max(r['max_worst_energy'] for r in q),max_symmetry=max(r['max_symmetry'] for r in q),
            max_rigid=max(r['max_rigid'] for r in q),min_eigenvalue=min(r['min_eigenvalue'] for r in q)))
        for fam in sorted({r['family'] for r in rows}):
            fq=[r for r in rows if r['model']==name and r['family']==fam]
            family.append(dict(model=name,family=fam,count=len(fq),
                **{k:float(np.mean([r[k] for r in fq])) for k in ['stiffness','reaction','displacement','energy','worst_energy']}))
    write(out/'aggregate.csv',aggregate); write(out/'family.csv',family)
    # Explicit algebraic DEC audit: D1 D0=0 and Hodge Laplacian PSD.
    src,dst,axis,hodge,d1d0,h=structured_incidence(N)
    rng=np.random.default_rng(123); q=rng.normal(size=N*N); dq=q[dst]-q[src]
    lap=np.zeros(N*N); np.add.at(lap,src,-hodge*dq); np.add.at(lap,dst,hodge*dq)
    dec_psd=float(q@lap); qconst=np.ones(N*N,dtype=np.float64); dconst=qconst[dst]-qconst[src]
    lapconst=np.zeros(N*N); np.add.at(lapconst,src,-hodge*dconst); np.add.at(lapconst,dst,hodge*dconst)
    dec_const=float(np.linalg.norm(lapconst))
    dec_audit=dict(grid=[N,N],nodes=N*N,edges=len(src),faces=(N-1)*(N-1),
        max_abs_D1D0=float(d1d0),hodge_laplacian_random_quadratic=float(dec_psd),
        hodge_constant_null_residual=dec_const,incidence_exact_sequence_pass=bool(d1d0<1e-12),
        hodge_psd_pass=bool(dec_psd>=-1e-9))
    (out/'dec_audit.json').write_text(json.dumps(dec_audit,indent=2))
    # Scope audit: current dataset cannot support full elasticity DEC claims.
    requirements=dict(dataset_keys=data_keys,
        available={'material_fields':'features' in data_keys,'reduced_log_stiffness':'log_targets' in data_keys,
                   'mesh_node_coordinates':False,'element_connectivity':False,'nodal_displacement':False,
                   'element_strain':False,'element_stress':False,'interface_traction':False},
        conclusion='This run tests scalar material 0-cochain incidence/Hodge features only. It does not enforce vector displacement-strain compatibility or FE-NO traction equilibrium.')
    (out/'data_requirements.json').write_text(json.dumps(requirements,indent=2))
    passed=all(np.isfinite(r[k]) for r in runrows for k in ['stiffness','reaction','displacement','energy','worst_energy','min_eigenvalue','max_symmetry','max_rigid']) and all(
        r['min_eigenvalue']>0 and r['max_symmetry']<1e-8 and r['max_rigid']<1e-8 for r in runrows)
    summary=dict(stage='EC04A2B3B2C4',study=a.study,models=len(names),runs=len(runrows),
        training_operators=int(tr.sum()),validation_operators=int(va.sum()),
        best_model=min(aggregate,key=lambda r:r['worst_energy'])['model'],
        selection_metric='mean worst generalized energy error',numerical_pass=bool(passed),
        dec_incidence_pass=dec_audit['incidence_exact_sequence_pass'],hodge_psd_pass=dec_audit['hodge_psd_pass'],
        test_evaluated=False,calibration_evaluated=False,
        scope='DEC-inspired scalar material-field feature ablation; not full elasticity DEC compatibility.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(out/'EC04A2B3B2C4_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and f.suffix in ['.csv','.json','.png']:
                z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True)
    require(passed,'Mechanical numerical audit failed')
    require(dec_audit['incidence_exact_sequence_pass'] and dec_audit['hodge_psd_pass'],'DEC algebraic audit failed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--study',choices=['check','standard'],required=True)
    p.add_argument('--epochs',type=int,default=200); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--lr',type=float,default=0.001); p.add_argument('--weight-decay',type=float,default=0.001)
    main(p.parse_args())
