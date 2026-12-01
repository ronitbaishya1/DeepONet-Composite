#!/usr/bin/env python3
"""04B: prescribed healthy-history fracture pilot, N-mm-MPa. No FE equilibrium.
Cell-centered finite-volume gradient; equal quadrature weights for rectangular COH3D8.
All strengths/toughness are assumptions. Resampled fields are not new FE solutions.
"""
import argparse, csv, json, time, hashlib
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K=162150.; ST=np.array([20.,8.,8.]); GI=.3; GII=.8; ETA=1.6

def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False))
def csvout(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def mesh(nx,nz):
    dx,dz=24/nx,8/nz; x=(np.arange(nx)+.5)*dx;z=(np.arange(nz)+.5)*dz
    xx,zz=np.meshgrid(x,z); xy=np.c_[xx.ravel(),zz.ravel()]; idx=np.arange(nx*nz).reshape(nz,nx)
    ex=np.c_[idx[:,:-1].ravel(),idx[:,1:].ravel()];ez=np.c_[idx[:-1].ravel(),idx[1:].ravel()]; ed=np.vstack([ex,ez]);w=np.r_[np.full(len(ex),dz/dx),np.full(len(ez),dx/dz)]
    b=sparse.coo_matrix((np.tile([-1.,1.],len(ed)),(np.repeat(np.arange(len(ed)),2),ed.ravel())),shape=(len(ed),len(xy))).tocsr(); L=b.T@sparse.diags(w)@b
    return dict(nx=nx,nz=nz,dx=dx,dz=dz,xy=xy,area=np.full(len(xy),dx*dz),edge=ed,w=w,B=b,L=L)
def source(path):
    s=json.loads((path/'summary.json').read_text());g=json.loads((path/'interface_graph.json').read_text()); f=path/'full_interface_history.npz'
    if not s['audit_pass'] or not s['extraction_ready_for_next_step']: raise ValueError('04A audit not passed')
    if s['strength_assumptions_MPa']!=ST.tolist() or s['stiffness_N_per_mm3']!=[K]*3: raise ValueError('Unexpected 04A parameters')
    with np.load(f,allow_pickle=False) as a:
        labels=a['labels']; xy=a['centers_xz_mm']; times=a['times']; keys=a['raw_ip_keys']; raw=a['raw_inferred_separation']; rawQ=a['raw_Q']; areas=a['areas_mm2']; edges=a['physical_edges']
    order=np.lexsort((xy[:,0],xy[:,1]));labels=labels[order];m=mesh(144,4)
    if not np.allclose(xy[order],m['xy'],atol=1e-8) or not np.allclose(areas[order],m['area']):raise ValueError('Unexpected geometry')
    lookup={int(v):i for i,v in enumerate(labels)}; iplookup={tuple(k):i for i,k in enumerate(keys)}
    ip=np.array([[iplookup[(int(l),j)] for j in range(1,5)] for l in labels]);delta=raw[:,ip,:]
    if not np.isfinite(delta).all() or not np.all(np.diff(times)>0) or np.max(abs(delta[0]))>1e-15:raise ValueError('Bad history')
    expected={tuple(sorted((int(labels[i]),int(labels[j])))) for i,j in m['edge']};actual={tuple(sorted(map(int,e))) for e in edges};ge={tuple(sorted(map(int,e))) for e in g['edges']}
    if expected!=actual or expected!=ge: raise ValueError('Graph topology mismatch')
    q=kin(delta,ST)[0];err=float(np.max(abs(q-rawQ[:,ip])))
    if err>1e-9:raise ValueError('Raw Q mismatch')
    names=list(g['patches']); owner=np.full(len(labels),-1); costs=[];local=[]
    for j,n in enumerate(names):
        p=g['patches'][n]; costs.append(len(p['solid_elements']));local.append(p['side']=='LOCAL')
        for e in p['cohesive_elements_shared']:
            i=lookup[e]
            if owner[i]!=-1:raise ValueError('Duplicate patch assignment')
            owner[i]=j
    if np.any(owner<0) or sum(costs)!=9216:raise ValueError('Patch mapping mismatch')
    adj=np.zeros((len(names),len(names)))
    for i,j in g['patch_edges']:a,b=names.index(i),names.index(j);adj[a,b]=adj[b,a]=1
    return m,times,delta,labels,dict(names=names,owner=owner,cost=np.array(costs),local=np.array(local),adj=adj),dict(raw_Q_max_error=err,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),frames=len(times),peak_Q=float(q.max()),historical_Q=float(q[np.argmin(abs(times-.0255))].max()))
def kin(delta,st):
    b=K*delta.copy();b[...,0]=np.maximum(b[...,0],0);Y=np.sum(b*b,axis=-1)/(2*K); Q=np.sum((b/st)**2,axis=-1);beta=np.divide(np.sum(b[...,1:]**2,axis=-1),2*K*Y,out=np.zeros_like(Y),where=Y>0)
    return Q,Y,beta,b

def cal(beta,st,gi,gii):
    if st[1]!=st[2]:raise ValueError('This pilot assumes equal shear strengths')
    y0=.5/((1-beta)*K/st[0]**2+beta*K/st[1]**2); G=gi+(gii-gi)*beta**ETA;c=1-y0/G
    if np.any(c<=0):raise ValueError('Gc must exceed initiation energy')
    return y0,G,c

def mapping(v,A):
    d=v/A; q=d*(2-d);den=1+(A-1)*q;return A*q/den,2*(1-d)/den**2

def local_update(Q,c,old):return np.clip((1-1/np.sqrt(np.maximum(Q,1e-300)))/c,old,1)

def local_sim(m,delta,st,gi,gii):
    Q,Y,beta,b=kin(delta,st); y0,G,c=cal(beta,st,gi,gii); D=np.zeros_like(Q);diss=np.zeros(len(Q));work=np.zeros(len(Q));stored=np.zeros(len(Q));told=np.zeros_like(delta[0]);weights=m['area'][:,None]/delta.shape[2]
    for k in range(len(Q)):
        old=D[k-1] if k else np.zeros_like(Q[0]);D[k]=local_update(Q[k],c[k],old);inc=y0[k]*(D[k]-old)/((1-c[k]*D[k])*(1-c[k]*old));diss[k]=(diss[k-1] if k else 0)+np.sum(weights*inc)
        t=(1-D[k,...,None])*b[k];t[...,0]+=K*np.minimum(delta[k,...,0],0);stored[k]=np.sum(weights*((1-D[k])*Y[k]+.5*K*np.minimum(delta[k,...,0],0)**2))
        if k:work[k]=work[k-1]+np.sum(weights[...,None]*.5*(t+told)*(delta[k]-delta[k-1]))
        told=t
    return dict(D=D,diss=diss,work=work,stored=stored,Q=Q,beta=beta)

def surface(m,delta,st,gi,gii,ell,bref=.5):
    Q,Y,beta,b=kin(delta,st); y0,G,c=cal(beta,st,gi,gii);yr,gr,_=cal(np.array(bref),st,gi,gii); A=float(gr/yr); kg=float(gr*ell**2);area=m['area']; weights=area[:,None]/delta.shape[2];L=m['L']; scale=float(area.min()*yr)
    v=np.zeros(len(area)); Dold=np.zeros(len(area)); vs=[]; Ds=[];diss=[];grad=[];work=[];stored=[];res=[]; incs=[];told=np.zeros_like(delta[0]);total=ww=0.;start=time.perf_counter()
    for k in range(len(delta)):
        prev=v.copy(); lv=L@prev; yy=Y[k]; y=y0[k];cc=c[k];den0=1-cc*Dold[:,None]
        def fun(z):
            D,dp=mapping(z,A);den=1-cc*D[:,None];diff=D-Dold; dd=z-prev; val=np.sum(weights*(y*diff[:,None]/(den*den0)-yy*diff[:,None]))+kg/A**2*(dd@(L@dd)+2*dd@lv)
            jac=dp*np.sum(weights*(y/den**2-yy),axis=1)+2*kg/A**2*(L@z)
            return val/scale,jac/scale
        # Independent cell limit is a monotone scalar equation in D.
        if ell==0:
            lo=Dold.copy();hi=np.ones_like(lo)
            for _ in range(55):
                mid=(lo+hi)/2; r=np.mean(y/(1-cc*mid[:,None])**2-yy,axis=1);lo=np.where(r<0,mid,lo);hi=np.where(r>=0,mid,hi)
            dl=(lo+hi)/2; q=dl/(A-(A-1)*dl);v=A*q/(1+np.sqrt(np.maximum(0,1-q)));v=np.maximum(v,prev)
        else:
            _,gg=fun(prev)
            if np.min(gg)<-1e-10:
                opt=minimize(fun,prev,jac=True,method='L-BFGS-B',bounds=list(zip(prev,np.full_like(prev,A))),options={'maxiter':800,'gtol':1e-10,'ftol':1e-15,'maxls':50,'maxcor':20});v=opt.x
        _,gg=fun(v); rr=float(np.max(abs(v-np.clip(v-gg,prev,A))));res.append(rr)
        if rr>3e-6:raise RuntimeError(f'Projected residual {rr} at frame {k}')
        D,dp=mapping(v,A);den=1-cc*D[:,None];inc=float(np.sum(weights*y*(D-Dold)[:,None]/(den*den0)));total+=inc;incs.append(inc);diss.append(total);grad.append(float(kg/A**2*(v@(L@v))))
        t=(1-D[:,None,None])*b[k];t[...,0]+=K*np.minimum(delta[k,...,0],0);stored.append(float(np.sum(weights*((1-D[:,None])*yy+.5*K*np.minimum(delta[k,...,0],0)**2))))
        if k:ww+=float(np.sum(weights[...,None]*.5*(t+told)*(delta[k]-delta[k-1])))
        work.append(ww);told=t;vs.append(v.copy()/A);Ds.append(D.copy());Dold=D.copy()
    return dict(d=np.array(vs),D=np.array(Ds),diss=np.array(diss),grad=np.array(grad),work=np.array(work),stored=np.array(stored),res=np.array(res),inc=np.array(incs),Q=Q.max(axis=2),A=A,Gref=float(gr),ell=ell,runtime=time.perf_counter()-start)

def checks(m):
    x,z=m['xy'].T;B=m['B'];w=m['w']; e=lambda v:float(np.sum(w*(B@v)**2));nx,nz=m['nx'],m['nz'];ex=192*(nx-1)/nx;ez=192*(nz-1)/nz
    # For cell-centered interior faces, affine energy is over the dual strips, not the entire domain.
    v=np.sin(x);one=8*np.sum(np.diff(v[:nx])**2/m['dx']);rng=np.random.default_rng(123);a=rng.normal(size=len(x));b=rng.normal(size=len(x));eps=1e-6;fd=(e(a+eps*b)-e(a-eps*b))/(2*eps);ad=2*b@(m['L']@a)
    out=dict(constant=e(np.ones_like(x)),linear_x=e(x),linear_x_expected=ex,linear_z=e(z),linear_z_expected=ez,linear_mixed=e(x+2*z),linear_mixed_expected=ex+4*ez,strip_relative_error=rel(e(v),one),gradient_derivative_relative_error=rel(fd,ad),edges=len(w),edge_weights=[float(w.min()),float(w.max())]);out['passed']=bool(max(out['constant'],rel(e(x),ex),rel(e(z),ez),rel(e(x+2*z),ex+4*ez),out['strip_relative_error'],out['gradient_derivative_relative_error'])<1e-7);return out

def resample(m,delta,nx,nz):
    mm=mesh(nx,nz);x=m['xy'][:m['nx'],0];z=m['xy'][::m['nx'],1]; values=delta.transpose(1,0,2,3).reshape(m['nz'],m['nx'],len(delta),delta.shape[2],3)
    # Piecewise-linear interpolation with constant extrapolation at physical boundary strips.
    q=mm['xy'][:,::-1].copy();q[:,0]=np.clip(q[:,0],z[0],z[-1]);q[:,1]=np.clip(q[:,1],x[0],x[-1]);r=RegularGridInterpolator((z,x),values)(q).transpose(1,0,2,3);return mm,r

def summarize(name,m,t,r,local=False):
    D=r['D'];mx=D.reshape(len(t),-1).max(axis=1);ix=np.flatnonzero(mx>1e-4); grad=r.get('grad',np.zeros(len(t)));err=r['work']-r['stored']-r['diss']-grad;out=dict(case=name,nx=m['nx'],nz=m['nz'],states=len(t),max_D=float(mx.max()),first_sample_damage_gt_1e4_ms=float(t[ix[0]]*1000) if len(ix) else None,final_dissipation_Nmm=float(r['diss'][-1]),final_gradient_Nmm=float(grad[-1]),energy_error_pct=float(100*np.max(abs(err))/max(np.max(abs(r['work'])),1e-30)),min_D_increment=float(np.min(np.diff(D,axis=0))),min_dissipation_increment_Nmm=float(np.min(np.diff(r['diss']))),max_projected_residual=float(np.max(r.get('res',[0]))),final_damaged_cell_area_mm2=float(m['area']@(D[-1].max(axis=-1)>1e-4) if local else m['area']@(D[-1]>1e-4)))
    out['passed']=bool(out['min_D_increment']>=-1e-10 and out['min_dissipation_increment_Nmm']>=-1e-10 and out['max_projected_residual']<3e-6 and out['energy_error_pct']<.5);return out

def gradient_mass(m,D):
    # Each edge's |jump| times face length, split equally between adjacent cells.
    e=m['edge']; dist=np.linalg.norm(m['xy'][e[:,0]]-m['xy'][e[:,1]],axis=1);mass=abs(D[e[:,0]]-D[e[:,1]])*m['w']*dist
    return np.bincount(e.ravel(),weights=np.repeat(mass/2,2),minlength=len(D))
def allocations(m,t,r,p):
    names=p['names'];owner=p['owner'];np_=len(names);adj=p['adj']; eligible=np.bincount(owner,minlength=np_)>0; A=m['area'];D=r['D'];Q=r['Q'];G=np.array([gradient_mass(m,d) for d in D]);rows=[]
    agg=lambda v:np.bincount(owner,weights=v,minlength=np_)
    q=np.array([[x[owner==j].max() if eligible[j] else 0. for j in range(np_)] for x in Q]);dm=np.array([agg(d*A) for d in D]);gm=np.array([agg(g) for g in G]);
    def select(score,mandatory,k):
        chosen=mandatory.copy(); order=np.argsort(-score,kind='stable')
        def cov(v):return v[chosen].sum()/v.sum() if v.sum()>1e-20 else 1.
        for j in order:
            if cov(dm[k])>=.95 and cov(gm[k])>=.95:break
            if eligible[j]:chosen[j]=True
        return chosen
    def coverage(mask,v):return float(v[mask].sum()/v.sum()) if v.sum()>1e-20 else None
    for k in range(len(t)-1):
        dq=np.maximum(q[k]-q[max(k-1,0)],0); ratio=(t[k+1]-t[k])/(t[k]-t[k-1]) if k else 0.;pred=q[k]+ratio*dq
        base=q[k]+dm[k]/max(dm[k].max(),1e-20)+gm[k]/max(gm[k].max(),1e-20); nb=np.max(adj*pred[None,:],axis=1); graph=np.maximum(pred,.85*nb)
        # No future field used for selection. Next step used only for retrospective evaluation.
        options={'fixed_original':p['local'],'local_current':select(base,(q[k]>=.8)&eligible,k),'local_predictive':select(base+ratio*dq,(pred>=.8)&eligible,k),'graph_predictive':select(base+ratio*dq+.25*nb,(graph>=.8)&eligible,k)}
        # Cost-matched local baseline for graph: same patch count, not necessarily same solid cost.
        n=options['graph_predictive'].sum();mask=np.zeros(np_,bool);order=np.argsort(-np.where(eligible,base+ratio*dq,-np.inf),kind='stable');mask[order[:n]]=True;options['local_equal_patch_count']=mask
        for method,sel in options.items():
            cm=sel[owner];risk=(Q[k+1]>=1)*A;rows.append(dict(frame=k,time_ms=float(t[k]*1000),next_time_ms=float(t[k+1]*1000),method=method,patch_count=int(sel.sum()),solid_cost_proxy=int(p['cost'][sel].sum()),next_risk_coverage=coverage(cm,risk),next_damage_coverage=coverage(cm,D[k+1]*A),next_gradient_coverage=coverage(cm,G[k+1]),current_damage_coverage=coverage(cm,D[k]*A),selected=';'.join(np.array(names)[sel])))
    return rows

def plot(out,m,t,rs,rows,sums):
    pp=out/'plots';pp.mkdir(exist_ok=True)
    def save(fig,n):fig.tight_layout();fig.savefig(pp/n,dpi=150);plt.close(fig)
    r=rs['PF_BASE'];l=rs['LOCAL_IP'];peak=int(np.argmax(r['Q'].max(axis=1))); ext=[0,24,0,8]
    fig,ax=plt.subplots(2,2,figsize=(10,6));
    for a,v,n in zip(ax.flat,[r['Q'][peak],l['D'][peak].max(axis=1),r['D'][peak],r['d'][peak]],['Intact Q','Local IP max D','Spatial cell D','Spatial phase d']):
        im=a.imshow(v.reshape(m['nz'],m['nx']),origin='lower',extent=ext,aspect='auto');fig.colorbar(im,ax=a);a.set(title=n,xlabel='x (mm)',ylabel='z (mm)')
    save(fig,'01_surface_maps.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for n in ['LOCAL_IP','CELL_ZERO','PF_BASE']:
        s=rs[n];ax[0].plot(t*1000,s['D'].reshape(len(t),-1).max(axis=1),label=n);ax[1].plot(t*1000,s['diss'],label=n)
    ax[0].set(ylabel='Maximum D');ax[1].set(ylabel='Dissipation (N mm)');
    for a in ax:a.set(xlabel='Time (ms)');a.legend();a.grid(alpha=.2)
    save(fig,'02_damage_energy.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4));ss=[s for s in sums if s['case'] not in ['LOCAL_IP','CELL_ZERO']];names=[s['case'] for s in ss];ax[0].bar(names,[s['max_D'] for s in ss]);ax[1].bar(names,[s['final_dissipation_Nmm'] for s in ss]);ax[0].set(ylabel='Max D');ax[1].set(ylabel='Dissipation (N mm)')
    for a in ax:a.tick_params(axis='x',rotation=60)
    save(fig,'03_sensitivity.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for n in ['fixed_original','local_current','local_predictive','graph_predictive','local_equal_patch_count']:
        z=[v for v in rows if v['method']==n];ax[0].step([v['time_ms'] for v in z],[v['solid_cost_proxy']/9216 for v in z],where='post',label=n);ax[1].plot([v['next_time_ms'] for v in z],[np.nan if v['next_risk_coverage'] is None else v['next_risk_coverage'] for v in z],label=n)
    ax[0].set(ylabel='Selected solid fraction (cost proxy)');ax[1].set(ylabel='Next-frame Q>=1 area coverage',ylim=(0,1.05));
    for a in ax:a.set(xlabel='Time (ms)');a.legend(fontsize=7);a.grid(alpha=.2)
    save(fig,'04_predictive_allocation.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4));
    for n in ['fixed_original','local_current','local_predictive','graph_predictive']:
        z=[v for v in rows if v['method']==n]
        for a,key in zip(ax,['next_damage_coverage','next_gradient_coverage']):a.plot([v['next_time_ms'] for v in z],[np.nan if v[key] is None else v[key] for v in z],label=n)
    for a,n in zip(ax,['Next damage coverage','Next gradient coverage']):a.set(xlabel='Time (ms)',ylabel=n,ylim=(0,1.05));a.legend(fontsize=7);a.grid(alpha=.2)
    save(fig,'05_fracture_coverage.png')
    fig,ax=plt.subplots(figsize=(8,4));
    for n in ['LOCAL_IP','CELL_ZERO','PF_BASE']:
        s=rs[n];ax.plot(t*1000,s['work']-s['stored']-s['diss']-s.get('grad',0),label=n)
    ax.set(xlabel='Time (ms)',ylabel='Work balance error (N mm)');ax.legend();save(fig,'06_energy_balance.png')

def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','all'],default='all');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);m,t,delta,labels,patch,src=source(a.audit);ck=checks(m);dump(a.out/'verification.json',dict(source=src,graph=ck));print('GRAPH CHECK',ck,flush=True)
    if not ck['passed']:raise RuntimeError('Graph verification failed')
    if a.study=='check':return
    cases=[('CELL_ZERO',m,delta,ST,GI,GII,0.,.5),('PF_BASE',m,delta,ST,GI,GII,.25,.5),('STRENGTH_80',m,delta,ST*.8,GI,GII,.25,.5),('STRENGTH_120',m,delta,ST*1.2,GI,GII,.25,.5),('TOUGHNESS_50',m,delta,ST,GI*.5,GII*.5,.25,.5),('TOUGHNESS_200',m,delta,ST,GI*2,GII*2,.25,.5),('ELL_050',m,delta,ST,GI,GII,.5,.5),('ELL_200',m,delta,ST,GI,GII,2.,.5),('REF_I',m,delta,ST,GI,GII,.25,0.),('REF_II',m,delta,ST,GI,GII,.25,1.)]
    for nz in [8,16,32]:
        mm,r=resample(m,delta,144,nz);cases.append((f'RESAMPLED_Z{nz}',mm,r,ST,GI,GII,.25,.5))
    rs={};sums=[]
    def record(name,mm,r,local=False,tt=None):
        tt=t if tt is None else tt
        s=summarize(name,mm,tt,r,local);sums.append(s);rs[name]=r;folder=a.out/name;folder.mkdir(exist_ok=True);np.savez_compressed(folder/'fields.npz',times=tt,centers_xz_mm=mm['xy'],areas_mm2=mm['area'],**r);dump(folder/'summary.json',s);print(name,s,flush=True)
    record('LOCAL_IP',m,local_sim(m,delta,ST,GI,GII),True)
    for n,mm,de,st,gi,gii,ell,bref in cases:
        rr=surface(mm,de,st,gi,gii,ell,bref);rr.update(strength_MPa=st,GIc=gi,GIIc=gii,reference_beta=bref);record(n,mm,rr)
    # Active manufactured paths (opening, shear in each direction, mixed and reversed).
    sm=mesh(4,2); vertices=np.array([[0,0,0],[.00018,0,0],[.00018,.0001,0],[0,.00015,.00009],[0,-.00016,.00009],[-.0001,0,0],[0,0,0]])
    path=np.concatenate([np.linspace(x,y,61)[:-1] for x,y in zip(vertices[:-1],vertices[1:])]+[vertices[-1:]])
    dd=np.repeat(np.repeat(path[:,None,None,:],8,axis=1),4,axis=2)
    ll=local_sim(sm,dd,ST,GI,GII);zz=surface(sm,dd,ST,GI,GII,0.);red=float(np.max(abs(ll['D'][:,:,0]-zz['D'])));ck['local_limit_max_D_error']=red;ck['local_limit_test_max_D']=float(ll['D'].max());ck['local_limit_dissipation_relative_error']=rel(ll['diss'],zz['diss']);ck['passed'] &= red<1e-9 and ck['local_limit_test_max_D']>.1 and ck['local_limit_dissipation_relative_error']<1e-9
    # Fixed calibration: analytic integral of resistance equals Gref * change in q(d).
    rr,gr,cc=cal(np.array(.5),ST,GI,GII);AA=float(gr/rr);dv=np.linspace(0,.02,80);q=dv*(2-dv);D=mapping(AA*dv,AA)[0];integ=rr*D/(1-cc*D);ck['fixed_mode_energy_relative_error']=rel(integ,gr*q);ck['passed'] &= ck['fixed_mode_energy_relative_error']<1e-9
    # Refine history integration on linearly interpolated source samples (not new ODB data).
    for factor in [2,4]:
        tt=np.r_[np.concatenate([np.linspace(t[i],t[i+1],factor,endpoint=False) for i in range(len(t)-1)]),t[-1]]
        de=RegularGridInterpolator((t,),delta)(tt[:,None]);record(f'TIME_X{factor}',m,surface(m,de,ST,GI,GII,.25,.5),tt=tt)
    ck['temporal_dissipation_change_pct']=100*rel(rs['TIME_X2']['diss'][-1],rs['TIME_X4']['diss'][-1]);ck['temporal_final_D_relative_change_pct']=100*rel(rs['TIME_X2']['D'][-1],rs['TIME_X4']['D'][-1]);ck['passed'] &= max(ck['temporal_dissipation_change_pct'],ck['temporal_final_D_relative_change_pct'])<.5
    ck['PF_vs_cell_zero_D_relative_L2']=rel(rs['PF_BASE']['D'],rs['CELL_ZERO']['D']);ck['PF_reference_A']=float(rs['PF_BASE']['A']);ck['PF_max_d']=float(rs['PF_BASE']['d'].max())
    rows=allocations(m,t,rs['PF_BASE'],patch);csvout(a.out/'allocation.csv',rows);csvout(a.out/'cases.csv',sums);ag={}
    for n in sorted(set(x['method'] for x in rows)):
        z=[x for x in rows if x['method']==n];ag[n]={'mean_solid_cost_proxy':float(np.mean([x['solid_cost_proxy'] for x in z])),'max_solid_cost_proxy':max(x['solid_cost_proxy'] for x in z)}
        for key in ['next_risk_coverage','next_damage_coverage','next_gradient_coverage']:
            v=[x[key] for x in z if x[key] is not None];ag[n][key+'_min']=min(v) if v else None;ag[n][key+'_mean']=float(np.mean(v)) if v else None;ag[n][key+'_count']=len(v)
    dump(a.out/'summary.json',dict(scope='prescribed healthy FE history; no stress redistribution or actual switching',source=src,graph=ck,parameters=dict(K=K,strength=ST.tolist(),GIc=GI,GIIc=GII,eta=ETA,ell=.25,reference_beta=.5),cases=sums,allocation=ag,numerical_checks_pass=bool(ck['passed'] and all(s['passed'] for s in sums)),physical_validation=False,fully_coupled_FE=False,resampled_mesh_convergence_claim=False));plot(a.out,m,t,rs,rows,sums)
if __name__=='__main__':main()
