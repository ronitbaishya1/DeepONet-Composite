#!/usr/bin/env python3
"""Static graded Q4 mesh, same synthetic Mode I DCB law as Step 01."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import PF_CZM_01_DCB as b
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
P=b.P.copy(); PEAK=.12204795593345547; G=b.G; N=b.N
SPECS={'U125':(.125,False),'U0625':(.0625,False),'U03125':(.03125,False),'U015625':(.015625,False),'G03125':(.03125,True),'G015625':(.015625,True),'G0078125':(.0078125,True)}
def axis(parts):
    q=[np.linspace(a,c,round((c-a)/h)+1) for a,c,h in parts];return np.concatenate([q[0]]+[v[1:] for v in q[1:]])
def axes(h,graded):
    if not graded:return axis([(0,12,h)]),axis([(0,1,h)])
    xp=[(0,3,.125),(3,3.5,.0625),(3.5,4.5,h),(4.5,5,.0625),(5,12,.125)]
    yp=[(0,.25,h),(.25,.5,.0625),(.5,1,.125)]
    if h<.03125:
        xp=[(0,3,.125),(3,3.5,.0625),(3.5,3.75,.03125),(3.75,4.25,h),(4.25,4.5,.03125),(4.5,5,.0625),(5,12,.125)]
        yp=[(0,.125,h),(.125,.25,.03125),(.25,.5,.0625),(.5,1,.125)]
    return axis(xp),axis(yp)
def mesh(x,y,p):
    dx=np.diff(x);dy=np.diff(y);nx=len(dx);ny=len(dy);ia=int(np.argmin(abs(x-p['a0'])));assert abs(x[ia]-p['a0'])<1e-12
    X,Y=np.meshgrid(x,y);xy=np.c_[X.ravel(),Y.ravel()];ids=np.arange(len(xy)).reshape(ny+1,nx+1)
    cells=np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],-1).reshape(-1,4);dofs=(2*cells[...,None]+np.arange(2)).reshape(-1,8);nd=2*len(xy)
    C=p['E']/(1-p['nu']**2)*np.array([[1,p['nu'],0],[p['nu'],1,0],[0,0,(1-p['nu'])/2]])
    sizes=np.c_[np.tile(dx,ny),np.repeat(dy,nx)];unique,inv=np.unique(np.round(sizes,12),axis=0,return_inverse=True)
    kes=[];sx=np.array([-1,1,1,-1]);sy=np.array([-1,-1,1,1])
    for a,c in unique:
        ke=np.zeros((8,8))
        for r in G:
            for s in G:
                gx=.25*sx*(1+sy*s)*2/a;gy=.25*sy*(1+sx*r)*2/c
                B=np.zeros((3,8));B[0,::2]=gx;B[1,1::2]=gy;B[2,::2]=gy;B[2,1::2]=gx;ke+=B.T@C@B*a*c/4
        kes.append(2*p['width']*ke)
    kb=coo_matrix((np.array(kes)[inv].reshape(-1),(np.repeat(dofs,8,axis=1).ravel(),np.tile(dofs,(1,8)).ravel())),shape=(nd,nd)).tocsr()
    inter=2*ids[0,ia:]+1;ed=np.stack([inter[:-1],inter[1:]],1);n=len(ed)
    B=coo_matrix((np.tile((2*N).ravel(),n),(np.repeat(np.arange(2*n),2),np.repeat(ed,2,axis=0).ravel())),shape=(2*n,nd)).tocsr()
    driven=2*ids[:,0]+1;free=np.setdiff1d(np.arange(nd),np.r_[0,driven]);hi=dx[ia:];wt=np.repeat(p['width']*hi/2,2);lump=np.zeros(n+1);lump[:-1]+=hi/2;lump[1:]+=hi/2
    return dict(xy=xy,cells=cells,kb=kb,B=B,nd=nd,driven=driven,free=free,x=x[ia:],n=n,wt=wt,hi=hi,lump=lump,qp=(x[ia:-1,None]+hi[:,None]*(G+1)/2).ravel())
def mechanics(m,p,g,D,u=None):
    u=np.zeros(m['nd']) if u is None else u.copy();u[m['driven']]=D/2
    B,kb,free=m['B'],m['kb'],m['free'];wt=m['wt'];K=p['K'];g=np.asarray(g).ravel()
    def potential(v):
        op=B@v;return .5*v@(kb@v)+.5*K*np.sum(wt*(g*np.maximum(op,0)**2+np.minimum(op,0)**2))
    for i in range(40):
        op=B@u;k=np.where(op>=0,g,1.)*K*wt;r=kb@u+B.T@(k*op)
        if np.max(abs(r[free]))<2e-8:break
        H=kb+B.T@B.multiply(k[:,None]);du=spsolve(H[free][:,free],-r[free]);e=potential(u);s=r[free]@du
        for j in range(25):
            v=u.copy();v[free]+=2.**(-j)*du
            ov=B@v;kv=np.where(ov>=0,g,1.)*K*wt;rv=kb@v+B.T@(kv*ov)
            if np.max(abs(rv[free]))<2e-8:break
            dv=v-u;pos=np.maximum(op,0);posv=np.maximum(ov,0);neg=np.minimum(op,0);negv=np.minimum(ov,0)
            de=(kb@u)@dv+.5*dv@(kb@dv)+.5*K*np.sum(wt*(g*(posv-pos)*(posv+pos)+(negv-neg)*(negv+neg)))
            if de<=1e-4*2.**(-j)*s+1e-14:break
        else:raise RuntimeError('Mechanical line search failed')
        u=v
    else:raise RuntimeError('Mechanical equilibrium failed')
    return u,float(.5*np.sum(r[m['driven']])),float(np.max(abs(r[free])))
@jax.jit
def energy(d,op,hi,K,Gc,ell,A):
    z=b.interp(d);q=z*(2-z)
    return (jnp.sum(hi[:,None]*.5*(.5*K*jnp.maximum(op,0.)**2*(-A*q/(1+(A-1)*q))/Gc+q))+ell**2*jnp.sum(jnp.diff(d)**2/hi))/jnp.min(hi)
vg=jax.jit(jax.value_and_grad(energy))
hess=jax.jit(jax.hessian(energy))
def damage_fun(d,op,m,p,A):
    e,r=vg(d,op,m['hi'],p['K'],p['Gc'],p['ell'],A);return float(e),np.asarray(r)
def residual(d,r,lower,m):return float(np.max(abs(d-np.clip(d-r*m['hi'].min()/m['lump'],lower,1))))
def update(d,lower,op,m,p,A):
    fun=lambda z:damage_fun(z,op,m,p,A);_,r=fun(d)
    if residual(d,r,lower,m)<2e-7:return d.copy()
    opt=minimize(fun,d,jac=True,method='L-BFGS-B',bounds=list(zip(lower,np.ones_like(lower))),options=dict(maxiter=2000,gtol=1e-10,ftol=1e-15,maxls=50,maxcor=30))
    z=opt.x.copy();ev,r=fun(z)
    # Active-set Newton polishing: only use a positive-definite free Hessian.
    # This does not relax the KKT tolerance after L-BFGS-B stalls.
    for _ in range(20):
        pg=residual(z,r,lower,m)
        if pg<=2e-7:break
        free=((z>lower+1e-12)|(r<0)) & ((z<1-1e-12)|(r>0)) & (lower<1-1e-12)
        ix=np.flatnonzero(free)
        if not len(ix):break
        H=np.asarray(hess(z,op,m['hi'],p['K'],p['Gc'],p['ell'],A))[np.ix_(ix,ix)]
        try:
            L=np.linalg.cholesky(H);direction=np.linalg.solve(L.T,np.linalg.solve(L,-r[ix]))
        except np.linalg.LinAlgError:break
        for j in range(20):
            v=z.copy();v[ix]+=2.**(-j)*direction;v=np.clip(v,lower,1);en,rn=fun(v)
            if en<=ev+1e-14 and residual(v,rn,lower,m)<pg:
                z,ev,r=v,en,rn;break
        else:break
    if residual(z,r,lower,m)>2e-6:raise RuntimeError(f'Damage optimization failed: residual {residual(z,r,lower,m):.3g}; {opt.message}')
    return z
def elastic(m,p):
    u,F,eq=mechanics(m,p,np.ones(2*m['n']),1.);op=np.maximum((m['B']@u).reshape(-1,2),0);hi=m['hi'];v=np.zeros(m['n']+1)
    for j in (0,1):v[j:j+m['n']]+=(hi/2)*(op**2@N[:,j])
    avg=v/m['lump'];i=int(np.argmax(avg));d0=p['ft']/p['K']
    return u,dict(onset_mm=float(d0/np.sqrt(avg[i])),local_onset_mm=float(d0/op.max()),onset_node_x_mm=float(m['x'][i]),unit_force_N_per_mm=F,elastic_residual_N=eq),op

def nonlinear(m,p,loads,uunit,el,steps):
    A=2*p['Gc']*p['K']/p['ft']**2;state=np.zeros(m['n']+1);u=np.zeros(m['nd']);rows=[];fields=[];states=[];work=prevF=prevD=0.;up=None
    for step,D in enumerate(loads):
        lower=state.copy()
        if D<el['onset_mm'] and not np.any(state):
            u=uunit*D;F=el['unit_force_N_per_mm']*D;eq=el['elastic_residual_N']*D;g=np.ones((m['n'],2));op=(m['B']@u).reshape(-1,2);pg=0.;it=0
        else:
            for it in range(350):
                z=b.interp(state);g=b.law(z*(2-z),A);u,F,eq=mechanics(m,p,g,D,u);op=(m['B']@u).reshape(-1,2)
                new=update(state,lower,op,m,p,A);change=np.max(abs(new-state));state=new
                if change<2e-7:
                    z=b.interp(state);g=b.law(z*(2-z),A);u,F,eq=mechanics(m,p,g,D,u);op=(m['B']@u).reshape(-1,2);_,r=damage_fun(state,op,m,p,A);pg=residual(state,r,lower,m)
                    if pg<3e-6:break
            else:raise RuntimeError(f'Staggered solve failed step {step}')
        z=b.interp(state);q=z*(2-z);loss=1-g.ravel();op=op.ravel();wt=m['wt'];stored=.5*u@(m['kb']@u)+.5*p['K']*np.sum(wt*(g.ravel()*np.maximum(op,0)**2+np.minimum(op,0)**2));frac=p['Gc']*(np.sum(wt*q.ravel())+p['width']*p['ell']**2*np.sum(np.diff(state)**2/m['hi']))
        work+=.5*(F+prevF)*(D-prevD);prevF,prevD=F,D
        if state.min()<-1e-10 or state.max()>1+1e-10 or (state-lower).min()<-1e-10:raise RuntimeError('Damage bound violation')
        fields.append(loss.copy());states.append(state.copy());rows.append(dict(step=step,opening_mm=float(D),force_N=F,max_loss=float(loss.max()),equilibrium_residual_N=eq,damage_residual=pg,stored_energy_Nmm=float(stored),fracture_energy_Nmm=float(frac),external_work_Nmm=float(work),iterations=it+1))
        if step==steps:up=u.copy()
        if step%20==0:print('  step',step,'loss',round(float(loss.max()),6),flush=True)
    return rows,np.array(fields),np.array(states),up

def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def rel(a,b):return 100*abs(a-b)/max(abs(b),1e-30)
def run_case(out,name,do_nl,steps):
    h,graded=SPECS[name];folder=out/'cases'/name;folder.mkdir(parents=True,exist_ok=True);x,y=axes(h,graded)
    ident=dict(h=h,graded=graded,parameters=P,peak=PEAK,steps=steps,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_sha256=hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest())
    ef=folder/'elastic.json';nf=folder/'nonlinear.json'
    if ef.exists():
        el=json.loads(ef.read_text());assert el['identity']==ident,'Case identity mismatch: use new output folder'
        if not (folder/'elastic.npz').exists():raise RuntimeError('Incomplete elastic outputs')
        if not do_nl or nf.exists():
            if do_nl and not all((folder/s).is_file() for s in ('history.csv','fields.npz')):raise RuntimeError('Incomplete nonlinear outputs')
            print('REUSE',name,flush=True);return el,json.loads(nf.read_text()) if do_nl else None
    t=time.perf_counter();m=mesh(x,y,P)
    if ef.exists():
        with np.load(folder/'elastic.npz') as z:uunit=z['uunit']
    else:
        uunit,el,op=elastic(m,P);el.update(case=name,identity=ident,elements_per_arm=len(m['cells']),upper_dof=m['nd'],elastic_time_s=time.perf_counter()-t,max_aspect=float(max(np.max(np.diff(x))/np.min(np.diff(y)),np.max(np.diff(y))/np.min(np.diff(x)))))
        np.savez_compressed(folder/'elastic.npz',x=x,y=y,qp=m['qp'],traction_per_mm=P['K']*op.ravel(),uunit=uunit);dump(ef,el)
    print(name,'onset',el['onset_mm'],'elements/arm',el['elements_per_arm'],flush=True)
    if not do_nl:return el,None
    t=time.perf_counter();loads=np.r_[np.linspace(0,PEAK,steps+1),np.linspace(PEAK,PEAK*.5,steps//6+1)[1:]]
    rows,loss,states,up=nonlinear(m,P,loads,uunit,el,steps);f=np.array([r['force_N'] for r in rows]);fr=np.array([r['fracture_energy_Nmm'] for r in rows]);w=np.array([r['external_work_Nmm'] for r in rows]);s=np.array([r['stored_energy_Nmm'] for r in rows]);idx=np.flatnonzero(loss[:steps+1].max(axis=1)>1e-4)
    nl=dict(case=name,identity=ident,first_loss_mm=float(loads[idx[0]]) if len(idx) else None,peak_force_N=float(f[:steps+1].max()),peak_loss=float(loss[steps].max()),integrated_loss_mm=float(np.sum(m['wt']*loss[steps])/P['width']),fracture_energy_Nmm=float(fr[steps]),hotspot_x_mm=float(m['qp'][np.argmax(loss[steps])]),min_state_increment=float(np.diff(states,axis=0).min()),max_unloading_loss_change=float(np.max(abs(loss[steps:]-loss[steps]))),max_eq_N=max(r['equilibrium_residual_N'] for r in rows),max_damage_residual=max(r['damage_residual'] for r in rows),energy_error_fraction=float(np.max(abs(w-s-fr))/max(np.max(abs(w)),1e-20)),nonlinear_time_s=time.perf_counter()-t)
    nl['checks_pass']=bool(nl['min_state_increment']>=-1e-10 and nl['max_eq_N']<2e-8 and nl['max_damage_residual']<3e-6 and nl['energy_error_fraction']<.005)
    b.csvout(folder/'history.csv',rows);np.savez_compressed(folder/'fields.npz',opening=loads,force=f,loss=loss,state=states,qp=m['qp'],interface_x=m['x'],xy=m['xy'],cells=m['cells'],u_peak=up,fracture=fr,work=w,stored=s);dump(nf,nl);print('DONE',name,nl['checks_pass'],flush=True);return el,nl

def plot(out,els,nls):
    p=out/'plots';p.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(p/name,dpi=170);plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(10,4.5),sharex=True)
    for a,name in zip(ax,['U03125','G015625']):
        with np.load(out/'cases'/name/'elastic.npz') as z:x,y=z['x'],z['y']
        a.add_collection(LineCollection([[(v,0),(v,1)] for v in x]+[[(0,v),(12,v)] for v in y],linewidths=.35));a.set(xlim=(3,5),ylim=(0,1),ylabel='y (mm)',title=name);a.axvline(4,color='k',ls=':')
    ax[-1].set_xlabel('x (mm)');save(fig,'01_mesh_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for r in els:
        with np.load(out/'cases'/r['case']/'elastic.npz') as z:ax[0].plot(z['qp'],z['traction_per_mm'],label=r['case'])
    ax[0].set(xlim=(4,4.5),xlabel='Interface x (mm)',ylabel='Intact opening traction per unit D (MPa/mm)');ax[0].legend(fontsize=7)
    for graded in (False,True):
        q=sorted([r for r in els if r['identity']['graded']==graded],key=lambda r:r['identity']['h']);ax[1].plot([r['identity']['h'] for r in q],[r['onset_mm'] for r in q],'o-',label='graded' if graded else 'uniform')
    ax[1].set(xscale='log',xlabel='Minimum mesh size (mm)',ylabel='Discrete PF onset (mm)');ax[1].legend();save(fig,'02_elastic_onset.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4));names=[r['case'] for r in els];ax[0].bar(names,[r['elements_per_arm'] for r in els]);ax[1].bar(names,[r['elastic_time_s'] for r in els]);ax[0].set_ylabel('Elements per arm');ax[1].set_ylabel('Mesh + elastic solve (s)')
    for a in ax:a.tick_params(axis='x',rotation=35)
    save(fig,'03_elastic_cost.png')
    if not nls:return
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    for r in nls:
        with np.load(out/'cases'/r['case']/'fields.npz') as z:
            name=r['case'];i=r['identity']['steps'];ax[0].plot(z['opening'],z['force'],label=name);ax[1].plot(z['qp'],z['loss'][i],label=name);ax[2].plot(z['interface_x'],z['state'][i],label=name)
    for a,xx,yy in zip(ax,['Opening (mm)','Interface x (mm)','Interface x (mm)'],['Reaction (N)','Peak stiffness loss','Peak phase field d']):a.set(xlabel=xx,ylabel=yy);a.legend(fontsize=7)
    for a in ax[1:]:a.set_xlim(4,5)
    save(fig,'04_nonlinear_response.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4));names=[r['case'] for r in nls];ax[0].bar(names,[r['fracture_energy_Nmm'] for r in nls]);ax[1].bar(names,[r['nonlinear_time_s'] for r in nls]);ax[0].set_ylabel('Fracture energy at peak (N mm)');ax[1].set_ylabel('Nonlinear history (s)');save(fig,'05_nonlinear_energy_cost.png')
    fig,ax=plt.subplots(figsize=(7,4))
    for r in nls:
        with np.load(out/'cases'/r['case']/'fields.npz') as z:
            i=r['identity']['steps'];x=z['interface_x'];d=z['state'][i];ax.plot(.5*(x[:-1]+x[1:]),abs(np.diff(d)/np.diff(x)),label=r['case'])
    ax.set(xlim=(4,5),xlabel='Interface x (mm)',ylabel='Absolute phase-field gradient (1/mm)');ax.legend();save(fig,'06_damage_gradient.png')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--study',choices=['elastic','nonlinear','all','check'],default='elastic');a.add_argument('--out',default='Results/PF_CZM_01C_refinement/demo01');a.add_argument('--steps',type=int,default=120);args=a.parse_args()
    if args.steps<20:raise ValueError('steps must be >=20')
    if args.study=='check':
        m=mesh(*axes(.125,False),P);old=b.mesh(.125,P);assert np.max(abs((m['kb']-old['kb']).data),initial=0)<1e-8;assert np.max(abs((m['B']-old['B']).data),initial=0)<1e-12
        rng=np.random.default_rng(42);d=rng.uniform(0,.2,m['n']+1);op=rng.uniform(-.001,.004,(m['n'],2));A=2*P['Gc']*P['K']/P['ft']**2;e,r=damage_fun(d,op,m,P,A);e0,r0=b.vg(d,op,.125,P['K'],P['Gc'],P['ell'],A);offset=float(np.sum(.25*P['K']*np.maximum(op,0)**2/P['Gc']));assert abs(e+offset-float(e0))<1e-10 and np.max(abs(r-np.asarray(r0)))<1e-9;print('Uniform matrix and damage energy/gradient equivalence: PASS');return
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);els=[];nls=[];selected={'U03125','G03125','G015625','G0078125'}
    for name in SPECS:
        e,n=run_case(out,name,args.study!='elastic' and name in selected,args.steps);els.append(e)
        if n:nls.append(n)
        elif (out/'cases'/name/'nonlinear.json').exists():nls.append(json.loads((out/'cases'/name/'nonlinear.json').read_text()))
    e={r['case']:r for r in els};n={r['case']:r for r in nls};comparisons={}
    for first,second in [('U03125','U015625'),('G03125','U03125'),('G015625','U015625'),('G0078125','G015625')]:
        comparisons[first+'_vs_'+second]=dict(onset_error_pct=rel(e[first]['onset_mm'],e[second]['onset_mm']),element_ratio=e[first]['elements_per_arm']/e[second]['elements_per_arm'])
    nc={}
    for first,second in [('G03125','U03125'),('G015625','G0078125')]:
        if first in n and second in n:nc[first+'_vs_'+second]={k:rel(n[first][k],n[second][k]) for k in ('peak_force_N','peak_loss','integrated_loss_mm','fracture_energy_Nmm')}
    dump(out/'summary.json',dict(scope=__doc__,elastic=els,nonlinear=nls,elastic_comparisons=comparisons,nonlinear_comparisons_pct=nc,warning='Static tensor-product strip refinement, not graph or dynamic remeshing. Onset first-order, not physical validation. Finest uniform case is elastic only.'))
    b.csvout(out/'elastic_summary.csv',[{k:v for k,v in r.items() if k!='identity'} for r in els]);
    if nls:b.csvout(out/'nonlinear_summary.csv',[{k:v for k,v in r.items() if k!='identity'} for r in nls])
    plot(out,els,nls);print('Outputs:',out.resolve(),flush=True)
if __name__=='__main__':main()
