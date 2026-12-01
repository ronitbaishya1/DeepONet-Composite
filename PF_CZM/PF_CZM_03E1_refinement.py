#!/usr/bin/env python3
"""03E1: targeted ENF fracture convergence, synthetic parameters. N, mm, MPa.
No change to prior scripts. Bonded interface quadrature only; bulk Q4 and
precrack contact quadrature unchanged. Offline patch rankings, not FE-NO.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_03E_ENF as E
H=E.H; B=E.B; M=E.M; P=E.P
cal=H.cal; mapping=H.mapping; mix=H.mix


def axes(h,hy,zone):
    # Fixed exterior mesh, independently varied x/y resolution.
    # zone is half-width around the known starter crack tip.
    assert zone in (.125,.25,.5)
    xp=[(0,3,.125),(3,3.5,.0625),(3.5,4-zone,.03125),
        (4-zone,4,h),(4,4+zone,h),(4+zone,4.5,.03125),
        (4.5,5,.0625),(5,12,.125)]
    yp=[(0,.125,hy),(.125,.25,.03125),(.25,.5,.0625),(.5,1,.125)]
    return M.axis([v for v in xp if v[1]>v[0]]),M.axis(yp)


def mesh(h,hy,zone,order,original=False):
    x,y=M.axes(h,True) if original else axes(h,hy,zone)
    m=B.mesh(x,y,4.)
    r,w=np.polynomial.legendre.leggauss(order)
    if order==2:r=B.b.G.copy();w=np.ones(2)
    N=np.stack([(1-r)/2,(1+r)/2],axis=1)
    ia=np.flatnonzero(np.isclose(x,4.,atol=1e-12,rtol=0))[0]
    ids=m['ids'];nd=m['nd'];T=m['T'];n=m['n']
    def jump(component):
        ed=np.stack([ids[0,ia:-1],ids[0,ia+1:]],1)*2+component
        cols=np.column_stack((ed,ed+nd));vals=np.column_stack((N,-N))
        return (coo_matrix((np.tile(vals.ravel(),n),(np.repeat(np.arange(order*n),4),np.repeat(cols,order,axis=0).ravel())),shape=(order*n,2*nd)).tocsr()@T).tocsr()
    m.update(Bn=jump(1),Bs=jump(0),N=N,order=order,wt=(m['hi'][:,None]*w/2).ravel(),qp=(x[ia:-1,None]+m['hi'][:,None]*(r+1)/2).ravel())
    return m


def interp(d,m):
    N=m['N'];return (d[:-1,None]*N[:,0]+d[1:,None]*N[:,1]).ravel()

def scatter(x,m):
    N=m['N'];x=x.reshape(-1,m['order']);a=np.zeros(m['n']+1);a[:-1]+=x@N[:,0];a[1:]+=x@N[:,1];return a

def terms(d,old,n,s,m,A,Gref,ell,hessian=False):
    N=m['N'];D,Dp,Dpp=mapping(interp(d,m),A);D0=mapping(interp(old,m),A)[0];Y,beta=mix(n,s);y0,_,c=cal(beta);den=1-c*D;den0=1-c*D0;R=y0/den**2
    inc=y0*(D-D0)/(den*den0);k=Gref*ell**2;dif=np.diff(d);dif0=np.diff(old)
    E=np.sum(m['wt']*(inc-Y*(D-D0)))+k*np.sum((dif-dif0)*(dif+dif0)/m['hi'])
    g=scatter(m['wt']*Dp*(R-Y),m);v=2*k*dif/m['hi'];g[:-1]-=v;g[1:]+=v
    if hessian:
        w=(m['wt']*(Dpp*(R-Y)+Dp**2*2*c*y0/den**3)).reshape(-1,m['order']);diag=np.zeros(len(d));diag[:-1]+=w@(N[:,0]**2);diag[1:]+=w@(N[:,1]**2);off=w@(N[:,0]*N[:,1]);v=2*k/m['hi'];diag[:-1]+=v;diag[1:]+=v;off-=v
        mat=np.diag(diag)+np.diag(off,1)+np.diag(off,-1);return E,g,mat
    return E,g

def projected(d,g,old,m,G):return float(np.max(abs(d-np.clip(d-g/(m['lump']*G),old,1))))
def update(d,old,n,s,m,A,G,ell):
    def fun(z):
        e,g=terms(z,old,n,s,m,A,G,ell);scale=G*m['hi'].min();return e/scale,g/scale
    if projected(d,terms(d,old,n,s,m,A,G,ell)[1],old,m,G)<1e-8:return d.copy()
    opt=minimize(fun,d,jac=True,bounds=list(zip(old,np.ones_like(old))),method='L-BFGS-B',options=dict(maxiter=1200,ftol=1e-15,gtol=1e-10,maxls=50,maxcor=30));z=opt.x.copy()
    for _ in range(12):
        e,g,K=terms(z,old,n,s,m,A,G,ell,True);r=projected(z,g,old,m,G)
        if r<1e-8:break
        ix=np.flatnonzero(((z>old+1e-12)|(g<0))&((z<1-1e-12)|(g>0))&(old<1-1e-12))
        if not len(ix):break
        try:
            a=K[np.ix_(ix,ix)];np.linalg.cholesky(a);p=np.linalg.solve(a,-g[ix])
        except np.linalg.LinAlgError:break
        for j in range(20):
            v=z.copy();v[ix]+=2.**(-j)*p;v=np.clip(v,old,1);en,gn=terms(v,old,n,s,m,A,G,ell)
            if en<=e+1e-13 and projected(v,gn,old,m,G)<r:z=v;break
        else:break
    if projected(z,terms(z,old,n,s,m,A,G,ell)[1],old,m,G)>2e-6:raise RuntimeError('Damage solve failed: '+str(opt.message))
    return z

def solve(out,name,h,hy,zone,order,steps,peak,beta_ref=.5,original=False):
    kind="PF"
    folder=out/name;folder.mkdir(exist_ok=True);t0=time.perf_counter()
    m=mesh(h,hy,zone,order,original);bc=B.boundary(m,'ENF');el=B.mech(m,bc,np.ones(order*m['n']),.01,contact=True)
    q=E.risk(el[3],el[4]);es=dict(stiffness_N_per_mm=el[1]/.01,local_onset_mm=.01/np.sqrt(q.max()),max_eq_N=el[2])
    if el[2]>=2e-8:raise RuntimeError('Elastic equilibrium failed')
    y0,G,_=H.cal(beta_ref);A=G/y0;ell=.25;is_pf=kind=='PF';v,fix,free=bc
    # At d=0 the gradient has zero first variation; PF threshold is the nodal weighted driving-force criterion.
    Y,bet=H.mix(el[3],el[4]);Y0,_,_=H.cal(bet)
    pf_onset=.01*np.sqrt(np.min(scatter(m['wt']*Y0,m)/np.maximum(scatter(m['wt']*Y,m),1e-300)))
    onset=float(pf_onset if is_pf else es['local_onset_mm'])
    loads=np.r_[np.linspace(0,peak,steps+1),np.linspace(peak,.5*peak,max(1,steps//6)+1)[1:]]
    state=np.zeros(m['n']+1 if is_pf else order*m['n']);D=np.zeros(order*m['n']);u=np.zeros(m['nr']);rows=[];ss=[];dd=[];nn=[];tt=[];work=diss=lastF=lastL=0.;up=None
    def loss(z):return H.mapping(interp(z,m),A)[0] if is_pf else z
    for i,L in enumerate(loads):
        old=state.copy();Dold=loss(old)
        if not np.any(old) and L<=onset:
            u,F,eq,n,s,stored,c=el;factor=L/.01;u=u*factor;F*=factor;eq*=factor;n=n*factor;s=s*factor;stored*=factor**2;c=c*factor;pg=0.;it=0
        else:
            for it in range(400):
                u,F,eq,n,s,stored,c=B.mech(m,bc,1-loss(state),L,u,contact=True)
                z=update(state,old,n,s,m,A,G,ell) if is_pf else E.local_trial(n,s,old)
                change=float(np.max(abs(z-state)));state=z
                if change<1e-8:
                    u,F,eq,n,s,stored,c=B.mech(m,bc,1-loss(state),L,u,contact=True)
                    if is_pf:pg=projected(state,terms(state,old,n,s,m,A,G,ell)[1],old,m,G)
                    else:pg=float(np.max(abs(state-E.local_trial(n,s,old))))
                    if pg<2e-6:break
            else:raise RuntimeError(f'{name}: staggered solve failed at step {i}, load={L:.9g}')
        D=loss(state);Y,beta=H.mix(n,s);y0,_,cc=H.cal(beta);di=float(m['wt']@(y0*(D-Dold)/((1-cc*D)*(1-cc*Dold))));diss+=di
        grad=float(G*ell**2*np.sum(np.diff(state)**2/m['hi'])) if is_pf else 0.
        work+=.5*(F+lastF)*(L-lastL);lastL,lastF=L,F
        q=E.risk(n,s);rows.append(dict(step=i,load_mm=float(L),reaction_N=F,max_Q=float(q.max()),max_D=float(D.max()),dissipation_Nmm=diss,gradient_Nmm=grad,stored_Nmm=stored,work_Nmm=work,energy_error_Nmm=work-stored-diss-grad,eq_N=eq,damage_residual=pg,min_state_increment=float((state-old).min()),min_D_increment=float((D-Dold).min()),diss_increment_Nmm=di,precrack_penetration_mm=float(max(0,-c.min())),iterations=it+1));ss.append(state.copy());dd.append(D.copy());nn.append(n.copy());tt.append(s.copy())
        if i==steps:up=np.asarray(m['T']@u)
        if i%30==0:print(name,i,'D=',round(float(D.max()),6),flush=True)
    ss,dd,nn,tt=map(np.asarray,(ss,dd,nn,tt));r=rows[steps];ix=np.flatnonzero(dd[:steps+1].max(axis=1)>1e-4);hp=int(dd[steps].argmax());scale=max(max(abs(r['work_Nmm']) for r in rows),1e-30)
    sm=dict(case=name,kind=kind,h_mm=h,steps=steps,peak_mm=peak,beta_ref=beta_ref if is_pf else None,ell_mm=ell if is_pf else 0.,elements_per_arm=len(m['cells']),elastic=es,discrete_onset_mm=onset,first_damage_mm=float(loads[ix[0]]) if len(ix) else None,peak_reaction_N=max(r['reaction_N'] for r in rows[:steps+1]),max_D=float(dd[steps].max()),hotspot_mm=float(m['qp'][hp]),beta_hotspot=float(H.mix(nn[steps],tt[steps])[1][hp]),dissipation_Nmm=r['dissipation_Nmm'],gradient_Nmm=r['gradient_Nmm'],total_fracture_Nmm=r['dissipation_Nmm']+r['gradient_Nmm'],max_eq_N=max(r['eq_N'] for r in rows),max_damage_residual=max(r['damage_residual'] for r in rows),energy_error_fraction=max(abs(r['energy_error_Nmm']) for r in rows)/scale,min_state_increment=float(np.diff(ss,axis=0).min()),min_D_increment=float(np.diff(dd,axis=0).min()),min_diss_increment=min(r['diss_increment_Nmm'] for r in rows),unload_D_change=float(np.max(abs(dd[steps:]-dd[steps]))),max_precrack_penetration_mm=max(r['precrack_penetration_mm'] for r in rows),runtime_s=time.perf_counter()-t0)
    sm.update(hy_mm=hy,zone_half_mm=zone,quadrature=order,original_mesh=original,independent_dofs=m['nr']);sm['passed']=bool(sm['max_eq_N']<2e-8 and sm['max_damage_residual']<3e-6 and sm['energy_error_fraction']<.005 and min(sm['min_state_increment'],sm['min_D_increment'],sm['min_diss_increment'])>=-1e-10 and sm['max_D']>1e-4)
    H.csvout(folder/'history.csv',rows);np.savez_compressed(folder/'fields.npz',load=loads,force=np.array([r['reaction_N'] for r in rows]),state=ss,loss=dd,normal=nn,shear=tt,qp=m['qp'],interface_x=m['x'],u_peak=up,xy=m['xy'],cells=m['cells'],peak=steps,weights=m['wt'],work=np.array([r['work_Nmm'] for r in rows]),stored=np.array([r['stored_Nmm'] for r in rows]),dissipation=np.array([r['dissipation_Nmm'] for r in rows]),gradient=np.array([r['gradient_Nmm'] for r in rows]));H.dump(folder/'summary.json',sm);print(name,sm['passed'], 'max D',sm['max_D'],'energy error',sm['energy_error_fraction'],flush=True);return sm

# h_x, h_y, half-width, bonded quadrature, steps, peak, beta_ref, old mesh.
CASES={
 'RECOVERY':(.015625,.015625,.25,2,120,.08,.5,True),
 'X16':(.015625,.0078125,.25,4,120,.08,.5,False),
 'X8':(.0078125,.0078125,.25,4,120,.08,.5,False),
 'X4':(.00390625,.0078125,.25,4,120,.08,.5,False),
 'Y4':(.00390625,.00390625,.25,4,120,.08,.5,False),
 'ZONE_NARROW':(.00390625,.0078125,.125,4,120,.08,.5,False),
 'Q2':(.0078125,.0078125,.25,2,120,.08,.5,False),
 'Q8':(.0078125,.0078125,.25,8,120,.08,.5,False),
 'LOAD85_X8':(.0078125,.0078125,.25,4,120,.085,.5,False),
 'LOAD85_X4':(.00390625,.0078125,.25,4,120,.085,.5,False),
 'LOAD90_X8':(.0078125,.0078125,.25,4,120,.09,.5,False),
 'LOAD90_X4':(.00390625,.0078125,.25,4,120,.09,.5,False),
 'REF_I':(.0078125,.0078125,.25,4,120,.08,0.,False),
 'REF_II':(.0078125,.0078125,.25,4,120,.08,1.,False),
}
BATCHES={'recovery':['RECOVERY'],'mesh':['X16','X8','X4','Y4','ZONE_NARROW'], 'quadrature':['Q2','X8','Q8'], 'loads':['LOAD85_X8','LOAD85_X4','LOAD90_X8','LOAD90_X4'], 'calibration':['REF_I','X8','REF_II']}

def verified_recovery(out,ref):
    with np.load(out/'RECOVERY/fields.npz') as a,np.load(ref/'PF_FINE/fields.npz') as b:
        for key in ('load','qp','interface_x'):
            if not np.allclose(a[key],b[key],atol=1e-12,rtol=0):raise ValueError('03E reference mesh/loading mismatch: '+key)
        errors={k:float(np.linalg.norm(a[k]-b[k])/max(np.linalg.norm(b[k]),1e-30)) for k in ('force','loss','state','normal','shear','u_peak','dissipation','gradient')}
    result={'relative_l2':errors,'passed':max(errors.values())<.01};H.dump(out/'recovery.json',result);print('Recovery',result,flush=True)
    if not result['passed']:raise RuntimeError('03E recovery failed')


def audit(m):
    rng=np.random.default_rng(40);d=rng.uniform(.005,.025,m['n']+1);old=d*.7;v=rng.normal(size=len(d));v/=np.linalg.norm(v);n=np.full(len(m['qp']),.001);s=np.full_like(n,.004);y,G,_=cal(.5);A=G/y
    a,g,K=terms(d,old,n,s,m,A,G,.25,True);eps=1e-7;ep,gp=terms(d+eps*v,old,n,s,m,A,G,.25);em,gm=terms(d-eps*v,old,n,s,m,A,G,.25)
    err=abs((ep-em)/(2*eps)-g@v)/max(abs(g@v),1e-12);he=np.linalg.norm((gp-gm)/(2*eps)-K@v)/max(np.linalg.norm(K@v),1e-12)
    u=np.zeros(2*m['nd']);x=m['xy'][:,0];u[:m['nd']:2]=.002+.0003*x;u[1:m['nd']:2]=.001+.0002*x
    u=u[:m['nr']];je=max(np.max(abs(m['Bn']@u-(.001+.0002*m['qp']))),np.max(abs(m['Bs']@u-(.002+.0003*m['qp']))))
    we=abs(m['wt'].sum()-8);return dict(order=m['order'],energy_gradient_rel=float(err),hessian_action_rel=float(he),jump_error_mm=float(je),weight_error_mm=float(we),passed=bool(max(err,he)<1e-6 and max(je,we)<1e-12))


def common_fields(z,beta):
    x=4+(np.arange(16000)+.5)*.0005; xx=z['interface_x'];d=z['state'][int(z['peak'])];j=np.clip(np.searchsorted(xx,x)-1,0,len(xx)-2);v=np.interp(x,xx,d);y,G,_=cal(beta);D,Dp,_=mapping(v,G/y);g=abs(Dp*np.diff(d)[j]/np.diff(xx)[j]);i=int(z['peak']);Q=np.interp(x,z['qp'],E.risk(z['normal'][i],z['shear'][i]));return x,D,g,Q


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['check','all','report',*BATCHES],default='all');ap.add_argument('--case',choices=CASES);ap.add_argument('--ref03e',default='Results/PF_CZM_03E_ENF/demo01');ap.add_argument('--out',default='Results/PF_CZM_03E1_refinement/demo01');ap.add_argument('--no-report',action='store_true');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ref=Path(a.ref03e)
    if a.study=='check':
        r=[audit(mesh(.015625,.015625,.25,q)) for q in (2,4,8)];H.dump(out/'quadrature_checks.json',r);print(r);assert all(v['passed'] for v in r);return
    names=[a.case] if a.case else (list(CASES) if a.study=='all' else BATCHES.get(a.study,[]))
    for name in names:
        paths=[out/name/f for f in ('summary.json','fields.npz','history.csv')]
        if all(p.exists() for p in paths) and json.loads(paths[0].read_text())['passed']:print('Reusing',name,flush=True)
        else:solve(out,name,*CASES[name])
        if name=='RECOVERY':verified_recovery(out,ref)
    if not a.no_report:report(out,ref)


def report(out,ref):
    rows={p.parent.name:json.loads(p.read_text()) for p in sorted(out.glob('*/summary.json')) if not (p.parent/'failure.json').exists()};keys=('discrete_onset_mm','peak_reaction_N','max_D','total_fracture_Nmm');targets=(3,1,5,5)
    comparisons=[('X16','X8','longitudinal_1'),('X8','X4','longitudinal_2'),('X4','Y4','thickness'),('X4','ZONE_NARROW','zone_width'),('Q2','X8','quadrature_2_4'),('X8','Q8','quadrature_4_8'),('LOAD85_X8','LOAD85_X4','load85'),('LOAD90_X8','LOAD90_X4','load90')];conv={};fields={};patch=[];profile=[]
    for name,r in rows.items():
        with np.load(out/name/'fields.npz') as z:
            x,D,g,Q=common_fields(z,r['beta_ref']);fields[name]=(x,D,g,Q)
            i=int(z['peak']);r['integrated_D_mm']=float(z['weights']@z['loss'][i]);r['active_width_mm']=float(np.sum(D>1e-4)*.0005);r['max_grad_D_per_mm']=float(g.max());r['peak_D_common_grid']=float(D.max())
            # Fixed physical 0.025 mm patches; means for all features. Two-patch budget.
            p=np.column_stack([v.reshape(-1,50).mean(axis=1) for v in (Q,D,g)]);p=p/np.maximum(p.max(axis=0),1e-30);scores={'Q':p[:,0],'QD':p[:,:2].mean(axis=1),'QDG':p.mean(axis=1)};s=scores['QDG'];neighbors=(np.r_[s[0],s[:-1]]+np.r_[s[1:],s[-1]])/2;scores['QDG_neighbor']=.75*s+.25*neighbors
            for k,s in scores.items():
                ids=np.argsort(-s,kind='stable')[:2];patch.append(dict(case=name,rule=k,patch_ids=';'.join(map(str,ids)),centers_mm=';'.join(f'{4+(j+.5)*.025:.4f}' for j in ids),damage_capture_fraction=float(D.reshape(-1,50)[ids].sum()/max(D.sum(),1e-30)),gradient_capture_fraction=float(g.reshape(-1,50)[ids].sum()/max(g.sum(),1e-30))))
                for j,score in enumerate(s):profile.append(dict(case=name,rule=k,patch_id=j,x_mm=4+(j+.5)*.025,score=float(score)))
    for a,b,label in comparisons:
        if a not in rows or b not in rows:continue
        ra,rb=rows[a],rows[b];err={k:100*abs(ra[k]-rb[k])/max(abs(rb[k]),1e-30) for k in keys};D1=fields[a][1];D2=fields[b][1];err['peak_D_common_grid_pct']=100*abs(ra['peak_D_common_grid']-rb['peak_D_common_grid'])/max(abs(rb['peak_D_common_grid']),1e-30);err['common_D_l2_pct']=float(100*np.linalg.norm(D1-D2)/max(np.linalg.norm(D2),1e-30));conv[label]=dict(a=a,b=b,errors_pct=err,passed=all(err[k]<t for k,t in zip(keys,targets)))
    if not rows:return
    H.csvout(out/'summary.csv',[{k:v for k,v in r.items() if k!='elastic'} for r in rows.values()]);H.csvout(out/'patch_rankings.csv',patch);H.csvout(out/'patch_scores.csv',profile)
    overlap={};rank={(r['case'],r['rule']):set(r['patch_ids'].split(';')) for r in patch}
    for name in ('REF_I','REF_II'):
        for rule in ('Q','QD','QDG','QDG_neighbor'):
            if (name,rule) in rank and ('X8',rule) in rank:
                a,b=rank[name,rule],rank['X8',rule];overlap[name+'_'+rule]=len(a&b)/len(a|b)
    H.dump(out/'summary.json',dict(cases=list(rows.values()),missing_cases=sorted(set(CASES)-set(rows)),convergence=conv,patch_overlap_jaccard=overlap,failed_cases=[json.loads(p.read_text()) for p in sorted(out.glob('*/failure.json'))],individual_checks_failed=[n for n,r in rows.items() if not r['passed']],scope=__doc__,gate_note='Thresholds apply to onset, peak force, max quadrature-point D, total fracture energy. No gate on offline ranking.'))
    p=out/'plots';p.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(p/name,dpi=160);plt.close(fig)
    def legend(a):
        if a.lines:a.legend(fontsize=7)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name in ('X16','X8','X4','Y4','ZONE_NARROW','Q2','Q8'):
        if name in fields:
            x,D,g,Q=fields[name];ax[0].plot(x,D,label=name);ax[1].plot(x,g,label=name)
    for a,yl in zip(ax,['Stiffness loss D','|grad D| (1/mm)']):a.set(xlim=(4,4.18),xlabel='x (mm)',ylabel=yl);legend(a)
    save(fig,'01_fracture_zone.png')
    if conv:
        fig,ax=plt.subplots(2,2,figsize=(12,8));names=list(conv)
        for a,k,t in zip(ax.ravel(),keys,targets):a.bar(names,[conv[n]['errors_pct'][k] for n in names]);a.axhline(t,ls='--',color='k');a.set(ylabel='Relative difference (%)',title=k);a.tick_params(axis='x',rotation=35)
        save(fig,'02_convergence.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name in ('Q2','X8','Q8','LOAD85_X8','LOAD85_X4','LOAD90_X8','LOAD90_X4'):
        if name in rows:
            with np.load(out/name/'fields.npz') as z:
                ax[0].plot(z['load'],z['force'],label=name);ax[1].plot(z['load'],z['dissipation']+z['gradient'],label=name)
    for a,yl in zip(ax,['Reaction (N)','Fracture energy (N mm)']):a.set(xlabel='Applied displacement (mm)',ylabel=yl);legend(a)
    save(fig,'03_load_quadrature.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name in ('REF_I','X8','REF_II'):
        if name in fields:
            x,D,g,Q=fields[name];ax[0].plot(x,g,label=name);ax[1].plot(x,g/max(g.max(),1e-30),label=name)
    for a,yl in zip(ax,['|grad D| (1/mm)','Normalized |grad D|']):a.set(xlim=(4,4.18),xlabel='x (mm)',ylabel=yl);legend(a)
    save(fig,'04_calibration_gradient.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name in ('REF_I','X8','REF_II'):
        for rule in ('Q','QD','QDG','QDG_neighbor'):
            r=[v for v in profile if v['case']==name and v['rule']==rule]
            if r and (name=='X8' or rule=='QDG_neighbor'):
                a=ax[0] if name=='X8' else ax[1];a.plot([v['x_mm'] for v in r],[v['score'] for v in r],label=rule if name=='X8' else name)
    for a in ax:a.set(xlim=(4,4.5),xlabel='Patch center (mm)',ylabel='Normalized score');legend(a)
    save(fig,'05_patch_scores.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4));names=list(rows);ax[0].bar(names,[rows[n]['elements_per_arm'] for n in names]);ax[0].set_ylabel('Elements per arm');ax[1].bar(names,[rows[n]['runtime_s'] for n in names]);ax[1].set_ylabel('Runtime (s)')
    for a in ax:a.tick_params(axis='x',rotation=45)
    save(fig,'06_cost.png');print('Convergence gates:',{k:v['passed'] for k,v in conv.items()},flush=True)

if __name__=='__main__':main()
