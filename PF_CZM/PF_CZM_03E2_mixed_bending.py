#!/usr/bin/env python3
"""03E2: two-actuator mixed-mode bending pilot (not standardized MMB).
Uses the 03E1 mesh and 03D history-dependent fracture law. Units N, mm, MPa.
Offline patch allocation only; no neural operator or moving FE boundary.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import PF_CZM_03E1_refinement as R
import matplotlib.pyplot as plt
B,H,E=R.B,R.H,R.E
RATIOS={'OPEN':1.,'MIX':.77,'SHEAR':.15}
CASES={'PF_OPEN':('OPEN','PF','ray',.0078125,120), 'PF_MIX':('MIX','PF','ray',.0078125,120), 'PF_SHEAR':('SHEAR','PF','ray',.0078125,120), 'CZM_MIX':('MIX','CZM','ray',.0078125,120), 'PF_OPEN_FIRST':('MIX','PF','open',.0078125,120), 'PF_SHEAR_FIRST':('MIX','PF','shear',.0078125,120), 'PF_MIX_X4':('MIX','PF','ray',.00390625,120), 'PF_MIX_240':('MIX','PF','ray',.0078125,240), 'CZM_OPEN_FIRST':('MIX','CZM','open',.0078125,120), 'CZM_SHEAR_FIRST':('MIX','CZM','shear',.0078125,120)}
BATCH={'main':['PF_OPEN','PF_MIX','PF_SHEAR','CZM_MIX'],'paths':['PF_OPEN_FIRST','PF_SHEAR_FIRST','CZM_OPEN_FIRST','CZM_SHEAR_FIRST'],'convergence':['PF_MIX_X4','PF_MIX_240']}

def setup(h):
    m=R.mesh(h,.0078125,.25,4);v,fix,free=B.boundary(m,'ENF');i=int(m['map'][2*m['ids'][-1,0]+1]);fix=np.sort(np.r_[fix,i]);free=np.setdiff1d(np.arange(m['nr']),fix);op=np.zeros_like(v);op[i]=1.; V=np.stack([op,v],axis=1)
    return m,V,fix,free

def force(m,V,u,n,s,c,D):
    kn,ks=B.P['K'],B.P['Ks'];w=m['wt'];g=1-D
    residual=m['kb']@u+m['Bn'].T@(w*kn*(g*np.maximum(n,0)+np.minimum(n,0)))+m['Bs'].T@(w*ks*g*s)+m['Bc'].T@(m['cw']*kn*np.minimum(c,0))
    return V.T@residual,residual

def elastic(m,V,fix,free,a):
    u,_,eq,n,s,stored,c=B.mech(m,(V@a,fix,free),np.ones(len(m['qp'])),.01,contact=True)
    q=E.risk(n,s);Y,beta=H.mix(n,s);y0=H.cal(beta)[0];k=int(q.argmax());on=.01*np.sqrt(np.min(R.scatter(m['wt']*y0,m)/np.maximum(R.scatter(m['wt']*Y,m),1e-300)))
    f,res=force(m,V,u,n,s,c,np.zeros(len(q)));return dict(onset=float(on),local_onset=float(.01/np.sqrt(q[k])),beta=float(beta[k]),hotspot=float(m['qp'][k]),eq=float(eq),reaction_per_mm=(f/.01).tolist(),work_check=float(abs(.5*(.01*a)@f-stored))), (u,n,s,c,stored,f)

def screen(out):
    m,V,fix,free=setup(.0078125);rows=[]
    for label,a in RATIOS.items():
        row,_=elastic(m,V,fix,free,np.array([a,1-a]));row.update(mode=label,opening_fraction=a);rows.append(row)
    H.dump(out/'elastic_screen.json',rows);print('Elastic screen:',rows,flush=True)
    assert all(r['eq']<2e-8 and r['work_check']<1e-9 for r in rows)
    assert rows[0]['beta']<.35 and .35<rows[1]['beta']<.65 and rows[2]['beta']>.85
    return {r['mode']:r for r in rows}

def path(end,kind,steps):
    if kind=='ray': pts=[np.zeros(2),end]; counts=[steps]
    else:
        mid=np.array([end[0],0.]) if kind=='open' else np.array([0.,end[1]])
        pts=[np.zeros(2),mid,end];counts=[steps,steps]
    peak=sum(counts);pts.append(.5*end);counts.append(max(20,steps//6)); p=[pts[0]]
    for a,b,k in zip(pts[:-1],pts[1:],counts):p.extend(np.linspace(a,b,k+1)[1:])
    return np.array(p),peak

def solve(out,name,spec,screened):
    mode,kind,route,h,steps=spec;t0=time.perf_counter();m,V,fix,free=setup(h);a=RATIOS[mode];ray=np.array([a,1-a]);es,unit=elastic(m,V,fix,free,ray)
    # Same physical end point for all mesh, law and path comparisons.
    amp=screened[mode]['onset']*(1.20 if mode=='MIX' else 1.12);end=amp*ray;loads,peak=path(end,route,steps)
    y0,G,_=H.cal(.5);A=G/y0;ell=.25;pf=kind=='PF';z=np.zeros(m['n']+1 if pf else len(m['qp']));u=np.zeros(m['nr']);f0=np.zeros(2);l0=np.zeros(2);diss=work=0.;hist=[];states=[];ds=[];ns=[];ss=[];fs=[];up=None
    def loss(z):return R.mapping(R.interp(z,m),A)[0] if pf else z
    for i,L in enumerate(loads):
        old=z.copy();D0=loss(old);bc=(V@L,fix,free)
        # Exact homogeneity shortcut only for a single proportional elastic ray.
        elastic_limit=es['onset'] if pf else es['local_onset']
        if route=='ray' and not np.any(old) and L.sum()<=elastic_limit:
            fac=L.sum()/.01;uu,n,s,c,stored,f=unit;u=uu*fac;n=n*fac;s=s*fac;c=c*fac;stored*=fac**2;eq=es['eq']*fac;pg=0.;it=0
        else:
            for it in range(400):
                u,_,eq,n,s,stored,c=B.mech(m,bc,1-loss(z),1.,u,contact=True)
                new=R.update(z,old,n,s,m,A,G,ell) if pf else E.local_trial(n,s,old)
                change=float(np.max(abs(new-z)));z=new
                if change<1e-8:
                    u,_,eq,n,s,stored,c=B.mech(m,bc,1-loss(z),1.,u,contact=True)
                    pg=R.projected(z,R.terms(z,old,n,s,m,A,G,ell)[1],old,m,G) if pf else float(np.max(abs(z-E.local_trial(n,s,old))))
                    if pg<2e-6:break
            else:raise RuntimeError(f'{name} staggered solve failed at {i}, {L}')
        D=loss(z);f,res=force(m,V,u,n,s,c,D);eq=float(np.max(abs(res[free]),initial=0));Y,beta=H.mix(n,s);y,_,cc=H.cal(beta);di=float(m['wt']@(y*(D-D0)/((1-cc*D)*(1-cc*D0))));diss+=di;grad=float(G*ell**2*np.sum(np.diff(z)**2/m['hi'])) if pf else 0.;work+=.5*(f+f0)@(L-l0);f0=f.copy();l0=L.copy();q=E.risk(n,s);k=int(D.argmax());kq=int(q.argmax())
        hist.append(dict(step=i,opening_mm=float(L[0]),bending_mm=float(L[1]),opening_reaction_N=float(f[0]),bending_reaction_N=float(f[1]),max_Q=float(q[kq]),beta_Q=float(beta[kq]),max_D=float(D[k]),beta_D=float(beta[k]),stored_Nmm=float(stored),work_Nmm=float(work),dissipation_Nmm=float(diss),gradient_Nmm=grad,energy_error_Nmm=float(work-stored-diss-grad),eq_N=eq,damage_residual=pg,min_D_increment=float((D-D0).min()),min_state_increment=float((z-old).min()),diss_increment_Nmm=di,precrack_penetration_mm=float(max(0,-c.min())),iterations=it+1));states.append(z.copy());ds.append(D.copy());ns.append(n.copy());ss.append(s.copy());fs.append(f.copy())
        if i==peak:up=np.asarray(m['T']@u)
        if i%40==0:print(name,i,'D=',round(float(D.max()),6),flush=True)
    states,ds,ns,ss,fs=map(np.asarray,(states,ds,ns,ss,fs));rr=hist[peak];k=int(ds[peak].argmax());idx=np.flatnonzero(ds[:peak+1].max(axis=1)>1e-4);err=max(abs(r['energy_error_Nmm']) for r in hist)/max(max(abs(r['work_Nmm']) for r in hist),1e-30)
    sm=dict(case=name,kind=kind,route=route,mode=mode,h_mm=h,steps=steps,peak_index=peak,endpoint_mm=end.tolist(),elastic=es,first_damage_step=int(idx[0]) if len(idx) else None,first_damage_pair_mm=loads[idx[0]].tolist() if len(idx) else None,peak_reaction_N=fs[peak].tolist(),max_D=float(ds[peak].max()),hotspot_mm=float(m['qp'][k]),beta_hotspot=float(H.mix(ns[peak],ss[peak])[1][k]),total_fracture_Nmm=rr['dissipation_Nmm']+rr['gradient_Nmm'],dissipation_Nmm=rr['dissipation_Nmm'],gradient_Nmm=rr['gradient_Nmm'],max_eq_N=max(r['eq_N'] for r in hist),max_damage_residual=max(r['damage_residual'] for r in hist),energy_error_fraction=err,min_D_increment=min(r['min_D_increment'] for r in hist),min_state_increment=min(r['min_state_increment'] for r in hist),min_diss_increment=min(r['diss_increment_Nmm'] for r in hist),unload_D_change=float(np.max(abs(ds[peak:]-ds[peak]))),elements_per_arm=len(m['cells']),runtime_s=time.perf_counter()-t0)
    sm['passed']=bool(sm['max_eq_N']<2e-8 and sm['max_damage_residual']<3e-6 and err<.005 and min(sm['min_D_increment'],sm['min_state_increment'],sm['min_diss_increment'])>=-1e-10 and sm['max_D']>1e-4)
    p=out/name;p.mkdir(exist_ok=True);H.csvout(p/'history.csv',hist);np.savez_compressed(p/'fields.npz',load=loads,force=fs,state=states,loss=ds,normal=ns,shear=ss,qp=m['qp'],interface_x=m['x'],weights=m['wt'],peak=peak,xy=m['xy'],cells=m['cells'],u_peak=up,dissipation=[r['dissipation_Nmm'] for r in hist],gradient=[r['gradient_Nmm'] for r in hist],work=[r['work_Nmm'] for r in hist],stored=[r['stored_Nmm'] for r in hist]);H.dump(p/'summary.json',sm);print(name,sm['passed'],sm['max_D'],sm['energy_error_fraction'],flush=True)

def recovery(out,ref):
    m=R.mesh(.0078125,.0078125,.25,4);bc=B.boundary(m,'ENF')
    with np.load(ref/'X8/fields.npz') as z:
        i=int(np.argmin(abs(z['load']-.04)));assert z['loss'][i].max()<1e-12
        assert np.allclose(z['qp'],m['qp'],rtol=0,atol=1e-12)
        u,f,eq,n,s,stored,c=B.mech(m,bc,np.ones(len(m['qp'])),float(z['load'][i]),contact=True)
        errors={k:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)) for k,a,b in [('normal',n,z['normal'][i]),('shear',s,z['shear'][i]),('force',np.array(f),z['force'][i])]}
    r=dict(relative_l2=errors,passed=max(errors.values())<.01 and eq<2e-8);H.dump(out/'enf_recovery.json',r);print('ENF recovery',r,flush=True);assert r['passed']

def patch_rows(name,z):
    # Retrospective current-state coverage, plus next sampled state's coverage.
    # Fixed 0.025 mm physical patches, evaluated on common midpoint grid.
    x=4+(np.arange(16000)+.5)*.0005;xx=z['interface_x'];j=np.clip(np.searchsorted(xx,x)-1,0,len(xx)-2);y,G,_=H.cal(.5);A=G/y;peak=int(z['peak']);indices=np.unique(np.r_[np.linspace(0,peak,21).astype(int),peak]);rows=[]
    def fields(i):
        d=z['state'][i];D,Dp,_=R.mapping(np.interp(x,xx,d),A);g=abs(Dp*np.diff(d)[j]/np.diff(xx)[j]);Q=np.interp(x,z['qp'],E.risk(z['normal'][i],z['shear'][i]));return np.stack([Q,D,g]).reshape(3,-1,50)
    def coverage(v,ids):
        return float(v[ids].sum()/v.sum()) if v.sum()>1e-14 else 1.
    for k,i in enumerate(indices):
        q,d,g=fields(i);qn=q.max(axis=1);dm=d.sum(axis=1);gm=g.sum(axis=1);p=np.stack([qn,dm,gm],axis=1);p/=np.maximum(p.max(axis=0),1e-30);s=p.mean(axis=1);neighbor=np.r_[s[1],(s[:-2]+s[2:])/2,s[-2]];scores={'Q':p[:,0],'QDG':s,'GRAPH':.75*s+.25*neighbor};risk=np.flatnonzero(qn>=.8);nxt=fields(indices[min(k+1,len(indices)-1)]);dn=nxt[1].sum(axis=1);gn=nxt[2].sum(axis=1)
        for rule,s in scores.items():
            rank=np.argsort(-s,kind='stable');fixed=rank[:2]
            # Mandatory high-risk patches then add in score order until current damage and gradient coverage >=95%.
            chosen=list(risk);seen=set(chosen)
            for ix in rank:
                if coverage(dm,chosen)>=.95 and coverage(gm,chosen)>=.95:break
                if ix not in seen:chosen.append(int(ix));seen.add(int(ix))
            for budget,ids in [('fixed2',fixed),('adaptive95',np.array(chosen,dtype=int))]:
                rows.append(dict(case=name,step=int(i),progress=float(i/peak),rule=rule,budget=budget,patches=len(ids),selected_mm=float(.025*len(ids)),damage_coverage=coverage(dm,ids),gradient_coverage=coverage(gm,ids),next_damage_coverage=coverage(dn,ids),next_gradient_coverage=coverage(gn,ids),high_risk_patches=len(risk),high_risk_captured=int(np.isin(risk,ids).sum()),patch_ids=';'.join(map(str,ids))))
    return rows

def report(out):
    rows={p.parent.name:json.loads(p.read_text()) for p in sorted(out.glob('*/summary.json'))};conv={};patch=[]
    for a,b in [('PF_MIX','PF_MIX_X4'),('PF_MIX','PF_MIX_240')]:
        if a in rows and b in rows:
            x,y=rows[a],rows[b];e={k:100*abs(x[k]-y[k])/max(abs(y[k]),1e-30) for k in ['max_D','total_fracture_Nmm']};e['onset']=100*abs(x['elastic']['onset']-y['elastic']['onset'])/y['elastic']['onset'];e['reaction']=100*np.linalg.norm(np.array(x['peak_reaction_N'])-y['peak_reaction_N'])/max(np.linalg.norm(y['peak_reaction_N']),1e-30);conv[b]=dict(errors_pct=e,passed=all(e[k]<t for k,t in [('onset',3),('reaction',1),('max_D',5),('total_fracture_Nmm',5)]))
    H.dump(out/'summary.json',dict(cases=list(rows.values()),convergence=conv,missing_cases=sorted(set(CASES)-set(rows)),failed_cases=[k for k,v in rows.items() if not v['passed']],scope=__doc__))
    if not rows:return
    H.csvout(out/'summary.csv',[{k:v for k,v in r.items() if k!='elastic'} for r in rows.values()]);p=out/'plots';p.mkdir(exist_ok=True)
    figs=[plt.subplots(1,2,figsize=(11,4.2)) for _ in range(4)]
    for name,r in rows.items():
        with np.load(out/name/'fields.npz') as z:
            i=int(z['peak']);prog=np.arange(len(z['load']))/i;x=z['qp'];d=z['loss'];q=E.risk(z['normal'][i],z['shear'][i]);beta=H.mix(z['normal'][i],z['shear'][i])[1]
            ax=figs[0][1];ax[0].plot(*z['load'].T,label=name);ax[1].plot(prog,d.max(axis=1),label=name)
            ax=figs[1][1];ax[0].plot(prog,z['force'][:,0],label=name);ax[1].plot(prog,z['force'][:,1],label=name)
            ax=figs[2][1];ax[0].plot(x,d[i],label=name);ax[1].plot(x,beta,label=name)
            ax=figs[3][1];ax[0].plot(prog,z['dissipation']+z['gradient'],label=name);ax[1].plot(prog,z['work']-z['stored']-z['dissipation']-z['gradient'],label=name)
            if name in ('PF_OPEN','PF_MIX','PF_SHEAR','PF_OPEN_FIRST','PF_SHEAR_FIRST'):patch.extend(patch_rows(name,z))
    labels=[(('Opening actuator (mm)','Bending actuator (mm)'),('Path progress','Max D')), (('Path progress','Opening reaction (N)'),('Path progress','Bending reaction (N)')), (('Interface x (mm)','D at peak'),('Interface x (mm)','Local shear energy fraction at peak')), (('Path progress','Dissipation + gradient energy (N mm)'),('Path progress','Energy imbalance (N mm)'))]
    for j,((fig,ax),lab) in enumerate(zip(figs,labels)):
        for a,(xl,yl) in zip(ax,lab):a.set(xlabel=xl,ylabel=yl);a.legend(fontsize=6)
        if j==2:
            for a in ax:a.set_xlim(4,4.5)
        fig.tight_layout();fig.savefig(p/['01_paths_damage.png','02_actuator_reactions.png','03_localization_mode_mix.png','04_energy.png'][j],dpi=160);plt.close(fig)
    if patch:
        H.csvout(out/'patch_budget.csv',patch);fig,ax=plt.subplots(1,2,figsize=(11,4))
        for rule in ('Q','QDG','GRAPH'):
            for budget in ('fixed2','adaptive95'):
                data=[r for r in patch if r['case']=='PF_MIX' and r['rule']==rule and r['budget']==budget]
                if data:
                    ax[0].plot([r['progress'] for r in data],[r['patches'] for r in data],label=rule+' '+budget);ax[1].plot([r['progress'] for r in data],[r['next_gradient_coverage'] for r in data],label=rule+' '+budget)
        for a,yl in zip(ax,['Selected patches','Next sampled gradient coverage']):a.set(xlabel='Loading progress',ylabel=yl);a.legend(fontsize=7)
        fig.tight_layout();fig.savefig(p/'05_patch_budget.png',dpi=160);plt.close(fig)
    if conv:
        fig,ax=plt.subplots(1,2,figsize=(10,4));keys=['onset','reaction','max_D','total_fracture_Nmm'];target=np.array([3,1,5,5]);
        for a,(name,v) in zip(ax,conv.items()):a.bar(keys,[v['errors_pct'][k]/t for k,t in zip(keys,target)]);a.axhline(1,color='k',ls='--');a.set(title=name,ylabel='Error / tolerance');a.tick_params(axis='x',rotation=25)
        fig.tight_layout();fig.savefig(p/'06_convergence.png',dpi=160);plt.close(fig)
    print('Convergence:',conv,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['check','all','report',*BATCH],default='all');ap.add_argument('--case',choices=CASES);ap.add_argument('--ref03e1',default='Results/PF_CZM_03E1_refinement/demo01');ap.add_argument('--out',default='Results/PF_CZM_03E2_mixed_bending/demo01');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.study=='report':report(out);return
    sc=screen(out)
    if a.study in ('check','all'):recovery(out,Path(a.ref03e1))
    if a.study=='check':return
    names=[a.case] if a.case else list(CASES) if a.study=='all' else BATCH[a.study]
    for name in names:
        p=out/name;files=[p/f for f in ('summary.json','fields.npz','history.csv')]
        if all(f.exists() for f in files) and json.loads(files[0].read_text())['passed']:print('Reusing',name,flush=True);continue
        try:solve(out,name,CASES[name],sc)
        except Exception as exc:
            p.mkdir(exist_ok=True);H.dump(p/'failure.json',dict(case=name,error=str(exc)));report(out);raise
        if (p/'failure.json').exists():(p/'failure.json').unlink()
    report(out)

if __name__=='__main__':main()
