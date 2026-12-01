#!/usr/bin/env python3
"""03E early nonlinear ENF, with 03D candidate PF and 03C local CZM.
Same mesh, contact, and nodal loading as 03B. N, mm, MPa.
Not experimental validation, propagation, MMB, or FE-NO coupling.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_03D_spatial_history as H
B=H.B; M=H.M; P=H.P


def risk(n,s):
    return (P['Kn']*np.maximum(n,0)/P['tn0'])**2+(P['Ks']*s/P['ts0'])**2

def elastic(h,ref):
    m=B.mesh(*M.axes(h,True),4.);bc=B.boundary(m,'ENF');one=np.ones(2*m['n'])
    u,F,eq,n,s,E,c=B.mech(m,bc,one,.01,contact=True)
    q=risk(n,s); _,beta=H.mix(n,s);i=int(q.argmax())
    errors=None
    if h in (.03125,.015625):
        with np.load(ref/f'ENF_{h:g}.npz',allow_pickle=False) as z:
            if not np.allclose(z['qp'],m['qp'],atol=1e-12,rtol=0):raise ValueError('03B mesh mismatch')
            rel=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
            errors={k:rel(a,z[k]) for k,a in [('Q',q),('normal',n),('shear',s),('u',m['T']@u)]}
    row=dict(h_mm=h,elements_per_arm=len(m['cells']),stiffness_N_per_mm=F/.01,local_onset_mm=.01/np.sqrt(q[i]),hotspot_mm=m['qp'][i],beta_hotspot=beta[i],recovery=errors,passed=(errors is None or max(errors.values())<.01) and eq<2e-8)
    return m,bc,(u,F,eq,n,s,E,c),row

def local_trial(n,s,old):
    Y,beta=H.mix(n,s);y0,G,c=H.cal(beta);Q=risk(n,s)
    raw=(1-1/np.sqrt(np.maximum(Q,1e-300)))/c
    return np.clip(raw,old,1.)

def solve(out,name,h,steps,peak,kind,ref,beta_ref=.5):
    folder=out/name;folder.mkdir(exist_ok=True);t0=time.perf_counter()
    m,bc,el,es=elastic(h,ref)
    if not es['passed']:raise RuntimeError('03B elastic recovery failed')
    y0,G,_=H.cal(beta_ref);A=G/y0;ell=.25;is_pf=kind=='PF';v,fix,free=bc
    # At d=0 the gradient has zero first variation; PF threshold is the nodal weighted driving-force criterion.
    Y,bet=H.mix(el[3],el[4]);Y0,_,_=H.cal(bet)
    pf_onset=.01*np.sqrt(np.min(H.scatter(m['wt']*Y0,m)/np.maximum(H.scatter(m['wt']*Y,m),1e-300)))
    onset=float(pf_onset if is_pf else es['local_onset_mm'])
    loads=np.r_[np.linspace(0,peak,steps+1),np.linspace(peak,.5*peak,max(1,steps//6)+1)[1:]]
    state=np.zeros(m['n']+1 if is_pf else 2*m['n']);D=np.zeros(2*m['n']);u=np.zeros(m['nr']);rows=[];ss=[];dd=[];nn=[];tt=[];work=diss=lastF=lastL=0.;up=None
    def loss(z):return H.mapping(H.interp(z),A)[0] if is_pf else z
    for i,L in enumerate(loads):
        old=state.copy();Dold=loss(old)
        if not np.any(old) and L<=onset:
            u,F,eq,n,s,stored,c=el;factor=L/.01;u=u*factor;F*=factor;eq*=factor;n=n*factor;s=s*factor;stored*=factor**2;c=c*factor;pg=0.;it=0
        else:
            for it in range(400):
                u,F,eq,n,s,stored,c=B.mech(m,bc,1-loss(state),L,u,contact=True)
                z=H.update(state,old,n,s,m,A,G,ell) if is_pf else local_trial(n,s,old)
                change=float(np.max(abs(z-state)));state=z
                if change<1e-8:
                    u,F,eq,n,s,stored,c=B.mech(m,bc,1-loss(state),L,u,contact=True)
                    if is_pf:pg=H.pg(state,H.terms(state,old,n,s,m,A,G,ell)[1],old,m,G)
                    else:pg=float(np.max(abs(state-local_trial(n,s,old))))
                    if pg<2e-6:break
            else:raise RuntimeError(f'{name}: staggered solve failed at step {i}, load={L:.9g}')
        D=loss(state);Y,beta=H.mix(n,s);y0,_,cc=H.cal(beta);di=float(m['wt']@(y0*(D-Dold)/((1-cc*D)*(1-cc*Dold))));diss+=di
        grad=float(G*ell**2*np.sum(np.diff(state)**2/m['hi'])) if is_pf else 0.
        work+=.5*(F+lastF)*(L-lastL);lastL,lastF=L,F
        q=risk(n,s);rows.append(dict(step=i,load_mm=float(L),reaction_N=F,max_Q=float(q.max()),max_D=float(D.max()),dissipation_Nmm=diss,gradient_Nmm=grad,stored_Nmm=stored,work_Nmm=work,energy_error_Nmm=work-stored-diss-grad,eq_N=eq,damage_residual=pg,min_state_increment=float((state-old).min()),min_D_increment=float((D-Dold).min()),diss_increment_Nmm=di,precrack_penetration_mm=float(max(0,-c.min())),iterations=it+1));ss.append(state.copy());dd.append(D.copy());nn.append(n.copy());tt.append(s.copy())
        if i==steps:up=np.asarray(m['T']@u)
        if i%30==0:print(name,i,'D=',round(float(D.max()),6),flush=True)
    ss,dd,nn,tt=map(np.asarray,(ss,dd,nn,tt));r=rows[steps];ix=np.flatnonzero(dd[:steps+1].max(axis=1)>1e-4);hp=int(dd[steps].argmax());scale=max(max(abs(r['work_Nmm']) for r in rows),1e-30)
    sm=dict(case=name,kind=kind,h_mm=h,steps=steps,peak_mm=peak,beta_ref=beta_ref if is_pf else None,ell_mm=ell if is_pf else 0.,elements_per_arm=len(m['cells']),elastic=es,discrete_onset_mm=onset,first_damage_mm=float(loads[ix[0]]) if len(ix) else None,peak_reaction_N=max(r['reaction_N'] for r in rows[:steps+1]),max_D=float(dd[steps].max()),hotspot_mm=float(m['qp'][hp]),beta_hotspot=float(H.mix(nn[steps],tt[steps])[1][hp]),dissipation_Nmm=r['dissipation_Nmm'],gradient_Nmm=r['gradient_Nmm'],total_fracture_Nmm=r['dissipation_Nmm']+r['gradient_Nmm'],max_eq_N=max(r['eq_N'] for r in rows),max_damage_residual=max(r['damage_residual'] for r in rows),energy_error_fraction=max(abs(r['energy_error_Nmm']) for r in rows)/scale,min_state_increment=float(np.diff(ss,axis=0).min()),min_D_increment=float(np.diff(dd,axis=0).min()),min_diss_increment=min(r['diss_increment_Nmm'] for r in rows),unload_D_change=float(np.max(abs(dd[steps:]-dd[steps]))),max_precrack_penetration_mm=max(r['precrack_penetration_mm'] for r in rows),runtime_s=time.perf_counter()-t0)
    sm['passed']=bool(sm['max_eq_N']<2e-8 and sm['max_damage_residual']<3e-6 and sm['energy_error_fraction']<.005 and min(sm['min_state_increment'],sm['min_D_increment'],sm['min_diss_increment'])>=-1e-10 and sm['max_D']>1e-4)
    H.csvout(folder/'history.csv',rows);np.savez_compressed(folder/'fields.npz',load=loads,force=np.array([r['reaction_N'] for r in rows]),state=ss,loss=dd,normal=nn,shear=tt,qp=m['qp'],interface_x=m['x'],u_peak=up,xy=m['xy'],cells=m['cells'],peak=steps,work=np.array([r['work_Nmm'] for r in rows]),stored=np.array([r['stored_Nmm'] for r in rows]),dissipation=np.array([r['dissipation_Nmm'] for r in rows]),gradient=np.array([r['gradient_Nmm'] for r in rows]));H.dump(folder/'summary.json',sm);print(name,sm['passed'], 'max D',sm['max_D'],'energy error',sm['energy_error_fraction'],flush=True);return sm

def report(out):
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('*/summary.json'))];lookup={r['case']:r for r in rows};conv={}
    for a,b,label in [('PF_COARSE','PF_FINE','mesh'),('PF_FINE','PF_FINE_STEPS','increments'),('PF_FINE','PF_FINEST','finest_mesh')]:
        if a in lookup and b in lookup:
            x,y=lookup[a],lookup[b];conv[label]={k:100*abs(x[k]-y[k])/max(abs(y[k]),1e-30) for k in ('discrete_onset_mm','peak_reaction_N','max_D','total_fracture_Nmm')}
    gates={k:all(v[n]<t for n,t in [('discrete_onset_mm',3),('peak_reaction_N',1),('max_D',5),('total_fracture_Nmm',5)]) for k,v in conv.items()}
    required={'PF_FINE','CZM_FINE','PF_COARSE','PF_FINE_STEPS','PF_REF_I','PF_REF_II'}
    H.dump(out/'summary.json',dict(cases=rows,missing_cases=sorted(required-set(lookup)),convergence_pct=conv,convergence_pass=gates,scope=__doc__));
    if not rows:return
    H.csvout(out/'summary.csv',[{k:v for k,v in r.items() if k!='elastic'} for r in rows]);p=out/'plots';p.mkdir(exist_ok=True)
    figs=[plt.subplots(1,2,figsize=(12,4.5)) for _ in range(4)]
    for r in rows:
        name=r['case'];
        with np.load(out/name/'fields.npz') as z:
            i=int(z['peak']);x=z['qp'];L=z['load'];D=z['loss'];Q=risk(z['normal'][i],z['shear'][i]);_,beta=H.mix(z['normal'][i],z['shear'][i]);
            ax=figs[0][1];ax[0].plot(L,z['force'],label=name);ax[1].plot(L[:i+1],D[:i+1].max(axis=1),label=name)
            ax=figs[1][1];ax[0].plot(x,D[i],label=name);ax[1].plot(x,Q,label=name)
            ax=figs[2][1];ax[0].plot(x,beta,label=name);xx=z['interface_x'];
            if r['kind']=='PF':ax[1].plot((xx[:-1]+xx[1:])/2,abs(np.diff(z['state'][i])/np.diff(xx)),label=name)
            ax=figs[3][1];prog=np.arange(len(L))/(len(L)-1);ax[0].plot(prog,z['dissipation']+z['gradient'],label=name);ax[1].plot(prog,z['work']-z['stored']-z['dissipation']-z['gradient'],label=name)
    labels=[(('Applied displacement (mm)','Reaction (N)'),('Applied displacement (mm)','Maximum stiffness loss D')),(('Interface x (mm)','D at peak load'),('Interface x (mm)','Trial Q at peak load')),(('Interface x (mm)','Shear energy fraction'),('Interface x (mm)','|grad d| (1/mm)')),(('Path progress','Dissipation + gradient energy (N mm)'),('Path progress','Energy imbalance (N mm)'))]
    for j,((fig,ax),lab) in enumerate(zip(figs,labels)):
        for a,(xl,yl) in zip(ax,lab):a.set(xlabel=xl,ylabel=yl);a.legend(fontsize=7)
        if j==1:ax[0].set_xlim(4,5);ax[1].set_xlim(4,5)
        fig.tight_layout();fig.savefig(p/[ '01_force_damage.png','02_localization_Q.png','03_mode_mix_gradient.png','04_energy.png'][j],dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5));names=[r['case'] for r in rows];ax[0].bar(names,[r['runtime_s'] for r in rows]);ax[0].set_ylabel('Runtime (s)');ax[1].bar(names,[r['total_fracture_Nmm'] for r in rows]);ax[1].set_ylabel('Dissipation + gradient energy (N mm)');
    for a in ax:a.tick_params(axis='x',rotation=35)
    fig.tight_layout();fig.savefig(p/'05_cost_fracture.png',dpi=160);plt.close(fig);print('Convergence:',conv,'gates:',gates,flush=True)
    if any(not r['passed'] for r in rows) or not all(gates.values()):print('SCREEN NOT PASSED; inspect summary.json before proceeding',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['elastic','main','mesh','increments','calibration','finest','report','all'],default='main');ap.add_argument('--ref03b',default='Results/PF_CZM_03B_two_ply/demo01');ap.add_argument('--out',default='Results/PF_CZM_03E_ENF/demo01');ap.add_argument('--steps',type=int,default=120);ap.add_argument('--peak',type=float,default=.08);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ref=Path(a.ref03b)
    if a.steps<30 or not .075<=a.peak<=.09:raise ValueError('Use >=30 increments and early-damage peak between .075 and .09 mm')
    # Prevent mixed loading configurations in the same report.
    config=dict(steps=a.steps,peak=a.peak);p=out/'config.json'
    if p.exists() and json.loads(p.read_text())!=config:raise ValueError('Use a new output folder when changing peak or steps')
    H.dump(p,config)
    if a.study in ('elastic','all'):
        r=[elastic(h,ref)[-1] for h in (.03125,.015625)];H.dump(out/'elastic_recovery.json',r);print('Elastic recovery:',r,flush=True)
        if not all(v['passed'] for v in r):raise RuntimeError('Elastic recovery failed')
    cases=[]
    if a.study in ('main','all'):cases += [('PF_FINE',.015625,a.steps,'PF',.5),('CZM_FINE',.015625,a.steps,'CZM',.5)]
    if a.study in ('mesh','all'):cases += [('PF_COARSE',.03125,a.steps,'PF',.5)]
    if a.study in ('increments','all'):cases += [('PF_FINE_STEPS',.015625,2*a.steps,'PF',.5)]
    if a.study in ('calibration','all'):cases += [('PF_REF_I',.015625,a.steps,'PF',0.),('PF_REF_II',.015625,a.steps,'PF',1.)]
    if a.study=='finest':cases += [('PF_FINEST',.0078125,a.steps,'PF',.5)]
    for name,h,steps,kind,beta in cases:
        if (out/name/'summary.json').exists() and (out/name/'fields.npz').exists() and (out/name/'history.csv').exists():
            print('Reusing completed',name,flush=True);continue
        solve(out,name,h,steps,a.peak,kind,ref,beta)
    report(out)
if __name__=='__main__':main()
