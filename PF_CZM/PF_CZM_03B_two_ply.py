#!/usr/bin/env python3
"""03B: independent two-ply Q4 plane-stress FE, fixed pure-mode interface PF-CZM.
Controlled shear patches, Mode I DCB recovery, intact ENF screening only.
N, mm, MPa. No nonlinear changing-mode-ratio fracture, no Abaqus or NO.
"""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, block_diag
from scipy.sparse.linalg import spsolve
import PF_CZM_01_DCB as b
import PF_CZM_01C_refinement as r
import PF_CZM_02A_orthotropic as ortho
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

P=dict(r.P); P.update(Ks=18000.,fs=60.,GII=.8)
C=ortho.matrices(ortho.K11)[2]

def mesh(x,y,a0,periodic=False,dcb_gauge=False):
    p=dict(P,L=float(x[-1]),H=float(y[-1]),a0=a0)
    half=ortho.mesh(x,y,p,C); nd=half['nd']; xy=half['xy']; nnode=len(xy)
    sign=np.tile([1.,-1.],nnode); K=half['kb']*.5
    kb=block_diag((K,K.multiply(sign[:,None]).multiply(sign[None,:])),format='csr')
    # Each ply has its own unknowns, including coincident interface nodes.
    ids=np.arange(nnode).reshape(len(y),len(x)); ia=int(np.argmin(abs(x-a0)))
    assert abs(x[ia]-a0)<1e-12
    mapping=np.arange(2*nd)
    if periodic:
        for off in (0,nd):
            for j in range(len(y)):
                mapping[off+2*ids[j,-1]:off+2*ids[j,-1]+2]=off+2*ids[j,0]+np.arange(2)
    # Remove the DCB global infinitesimal rigid rotation without suppressing relative slip.
    # Tie the horizontal motion of the two outer left corners; the symmetric solution satisfies this.
    if dcb_gauge:mapping[nd+2*ids[-1,0]]=2*ids[-1,0]
    _,mapping=np.unique(mapping,return_inverse=True); nr=int(mapping.max()+1)
    T=coo_matrix((np.ones(2*nd),(np.arange(2*nd),mapping)),shape=(2*nd,nr)).tocsr();kb=(T.T@kb@T).tocsr()
    def jump(start,end,component):
        n=end-start; ed=np.stack([ids[0,start:end],ids[0,start+1:end+1]],1)*2+component
        cols=np.column_stack((ed,ed+nd)); vals=np.column_stack((b.N,-b.N));
        return (coo_matrix((np.tile(vals.ravel(),n),(np.repeat(np.arange(2*n),4),np.repeat(cols,2,axis=0).ravel())),shape=(2*n,2*nd)).tocsr()@T).tocsr()
    hi=np.diff(x)[ia:]; lump=np.zeros(len(hi)+1);lump[:-1]+=hi/2;lump[1:]+=hi/2
    return dict(kb=kb,Bn=jump(ia,len(x)-1,1),Bs=jump(ia,len(x)-1,0),Bc=jump(0,ia,1),cw=np.repeat(np.diff(x)[:ia]/2,2),wt=np.repeat(hi/2,2),hi=hi,lump=lump,n=len(hi),x=x[ia:],qp=(x[ia:-1,None]+hi[:,None]*(b.G+1)/2).ravel(),xy=xy,cells=half['cells'],ids=ids,nd=nd,map=mapping,T=T,nr=nr,axes=(x,y),periodic=periodic)

def boundary(m,case):
    ids=m['ids'];nd=m['nd'];x,y=m['axes'];bc={}
    def setval(i,val):
        j=int(m['map'][i]);
        if j in bc and abs(bc[j]-val)>1e-10:raise ValueError('Incompatible periodic BC')
        bc[j]=float(val)
    if case=='DCB':
        for j in ids[:,0]:setval(2*j+1,.5);setval(nd+2*j+1,-.5)
        setval(0,0);setval(nd,0)
    elif case=='ENF':
        setval(nd+2*ids[-1,0]+1,0);setval(nd+2*ids[-1,-1]+1,0);setval(nd+2*ids[-1,0],0)
        mid=np.argmin(abs(x-6));setval(2*ids[-1,mid]+1,-1)
    else:
        profile=1+.22*np.cos(2*np.pi*x/x[-1]) if case=='SHEAR_LOCAL' else np.ones_like(x)
        shear=0 if case=='COMPRESSION' else 1.; comp=-1. if case=='COMPRESSION' else (-.30 if case=='COMPRESSION_SHEAR' else 0.)
        for j,node in enumerate(ids[-1]):
            setval(2*node,.5*shear*profile[j]);setval(nd+2*node,-.5*shear*profile[j]);setval(2*node+1,.5*comp);setval(nd+2*node+1,-.5*comp)
    fixed=np.array(sorted(bc));v=np.zeros(m['nr']);v[fixed]=[bc[k] for k in fixed];free=np.setdiff1d(np.arange(m['nr']),fixed)
    return v,fixed,free

def mech(m,bc,g,D,u=None,contact=False):
    v,fixed,free=bc;u=np.zeros(m['nr']) if u is None else u.copy();u[fixed]=D*v[fixed]
    kb,Bn,Bs,Bc=m['kb'],m['Bn'],m['Bs'],m['Bc'];wt=m['wt'];kn,ks=P['K'],P['Ks'];g=np.asarray(g).ravel(); sh=wt*ks*g
    def residual(w):
        n=Bn@w;s=Bs@w;c=Bc@w;nc=wt*kn*np.where(n>=0,g,1.); cc=m['cw']*kn*(c<0) if contact else np.zeros_like(c)
        R=kb@w+Bn.T@(nc*n)+Bs.T@(sh*s)+Bc.T@(cc*c)
        return R,n,s,c,nc,cc
    for it in range(60):
        R,n,s,c,nc,cc=residual(u);err=float(np.max(abs(R[free]),initial=0))
        if err<2e-8:break
        H=kb+Bn.T@Bn.multiply(nc[:,None])+Bs.T@Bs.multiply(sh[:,None])+Bc.T@Bc.multiply(cc[:,None]);du=spsolve(H[free][:,free],-R[free]);slope=R[free]@du
        for j in range(30):
            w=u.copy();w[free]+=2.**(-j)*du;rr,nn,ss,ccc,_,_=residual(w);dv=w-u
            def dif(a,z):return (z-a)*(z+a)
            de=(kb@u)@dv+.5*dv@(kb@dv)+.5*kn*np.sum(wt*(g*dif(np.maximum(n,0),np.maximum(nn,0))+dif(np.minimum(n,0),np.minimum(nn,0))))+.5*np.sum(sh*dif(s,ss))
            if contact:de+=.5*kn*np.sum(m['cw']*dif(np.minimum(c,0),np.minimum(ccc,0)))
            if np.max(abs(rr[free]),initial=0)<2e-8 or de<=1e-4*2.**(-j)*slope+1e-14:break
        else:raise RuntimeError('Mechanical line search failed')
        u=w
    else:raise RuntimeError('Mechanical equilibrium failed')
    stored=.5*u@(kb@u)+.5*np.sum(wt*(kn*(g*np.maximum(n,0)**2+np.minimum(n,0)**2)+ks*g*s*s))
    if contact:stored+=.5*kn*np.sum(m['cw']*np.minimum(c,0)**2)
    return u,float(R@v),err,n,s,float(stored),c

def ray(m,case,n,s):
    # The fixed-mode law is only legal for pure opening or pure shear.
    if case=='DCB':
        if np.max(abs(s),initial=0)>1e-8:raise RuntimeError('Mode I has shear; fixed-ray law invalid')
        return np.maximum(n,0).reshape(-1,2),dict(P)
    if np.max(np.maximum(n,0),initial=0)>1e-8:raise RuntimeError('Shear case has positive opening; fixed-ray law invalid')
    return abs(s).reshape(-1,2),dict(P,K=P['Ks'],ft=P['fs'],Gc=P['GII'])

def onset(m,op,p):
    avg=np.zeros(m['n']+1)
    for j in (0,1):avg[j:j+m['n']]+=m['hi']/2*(op**2@b.N[:,j])
    avg/=m['lump'];k=int(np.argmax(avg));return (float(p['ft']/p['K']/np.sqrt(avg[k])) if avg[k]>1e-25 else None),float(m['x'][k])

def write_json(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False))

def simulate(out,name,m,case,steps,peak=None):
    bc=boundary(m,case); one=np.ones(2*m['n']);u0,F0,e0,n0,s0,_,_=mech(m,bc,one,.01);u0/=.01;F0/=.01;n0/=.01;s0/=.01
    op0,p=ray(m,case,n0,s0);threshold,xx=onset(m,op0,p)
    if peak is None:peak=1.15*threshold if threshold is not None else .008
    loads=np.r_[np.linspace(0,peak,steps+1),np.linspace(peak,.5*peak,steps//6+1)[1:]];A=2*p['Gc']*p['K']/p['ft']**2
    d=np.zeros(m['n']+1);u=np.zeros(m['nr']);rows=[];states=[];losses=[];normal=[];shear=[];work=prevF=prevD=0.;up=None
    t0=time.perf_counter()
    for step,D in enumerate(loads):
        lower=d.copy()
        if not np.any(d) and (threshold is None or D<threshold):
            u=u0*D;F=F0*D;eq=e0*D/.01;n=n0*D;s=s0*D;g=one;pg=0.;it=0;stored=.5*F*D
        else:
            for it in range(350):
                z=b.interp(d);g=b.law(z*(2-z),A).ravel();u,F,eq,n,s,stored,_=mech(m,bc,g,D,u);op,_=ray(m,case,n,s);new=r.update(d,lower,op,m,p,A);change=np.max(abs(new-d));d=new
                if change<2e-7:
                    z=b.interp(d);g=b.law(z*(2-z),A).ravel();u,F,eq,n,s,stored,_=mech(m,bc,g,D,u);op,_=ray(m,case,n,s);_,gr=r.damage_fun(d,op,m,p,A);pg=r.residual(d,gr,lower,m)
                    if pg<3e-6:break
            else:raise RuntimeError(f'{name} staggered failed step {step}')
        ray(m,case,n,s);z=b.interp(d);q=z*(2-z);frac=p['Gc']*(np.sum(m['wt']*q.ravel())+p['ell']**2*np.sum(np.diff(d)**2/m['hi']));work+=.5*(F+prevF)*(D-prevD);prevD,prevF=D,F
        Q=(P['K']*np.maximum(n,0)/P['ft'])**2+(P['Ks']*s/P['fs'])**2
        loss=1-g;rows.append(dict(step=step,load_mm=float(D),reaction_N=F,max_loss=float(loss.max()),max_Q=float(Q.max()),max_d=float(d.max()),eq_N=eq,damage_residual=pg,work_Nmm=float(work),stored_Nmm=float(stored),fracture_Nmm=float(frac),iterations=it+1));states.append(d.copy());losses.append(loss.copy());normal.append(n.copy());shear.append(s.copy())
        if step==steps:up=np.asarray(m['T']@u)
        if step%30==0:print(name,step,'loss',round(float(loss.max()),5),flush=True)
    states,losses,normal,shear=map(np.asarray,(states,losses,normal,shear));f=np.array([v['reaction_N'] for v in rows]);w=np.array([v['work_Nmm'] for v in rows]);stored=np.array([v['stored_Nmm'] for v in rows]);frac=np.array([v['fracture_Nmm'] for v in rows]);ids=np.flatnonzero(losses[:steps+1].max(axis=1)>1e-4)
    summary=dict(case=name,mode=case,elements_per_arm=len(m['cells']),independent_dofs=m['nr'],onset_mm=threshold,onset_x_mm=xx if threshold is not None else None,peak_load_mm=peak,first_loss_mm=float(loads[ids[0]]) if len(ids) else None,intact_stiffness_N_per_mm=F0,peak_reaction_N=float(f[:steps+1].max()),max_loss=float(losses[steps].max()),max_d=float(states[steps].max()),hotspot_x_mm=float(m['qp'][np.argmax(losses[steps])]) if losses[steps].max()>0 else None,fracture_energy_Nmm=float(frac[steps]),max_eq_N=max(v['eq_N'] for v in rows),max_damage_residual=max(v['damage_residual'] for v in rows),min_damage_increment=float(np.diff(states,axis=0).min()),unload_damage_change=float(np.max(abs(states[steps:]-states[steps]))),energy_error_fraction=float(np.max(abs(w-stored-frac))/max(np.max(abs(w)),1e-20)),max_opening_mm=float(np.maximum(normal,0).max()),max_abs_sliding_mm=float(abs(shear).max()),runtime_s=time.perf_counter()-t0)
    if case in ('SHEAR_UNIFORM','COMPRESSION_SHEAR','COMPRESSION'):
        # Uniform patch analytic series compliance (periodic x gives constrained transverse strain).
        H=m['axes'][1][-1]; comp=-1. if case=='COMPRESSION' else (-.30 if case=='COMPRESSION_SHEAR' else 0.)
        shear_drive=0. if case=='COMPRESSION' else 1.
        # Compare actual shear/normal displacements and tractions via analytic force equilibrium in series.
        gs=1-losses; ts=P['Ks']*gs*shear; tn=P['K']*normal
        predicted_s=shear+2*H/C[2,2]*ts; predicted_n=normal+2*H/C[1,1]*tn
        q_exact=np.clip((np.maximum.accumulate(abs(shear),axis=0)/(p['ft']/p['K'])-1)/(A-1),0,1)
        summary['uniform_damage_law_error']=float(np.max(abs(losses-(1-b.law(q_exact,A)))))
        summary['uniform_series_max_error_mm']=float(max(np.max(abs(predicted_s-shear_drive*loads[:,None])),np.max(abs(predicted_n-comp*loads[:,None]))))
    else:summary['uniform_series_max_error_mm']=0.;summary['uniform_damage_law_error']=0.
    summary['damage_endpoint_mismatch']=float(np.max(abs(states[:,0]-states[:,-1]))) if m['periodic'] else 0.
    summary['checks_pass']=bool(summary['damage_endpoint_mismatch']<1e-6 and summary['uniform_series_max_error_mm']<1e-8 and summary['uniform_damage_law_error']<5e-5 and summary['max_eq_N']<2e-8 and summary['max_damage_residual']<3e-6 and summary['min_damage_increment']>=-1e-10 and summary['unload_damage_change']<1e-7 and summary['energy_error_fraction']<.005 and (summary['max_loss']==0 if case=='COMPRESSION' else summary['max_loss']>1e-4))
    folder=out/name;folder.mkdir(exist_ok=True);b.csvout(folder/'history.csv',rows);np.savez_compressed(folder/'fields.npz',load=loads,force=f,state=states,loss=losses,normal=normal,shear=shear,qp=m['qp'],interface_x=m['x'],xy=m['xy'],cells=m['cells'],u_peak=up,work=w,stored=stored,fracture=frac);write_json(folder/'summary.json',summary);print(name,summary['checks_pass'],flush=True);return summary

def enf(out):
    rows=[]
    for h in (.03125,.015625):
        m=mesh(*r.axes(h,True),4.);bc=boundary(m,'ENF');u,F,eq,n,s,_,c=mech(m,bc,np.ones(2*m['n']),.01,contact=True);Q=(P['K']*np.maximum(n,0)/P['ft'])**2+(P['Ks']*s/P['fs'])**2;beta=np.divide(P['Ks']*s*s,P['Ks']*s*s+P['K']*np.maximum(n,0)**2,out=np.zeros_like(s),where=(P['Ks']*s*s+P['K']*np.maximum(n,0)**2)>1e-25);i=int(np.argmax(Q));row=dict(h_mm=h,elements_per_arm=len(m['cells']),stiffness_N_per_mm=F/.01,first_local_Q1_load_mm=float(.01/np.sqrt(Q[i])),hotspot_x_mm=float(m['qp'][i]),beta_at_hotspot=float(beta[i]),max_eq_N=eq,max_precrack_penetration_mm=float(max(0,-c.min())),mixed_active_points=int(np.sum((Q>.01*Q.max())&(beta>.01)&(beta<.99))))
        rows.append(row);np.savez_compressed(out/f'ENF_{h:g}.npz',qp=m['qp'],Q=Q,beta=beta,normal=n,shear=s,xy=m['xy'],cells=m['cells'],u=np.asarray(m['T']@u));print('ENF',row,flush=True)
    b.csvout(out/'enf_elastic.csv',rows);return rows

def compare(out,ref):
    with np.load(out/'DCB/fields.npz') as a,np.load(ref) as z:
        if not np.allclose(a['load'],z['opening'],rtol=0,atol=1e-12) or not np.allclose(a['qp'],z['qp'],rtol=0,atol=1e-12):raise ValueError('Reference load/mesh differs; use original K11_fixed fields and 120 steps')
        def rel(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30))
        e=dict(force_rel_l2=rel(a['force'],z['force']),loss_rel_l2=rel(a['loss'],z['loss']),damage_rel_l2=rel(a['state'],z['state']),upper_peak_u_rel_l2=rel(a['u_peak'][:len(z['u_peak'])],z['u_peak']),fracture_rel_l2=rel(a['fracture'],z['fracture']),max_shear_mm=float(abs(a['shear']).max()));e['pass']=bool(max(e[k] for k in ('force_rel_l2','loss_rel_l2','damage_rel_l2','upper_peak_u_rel_l2','fracture_rel_l2'))<.01 and e['max_shear_mm']<1e-8);return e

def plots(out,rows,enfrows,ref):
    folder=out/'plots';folder.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=160);plt.close(fig)
    if (out/'DCB/fields.npz').exists():
        with np.load(out/'DCB/fields.npz') as z,np.load(ref) as q:
            fig,ax=plt.subplots(1,2,figsize=(10,4));i=int(np.argmax(z['load']));ax[0].plot(q['opening'],q['force'],label='02A half model');ax[0].plot(z['load'],z['force'],'--',label='03B two plies');ax[1].plot(q['qp'],q['loss'][i],label='02A');ax[1].plot(z['qp'],z['loss'][i],'--',label='03B');ax[0].set(xlabel='Opening (mm)',ylabel='Reaction (N)');ax[1].set(xlabel='x (mm)',ylabel='Stiffness loss',xlim=(4,4.5));[a.legend() for a in ax];save(fig,'01_mode_I_recovery.png')
    patches=[v['case'] for v in rows if v['case']!='DCB']
    if patches:
        fig,ax=plt.subplots(1,2,figsize=(11,4));fig2,ay=plt.subplots(1,2,figsize=(11,4));fig3,az=plt.subplots(1,2,figsize=(11,4))
        for k in patches:
            with np.load(out/k/'fields.npz') as z:
                i=int(np.argmax(z['load']));ax[0].plot(z['load'],z['force'],label=k);ax[1].plot(z['interface_x'],z['state'][i],label=k);ay[0].plot(z['qp'],z['normal'][i]*P['K'],label=k);ay[1].plot(z['qp'],z['shear'][i]*P['Ks']*(1-z['loss'][i]),label=k);az[0].plot(np.arange(len(z['load'])),z['state'].max(axis=1),label=k);az[1].plot(np.arange(len(z['load'])),z['work']-z['stored']-z['fracture'],label=k)
        for a,x,y in [(ax[0],'Applied amplitude (mm)','Generalized reaction (N)'),(ax[1],'x (mm)','Phase field d'),(ay[0],'x (mm)','Normal trial traction (MPa)'),(ay[1],'x (mm)','Shear traction (MPa)'),(az[0],'Increment','Maximum d'),(az[1],'Increment','Energy imbalance (N mm)')]:a.set(xlabel=x,ylabel=y);a.legend(fontsize=7)
        save(fig,'02_shear_response.png');save(fig2,'03_compression_and_shear.png');save(fig3,'04_irreversibility_energy.png')
    if enfrows:
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        for row in enfrows:
            with np.load(out/f'ENF_{row["h_mm"]:g}.npz') as z:
                ax[0].plot(z['qp'],z['Q']/z['Q'].max(),label=str(row['h_mm']));ax[1].plot(z['qp'],z['beta'],label=str(row['h_mm']))
        ax[0].set(xlabel='x (mm)',ylabel='Q / max(Q)');ax[1].set(xlabel='x (mm)',ylabel='Shear energy fraction');[a.legend(title='Min h (mm)') for a in ax];save(fig,'05_enf_elastic_screen.png')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['all','dcb','shear','enf'],default='all');ap.add_argument('--out',default='Results/PF_CZM_03B_two_ply/demo01');ap.add_argument('--reference',default='Results/PF_CZM_02A_orthotropic/demo01/cases/K11_fixed/fields.npz');ap.add_argument('--steps',type=int,default=120);a=ap.parse_args();assert a.steps>=30
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ref=Path(a.reference);rows=[];er=[];rec=None
    if a.study in ('all','dcb'):
        if not ref.is_file():raise FileNotFoundError('Missing Step 02A K11_fixed fields.npz: '+str(ref))
        if a.steps!=120:raise ValueError('DCB recovery requires 120 loading increments')
        rows.append(simulate(out,'DCB',mesh(*r.axes(.015625,True),4.,dcb_gauge=True),'DCB',a.steps,r.PEAK));rec=compare(out,ref);print('DCB recovery:',rec,flush=True)
    if a.study in ('all','shear'):
        for h in (.125,.0625):
            x=np.linspace(0,2,round(2/h)+1);y=np.linspace(0,.25,round(.25/h)+1)
            for case in (('SHEAR_LOCAL','SHEAR_UNIFORM','COMPRESSION_SHEAR','COMPRESSION') if h==.125 else ('SHEAR_LOCAL',)):
                rows.append(simulate(out,case+f'_{h:g}',mesh(x,y,0.,True),case,a.steps,peak=.0135 if case=='SHEAR_LOCAL' else None))
    if a.study in ('all','enf'):er=enf(out)
    # Existing cases are retained across separate study calls; regenerate aggregate summaries.
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('*/summary.json'))];
    if (out/'DCB/fields.npz').exists():rec=compare(out,ref)
    if (out/'enf_elastic.csv').exists() and not er:
        import csv
        with (out/'enf_elastic.csv').open() as f:er=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    lookup={v['case']:v for v in rows};conv={}
    if all(k in lookup for k in ('SHEAR_LOCAL_0.125','SHEAR_LOCAL_0.0625')):
        aa,bb=lookup['SHEAR_LOCAL_0.125'],lookup['SHEAR_LOCAL_0.0625'];conv={k:100*abs(aa[k]/bb[k]-1) for k in ('onset_mm','peak_reaction_N','max_loss','fracture_energy_Nmm')}
    write_json(out/'summary.json',dict(scope=__doc__,interface=P,material=ortho.K11,reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest() if rec else None,mode_I_recovery=rec,cases=rows,shear_mesh_change_pct=conv,shear_mesh_screen_pass=bool(conv and conv['onset_mm']<3 and conv['peak_reaction_N']<1 and conv['max_loss']<5 and conv['fracture_energy_Nmm']<5) if conv else None,enf=er));
    if rows:b.csvout(out/'summary.csv',[{k:v.get(k) for k in dict.fromkeys(k for row in rows for k in row)} for v in rows])
    plots(out,rows,er,ref);print('Outputs',out.resolve(),flush=True)
    if (rec and not rec['pass']) or any(not v['checks_pass'] for v in rows):raise SystemExit('Numerical gate NOT passed; inspect summary.json')
if __name__=='__main__':main()
