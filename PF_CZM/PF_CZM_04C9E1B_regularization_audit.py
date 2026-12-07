#!/usr/bin/env python3
"""04C9E1B: audit unchanged 04B kernel; no FE feedback or recalibration."""
import argparse,csv,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04B_surface as pf

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def table(p,r):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
def ratio(a,b):return np.divide(a,b,out=np.zeros_like(a),where=b>1e-30)
def tag(k,e,g):return '%s_ELL_%03d_X%d_Z%d'%(k,round(e*100),*g)
def restrict(v,g,c):
    nx,nz=g;cx,cz=c
    assert nx%cx==0 and nz%cz==0
    return v.reshape(-1,cz,nz//cz,cx,nx//cx).mean(axis=(2,4)).reshape(-1,cx*cz)
def synthetic(m,peak):
    t=np.linspace(0,.054,241);x,z=m['xy'].T
    s=np.exp(-.5*((x-12)/.55)**2-.5*((z-4)/.8)**2);s/=s.max()
    h=lambda a:a*a*(3-2*a)
    a=np.where(t<=.036,h(np.clip(t/.036,0,1)),1-.55*h(np.clip((t-.036)/.018,0,1)))
    delta=np.zeros((len(t),len(x),4,3));delta[...,1]=pf.ST[1]/pf.K*np.sqrt(peak)*a[:,None,None]*s[None,:,None]
    return t,delta

def audit(m,delta,r):
    D,d=r['D'],r['d'];A=float(r['A']);G=float(r['Gref']);ell=float(r['ell']);v=A*d
    Q,Y,beta,_=pf.kin(delta,pf.ST);y0,_,c=pf.cal(beta,pf.ST,pf.GI,pf.GII)
    Dc,dp=pf.mapping(v,A);area=m['area'][None,:]
    # Derivatives of the incremental potential in v=A*d, in identical units.
    drive=area*dp*Y.mean(axis=2);resist=area*dp*(y0/(1-c*D[:,:,None])**2).mean(axis=2)
    regular=2*G*ell**2/A**2*(m['L']@v.T).T
    semi=lambda u:np.sqrt(((m['B']@u.T).T**2)@m['w'])
    sd,sD=semi(d),semi(D);prev=np.vstack([np.zeros_like(v[:1]),v[:-1]])
    active=(v-prev>1e-8)&(v<A-1e-8);norm=lambda a:np.linalg.norm(a,axis=1)
    yr,_,_=pf.cal(np.array(.5),pf.ST,pf.GI,pf.GII);scale=float(m['area'].min()*yr)
    proj=np.max(abs(v-np.clip(v-(resist-drive+regular)/scale,prev,A)),axis=1)
    h=dict(sd=sd,sD=sD,drive=norm(drive),resist=norm(resist),regular=norm(regular),active_ratio=ratio(norm(regular*active),norm(drive*active)),active_drive=norm(drive*active),ratio=ratio(norm(regular),norm(drive)),proj=proj)
    s=dict(A=A,initial_dD_dd=2*A,max_Q=float(Q.max()),max_phase=float(d.max()),mapping_error=float(abs(D-Dc).max()),gradient_energy_error=float(abs(G*ell**2*sd**2-r['grad']).max()),recomputed_projected_residual=float(proj.max()),min_phase_increment=float(np.diff(d,axis=0).min()),final_phase_seminorm=float(sd[-1]),final_damage_seminorm=float(sD[-1]),final_gradient_amplification=float(ratio(sD,sd)[-1]),peak_regularization_to_driving=float(h['ratio'].max()),peak_active_regularization_to_driving=float(h['active_ratio'].max()),final_grad_to_diss=float(ratio(r['grad'],r['diss'])[-1]))
    s['audit_pass']=bool(s['mapping_error']<1e-10 and s['gradient_energy_error']<1e-10 and s['recomputed_projected_residual']<3e-6 and s['min_phase_increment']>=-1e-10 and np.isfinite(D).all() and np.isfinite(d).all())
    return s,h

def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['pilot','standard'],default='standard');a=p.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=True);(out/'cases').mkdir(exist_ok=True);(out/'plots').mkdir(exist_ok=True)
    m,t,delta,_,_,src=pf.source(a.audit);kernel=sha(pf.__file__);script=sha(__file__)
    yr,gr,_=pf.cal(np.array(.5),pf.ST,pf.GI,pf.GII);A=float(gr/yr)
    vv=np.r_[np.geomspace(1e-4,1,100),np.linspace(.01*A,.99*A,100)];eps=np.maximum(1e-5,1e-4*vv)
    _,dp=pf.mapping(vv,A);fd=(pf.mapping(vv+eps,A)[0]-pf.mapping(vv-eps,A)[0])/(2*eps)
    derivative=float(np.max(abs(fd-dp)/np.maximum(abs(dp),1e-7)))
    if derivative>1e-4:raise RuntimeError('Derivative check failed '+str(derivative))
    base=(144,16);grids=[base] if a.study=='pilot' else [base,(288,16),(144,32),(288,32)];ells=[0.,.25] if a.study=='pilot' else [0.,.25,1.]
    kinds=['FE','SYN_Q4'] if a.study=='pilot' else ['FE','SYN_Q4','SYN_Q25'];jobs=[(k,g,e) for k in kinds for g in (grids if k=='FE' else [base]) for e in ells]
    data={};hist={};rows=[];current=None
    for k,g,e in jobs:
        n=tag(k,e,g);mm=pf.mesh(*g)
        if current!=(k,g):
            if not pf.checks(mm)['passed']:raise RuntimeError('Spatial operator check failed')
            if k=='FE':tt=t;_,dd=pf.resample(m,delta,*g)
            else:tt,dd=synthetic(mm,4 if k=='SYN_Q4' else 25)
            current=(k,g)
        old=a.previous/'cases'/('ELL_%03d_X%d_Z%d'%(round(e*100),*g)+'.npz');f=out/'cases'/(n+'.npz');meta=f.with_suffix('.json');osig=dict(source=src['sha256'],kernel=kernel,grid=list(g),ell=e);sig=dict(**osig,script=script,kind=k)
        if f.exists() and meta.exists() and json.loads(meta.read_text())==sig:r=load(f);origin='cache'
        elif k=='FE' and old.exists() and old.with_suffix('.json').exists() and json.loads(old.with_suffix('.json').read_text())==osig:r=load(old);origin='04C9E1'
        else:
            print('RUN',n,flush=True);r=pf.surface(mm,dd,pf.ST,pf.GI,pf.GII,e,.5);origin='new'
        if r['D'].shape!=(len(tt),g[0]*g[1]) or float(r['ell'])!=e or not np.isclose(float(r['A']),A):raise RuntimeError('Unexpected metadata '+n)
        s=pf.summarize(n,mm,tt,r);c,h=audit(mm,dd,r)
        if origin!='cache':np.savez_compressed(f,**r);dump(meta,sig)
        s.update(c,kind=k,ell_mm=e,origin=origin,final_mean_D=float(r['D'][-1].mean()));rows.append(s);data[k,e,g]=(tt,r);hist[k,e,g]=h
        print('CHECK',n,origin,'kernel',s['passed'],'audit',s['audit_pass'],'energy %',s['energy_error_pct'],flush=True)
    pairs=[];diffs={}
    def compare(label,k,e,g,e2,g2):
        tt,r=data[k,e,g];t2,b=data[k,e2,g2];assert np.array_equal(tt,t2)
        d=restrict(b['D'],g2,g)-r['D'];er=np.sqrt(np.mean(d*d,axis=1));i=int(er.argmax());diffs[label]=(tt,er,d[i],g,i)
        pairs.append(dict(comparison=label,kind=k,ell_first=e,ell_second=e2,grid_first=str(g),grid_second=str(g2),peak_D_RMSE=float(er[i]),peak_time_ms=float(tt[i]*1000),final_D_RMSE=float(er[-1]),max_local_D_difference=float(abs(d).max()),final_mean_D_difference=float(b['D'][-1].mean()-r['D'][-1].mean())))
    for k,g in dict.fromkeys((k,g) for k,g,e in jobs):
        for e in ells[1:]:compare(tag(k,e,g)+'_vs_ZERO',k,0.,g,e,g)
    if a.study=='standard':
        for e in ells:
            for g1,g2,axis in [(base,(288,16),'X'),(base,(144,32),'Z'),((288,16),(288,32),'Z_FINE'),((144,32),(288,32),'X_FINE')]:compare('AXIS_'+axis+'_'+str(e),'FE',e,g1,e,g2)
    table(out/'case_summary.csv',rows);table(out/'comparisons.csv',pairs)
    term_rows=[]
    for k,g,e in jobs:
        tt,r=data[k,e,g];h=hist[k,e,g]
        for i,ti in enumerate(tt):
            term_rows.append(dict(case=tag(k,e,g),time_ms=float(ti*1000),driving_L2_Nmm=float(h['drive'][i]),resistance_L2_Nmm=float(h['resist'][i]),regularization_L2_Nmm=float(h['regular'][i]),regularization_to_driving=float(h['ratio'][i]) if h['drive'][i]>1e-30 else '',advancing_ratio=float(h['active_ratio'][i]) if h['active_drive'][i]>1e-30 else '',phase_seminorm=float(h['sd'][i]),damage_seminorm=float(h['sD'][i]),projected_residual=float(h['proj'][i])))
    table(out/'term_history.csv',term_rows)
    def save(fig,name):fig.tight_layout();fig.savefig(out/'plots'/name,dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4));d=np.r_[0,np.geomspace(1e-8,1,500)];D,dp=pf.mapping(A*d,A);ax[0].plot(d,D);ax[0].set(xscale='symlog',xlabel='Phase d',ylabel='Degradation D');ax[1].loglog(d[1:-1],A*dp[1:-1]);ax[1].set(xlabel='Phase d',ylabel='dD/dd');save(fig,'01_mapping_and_derivative.png')
    for keys,labels,name in [(('sd','sD'),('Phase gradient seminorm','Damage gradient seminorm'),'02_phase_vs_damage_gradients'),(('ratio','active_ratio'),('Regularization / driving','Ratio on advancing cells'),'03_term_balance'),(('mean','max'),('Mean degradation','Maximum degradation'),'04_zero_regularization')]:
        fig,ax=plt.subplots(len(kinds),2,figsize=(11,3.2*len(kinds)),squeeze=False)
        for i,k in enumerate(kinds):
            for e in ells:
                tt,r=data[k,e,base];h=hist[k,e,base];h=dict(h,mean=r['D'].mean(axis=1),max=r['D'].max(axis=1))
                for j,key in enumerate(keys):
                    y=h[key]
                    if key=='ratio':y=np.where(h['drive']>1e-30,y,np.nan)
                    if key=='active_ratio':y=np.where(h['active_drive']>1e-30,y,np.nan)
                    ax[i,j].plot(tt*1000,y,label='ell=%g'%e)
            for j,x in enumerate(ax[i]):x.set(title=k,xlabel='Time (ms)',ylabel=labels[j]);x.grid(alpha=.2);x.legend(fontsize=8)
        save(fig,name+'.png')
    fig,ax=plt.subplots(len(kinds),len(ells),figsize=(4*len(ells),3*len(kinds)),squeeze=False,layout='constrained')
    for i,k in enumerate(kinds):
        for j,e in enumerate(ells):
            tt,r=data[k,e,base];im=ax[i,j].imshow(r['D'][-1].reshape(base[1],base[0]),origin='lower',extent=[0,24,0,8],vmin=0,vmax=1,aspect='auto');ax[i,j].set(title='%s ell=%g'%(k,e),xlabel='x (mm)',ylabel='z (mm)')
    fig.colorbar(im,ax=ax.ravel().tolist(),label='D');fig.savefig(out/'plots/05_localized_damage_maps.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for label,(tt,er,_,_,_) in diffs.items():
        if label.startswith('AXIS'):ax[1].plot(tt*1000,er,label=label)
        elif 'X144_Z16' in label:ax[0].plot(tt*1000,er,label=label.replace('_vs_ZERO',''))
    for x,title in zip(ax,['Nonzero vs zero regularization','Directional refinement']):
        x.set(title=title,xlabel='Time (ms)',ylabel='Spatial D RMSE');x.grid(alpha=.2)
        if x.get_legend_handles_labels()[0]:x.legend(fontsize=7)
    save(fig,'06_spatial_error.png')
    fig,ax=plt.subplots(len(kinds),len(ells)-1,figsize=(5*(len(ells)-1),3*len(kinds)),squeeze=False,layout='constrained')
    for i,k in enumerate(kinds):
        for j,e in enumerate(ells[1:]):
            tt,er,d,g,it=diffs[tag(k,e,base)+'_vs_ZERO'];v=max(float(abs(d).max()),1e-12);im=ax[i,j].imshow(d.reshape(g[1],g[0]),origin='lower',extent=[0,24,0,8],vmin=-v,vmax=v,cmap='RdBu_r',aspect='auto');ax[i,j].set(title='%s ell=%g at %.2f ms'%(k,e,tt[it]*1000),xlabel='x (mm)',ylabel='z (mm)');fig.colorbar(im,ax=ax[i,j])
    fig.savefig(out/'plots/07_peak_difference_maps.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(13,5));xx=np.arange(len(rows));ax[0].bar(xx,[r['energy_error_pct'] for r in rows]);ax[0].axhline(.5,ls='--');ax[0].set(ylabel='Energy error (%)');ax[1].bar(xx,[r['recomputed_projected_residual'] for r in rows]);ax[1].axhline(3e-6,ls='--');ax[1].set(ylabel='Projected residual')
    for x in ax:x.set_xticks(xx,[r['case'] for r in rows],rotation=75,ha='right',fontsize=7)
    save(fig,'08_numerical_checks.png')
    dump(out/'04C9E1B_summary.json',dict(source=src,kernel_sha256=kernel,script_sha256=script,study=a.study,A=A,derivative_max_relative_error=derivative,all_checks_pass=all(r['passed'] and r['audit_pass'] for r in rows),cases=rows,comparisons=pairs,scope='Unchanged one-way kernel; synthetic pure shear diagnostic only; interpolated intact FE histories are not refined FE solutions. No model recalibration.'))
    with zipfile.ZipFile(out/'PF_CZM_04C9E1B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in [out/'case_summary.csv',out/'comparisons.csv',out/'term_history.csv',out/'04C9E1B_summary.json']+sorted((out/'plots').glob('*.png')):z.write(f,str(f.relative_to(out)))
    print('DONE',out/'PF_CZM_04C9E1B_results.zip',flush=True)
if __name__=='__main__':main()
