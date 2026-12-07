"""Compare existing CZM cases; verify graph discretization independently of fracture physics."""
import argparse, json, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def require(ok,msg):
    if not ok: raise ValueError(msg)

def load(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def interp(t,v,q):
    require(np.all(np.diff(t)>0),'Non-increasing interpolation abscissa')
    require(q.min()>=t[0]-1e-9 and q.max()<=t[-1]+1e-9,'Interpolation outside available domain')
    return np.stack([np.interp(q,t,x) for x in v.reshape(len(t),-1).T],axis=-1).reshape((len(q),)+v.shape[1:])

def grid(a,v):
    c=a['coords_xz_mm']; x=np.unique(c[:,0]); z=np.unique(c[:,1]); ix=np.searchsorted(x,c[:,0]); iz=np.searchsorted(z,c[:,1]);
    require(len(x)*len(z)==len(c) and len(set(zip(ix,iz)))==len(c),'Non-rectangular mesh')
    g=np.empty(v.shape[:-1]+(len(z),len(x))); g[...,iz,ix]=v
    return g,x,z

def graph_test(a):
    c=a['coords_xz_mm']; e=a['edge_index']; w=a['edge_geometric_weight']; area=np.broadcast_to(a['area_mm2'],(len(c),)); i,j=e
    require(np.all(w>0) and len(set(map(tuple,np.sort(e.T,axis=1))))==len(w),'Invalid graph edges')
    deg=np.bincount(e.ravel(),minlength=len(c)); interior=deg==4
    def lap(f):
        flux=w*(f[j]-f[i]); return (np.bincount(i,weights=flux,minlength=len(c))-np.bincount(j,weights=flux,minlength=len(c)))/area
    # Exact quadratic Laplacians on orthogonal uniform grid interior only.
    tests={name:float(np.max(np.abs(lap(f)[interior]-exact))) for name,f,exact in [('constant',np.ones(len(c)),0),('linear_x',c[:,0],0),('linear_z',c[:,1],0),('quadratic_x',c[:,0]**2,2),('quadratic_z',c[:,1]**2,2)]}
    require(max(tests.values())<1e-8,'Geometric Laplacian manufactured test failed')
    return dict(nodes=len(c),edges=len(w),interior_nodes=int(interior.sum()),max_interior_errors=tests,dx_mm=24/len(np.unique(c[:,0])),dz_mm=8/len(np.unique(c[:,1])))

def fields(a):
    D=a['reference_D_ip']; return D.mean(-1),D.max(-1)

def metrics(a,b):
    diff=b-a; return dict(mae=float(np.mean(abs(diff))),rmse=float(np.sqrt(np.mean(diff**2))),max_abs=float(np.max(abs(diff))))

def saveplot(out,name,x,curves,xlab,ylab,title):
    fig,ax=plt.subplots(figsize=(8,4.5));
    for lab,y in curves: ax.plot(x,y,label=lab)
    ax.set(xlabel=xlab,ylabel=ylab,title=title); ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/name,dpi=160);plt.close(fig)

def measured_branch(a):
    t=a['times_s']; h=a['reference_hist_U2']; u=-np.interp(t,h[:,0],h[:,1]);
    # Use first passage through increasing measured displacement; discard plateau/reversal samples.
    # Reject significant reversal rather than silently sort histories.
    env=np.maximum.accumulate(u); reversal=float(np.max(env-u)); require(reversal<1e-6,'Measured displacement reversal exceeds 1e-6 mm; branch segmentation needed')
    keep=np.r_[True,np.diff(env)>1e-9]; return u[keep],keep,reversal

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    B=load(args.input/'PF04C_BASE.npz');Z=load(args.input/'PF04C_Z8.npz');S=load(args.input/'PF04C_SLOW.npz');t=B['times_s'];
    gb,x,z=grid(B,fields(B)[0]); gz,xf,zf=grid(Z,fields(Z)[0]); mb,_,_=grid(B,fields(B)[1]);mz,_,_=grid(Z,fields(Z)[1]);
    require(np.allclose(x,xf) and len(zf)==2*len(z) and np.allclose(z,zf.reshape(-1,2).mean(1)),'Fine/coarse grids not nested')
    require(np.allclose(B['area_mm2'],2*Z['area_mm2'][0]),'Unequal coarse/fine area ratio')
    require(np.max(abs(t-Z['times_s']))<1e-6,'BASE/Z8 time grids differ unexpectedly')
    # Area-average fine mean, max-pool fine maximum. Pair frames on nominal matched output schedule.
    fine=gz.reshape(len(t),len(z),2,len(x)).mean(2); fmax=mz.reshape(len(t),len(z),2,len(x)).max(2)
    rows=[]
    for k,tt in enumerate(t):
        m=metrics(gb[k],fine[k]); mm=metrics(mb[k],fmax[k]); A=mb[k]>=.1; C=fmax[k]>=.1; union=(A|C).sum(); jacc=float((A&C).sum()/union) if union else None
        rows.append(dict(time_ms=tt*1000,mean_mae=m['mae'],mean_rmse=m['rmse'],mean_max_abs=m['max_abs'],max_mae=mm['mae'],max_rmse=mm['rmse'],jaccard_Dmax_ge_0_1=jacc,coarse_flagged=int(A.sum()),fine_restricted_flagged=int(C.sum())))
    with (out/'mesh_comparison_by_frame.csv').open('w',newline='') as f: wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    peak=int(np.argmax([r['mean_rmse'] for r in rows])); active=np.flatnonzero(np.max(mb,axis=(1,2))>0); final=rows[-1]
    # Compare rate at common measured displacement (first loading passage only), not equal time.
    uB,kB,revB=measured_branch(B);uS,kS,revS=measured_branch(S);q=np.linspace(max(uB[0],uS[0]),min(uB[-1],uS[-1]),401)
    require(np.all(np.diff(q)>0),'No common displacement interval')
    dB,dmB=fields(B);dS,dmS=fields(S); matchB=interp(uB,dB[kB].mean(1),q);matchS=interp(uS,dS[kS].mean(1),q)
    # Force and dissipation at the same measured displacement via frame times; no extrapolation.
    def hist_at(a,key,mask,u):
        h=a[key]; vals=np.interp(a['times_s'],h[:,0],h[:,1]);return interp(u,vals[mask],q)
    forceB=hist_at(B,'reference_hist_RF2',kB,uB);forceS=hist_at(S,'reference_hist_RF2',kS,uS);enB=hist_at(B,'reference_hist_ALLDMD',kB,uB);enS=hist_at(S,'reference_hist_ALLDMD',kS,uS)
    np.savetxt(out/'rate_matched_displacement.csv',np.column_stack([q,matchB,matchS,forceB,forceS,enB,enS]),delimiter=',',header='measured_displacement_magnitude_mm,BASE_mean_D,SLOW_mean_D,BASE_RF2_N,SLOW_RF2_N,BASE_ALLDMD_Nmm,SLOW_ALLDMD_Nmm',comments='')
    saveplot(out,'01_mesh_spatial_error.png',t*1000,[('Mean D RMSE',[r['mean_rmse'] for r in rows]),('Max D RMSE',[r['max_rmse'] for r in rows])],'Time (ms)','Damage error','BASE versus Z8 restricted to Z4')
    for k,name in [(peak,'02_peak_spatial_difference.png'),(len(t)-1,'03_final_spatial_difference.png')]:
        fig,ax=plt.subplots(figsize=(10,3.5));im=ax.imshow(fine[k]-gb[k],extent=[0,24,0,8],origin='lower',aspect='equal',vmin=-1,vmax=1,cmap='RdBu_r');fig.colorbar(im,ax=ax,label='Z8 restricted minus BASE mean D');ax.set(xlabel='X (mm)',ylabel='Z (mm)',title=f'Spatial damage difference at {t[k]*1000:.2f} ms');fig.tight_layout();fig.savefig(out/name,dpi=160);plt.close(fig)
    saveplot(out,'04_rate_damage.png',q,[('BASE',matchB),('SLOW',matchS)],'Measured displacement magnitude (mm)','Mean SDEG','Rate comparison at matched displacement')
    saveplot(out,'05_rate_force.png',q,[('BASE',forceB),('SLOW',forceS)],'Measured displacement magnitude (mm)','RF2 (N, signed)','Reaction-force comparison')
    saveplot(out,'06_rate_dissipation.png',q,[('BASE',enB),('SLOW',enS)],'Measured displacement magnitude (mm)','ALLDMD (N mm)','Damage dissipation comparison')
    report=dict(graph={'BASE':graph_test(B),'Z8':graph_test(Z)},mesh={'all_frame_mean_D':metrics(gb,fine),'all_frame_max_D':metrics(mb,fmax),'post_onset_mean_D':metrics(gb[active],fine[active]),'peak_mean_rmse_frame':rows[peak],'final_frame':final,'max_time_mismatch_s':float(np.max(abs(t-Z['times_s'])))},rate={'matched_measured_displacement_range_mm':[float(q[0]),float(q[-1])],'max_reversal_mm':[revB,revS],'mean_D_difference':metrics(matchB,matchS),'force_difference_N':metrics(forceB,forceS),'dissipation_difference_Nmm':metrics(enB,enS),'last_common_point':dict(BASE_mean_D=float(matchB[-1]),SLOW_mean_D=float(matchS[-1]),BASE_dissipation=float(enB[-1]),SLOW_dissipation=float(enS[-1]))},limitations=['Two meshes, one refinement direction; not a proof of spatial convergence.','Fine mean D is area-averaged; fine maximum D is max-pooled; threshold overlap is a proxy not crack area.','Rate comparison uses interpolation of sampled histories at first increasing measured displacement passage; hold evolution is not isolated.','Manufactured Laplacian tests verify geometry on interior cells, not PF-CZM physics. No spatial phase-field PDE solved.','Both simulations use conventional CZM; no learned graph gating or memory.'])
    (out/'04C9B_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
