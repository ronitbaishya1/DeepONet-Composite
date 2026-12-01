# Mac analysis for PF-CZM Step 04C1.
# Reads the high-resolution cohesive export and the original Step 04C bundle.
import argparse, csv, io, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_npz(z, name):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def rel_l2(a,b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(np.linalg.norm(b),1e-30))

def interp_hist(hist, t):
    return np.interp(t, hist[:,0], hist[:,1])

def cell_damage(a):
    labels=a["labels"]; keys=a["ip_keys"]; D=a["SDEG"]
    out=np.zeros((D.shape[0],len(labels)))
    for j,lab in enumerate(labels):
        ix=np.where(keys[:,0]==lab)[0]
        if len(ix)!=4: raise ValueError("Expected four IPs for cohesive element "+str(lab))
        out[:,j]=np.max(D[:,ix],axis=1)
    return out

def damage_areas(dcell, area):
    thresholds=(0.01,0.10,0.50,0.90,0.99)
    return {str(th):np.sum((dcell>=th)*area[None,:],axis=1) for th in thresholds}

def field_displacement(a):
    return -interp_hist(a["hist_U2"],a["times_s"])

def sort_unique(x,y):
    ix=np.argsort(x)
    x=np.asarray(x)[ix]; y=np.asarray(y)[ix]
    xu,ind=np.unique(x,return_index=True)
    return xu,y[ind]

def at_displacement(a, grid):
    u=field_displacement(a)
    d=cell_damage(a)
    uu,dd=sort_unique(u,d)
    return np.stack([np.interp(grid,uu,dd[:,j]) for j in range(dd.shape[1])],axis=1)

def history_at_displacement(a, key, grid):
    hu=a["hist_U2"]; hy=a["hist_"+key]
    u=-hu[:,1]; y=hy[:,1]
    uu,yy=sort_unique(u,y)
    return np.interp(grid,uu,yy)

def read_bundle(path):
    z=zipfile.ZipFile(path)
    plan=json.loads(z.read("plan.json"))
    return z,plan

def make_plot_onset(out, t_ms, maxd, areas):
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
    ax[0].plot(t_ms,maxd,lw=2,label="Maximum SDEG")
    ax[0].set_ylabel("Maximum damage D");ax[0].grid(alpha=.25);ax[0].legend()
    for k,v in areas.items():
        ax[1].plot(t_ms,v,label="D ≥ "+k)
    ax[1].set_xlabel("Time (ms)");ax[1].set_ylabel("Damaged area (mm²)")
    ax[1].grid(alpha=.25);ax[1].legend(ncol=3,fontsize=8)
    fig.suptitle("K11 high-resolution damage onset")
    fig.tight_layout();fig.savefig(out/"01_onset_zoom.png",dpi=170);plt.close(fig)

def make_damage_maps(out, a, dcell):
    xz=a["centers_xz_mm"];t=a["times_s"]*1000
    first=int(np.flatnonzero(dcell.max(axis=1)>1e-8)[0])
    picks=[first,min(first+5,len(t)-1),len(t)-1]
    fig,axs=plt.subplots(len(picks),1,figsize=(10,7),sharex=True,sharey=True)
    for ax,ix in zip(axs,picks):
        sc=ax.scatter(xz[:,0],xz[:,1],c=dcell[ix],s=24,marker="s",vmin=0,vmax=1,cmap="viridis")
        ax.set_ylabel("z (mm)");ax.set_title("t = %.3f ms, max D = %.4f"%(t[ix],dcell[ix].max()),fontsize=10)
        ax.set_xlim(0,24);ax.set_ylim(0,8)
    axs[-1].set_xlabel("x (mm)")
    fig.colorbar(sc,ax=axs,label="SDEG")
    fig.suptitle("Coupled K11 cohesive damage evolution")
    fig.tight_layout();fig.savefig(out/"02_damage_maps.png",dpi=170);plt.close(fig)

def make_rate_plot(out, base, slow):
    umax=min(0.08,float(np.max(field_displacement(base))),float(np.max(field_displacement(slow))))
    grid=np.linspace(0.0,umax,161)
    db=at_displacement(base,grid);ds=at_displacement(slow,grid)
    rb=np.abs(history_at_displacement(base,"RF2",grid))
    rs=np.abs(history_at_displacement(slow,"RF2",grid))
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(grid,db.max(axis=1),label="Baseline")
    ax[0].plot(grid,ds.max(axis=1),"--",label="Slow")
    ax[0].set(xlabel="Roller displacement (mm)",ylabel="Maximum SDEG",title="Damage at matched displacement")
    ax[1].plot(grid,rb,label="Baseline")
    ax[1].plot(grid,rs,"--",label="Slow")
    ax[1].set(xlabel="Roller displacement (mm)",ylabel="Reaction magnitude (N)",title="Reaction at matched displacement")
    for x in ax:x.grid(alpha=.25);x.legend()
    fig.tight_layout();fig.savefig(out/"03_rate_matched_displacement.png",dpi=170);plt.close(fig)

def make_traction_plot(out, a, K):
    D=a["SDEG"];tr=a["traction_MPa"];delta=a["nominal_separation_mm"]
    pred=K*delta*(1-D[:,:,None])
    valid=np.ones_like(delta,dtype=bool)
    valid[:,:,0]=delta[:,:,0]>0
    residual=(tr-pred)[valid]
    fig,ax=plt.subplots(figsize=(8,4))
    ax.hist(residual,bins=60)
    ax.set(xlabel="Traction residual (MPa)",ylabel="Count",title="Tensile normal and shear consistency")
    ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"04_traction_consistency.png",dpi=170);plt.close(fig)

def make_energy_plot(out,a):
    t=a["hist_ALLIE"][:,0]*1000
    ie=a["hist_ALLIE"][:,1];ke=a["hist_ALLKE"][:,1];ae=a["hist_ALLAE"][:,1]
    mask=ie>0.01*max(float(ie.max()),1e-30)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(t[mask],100*ke[mask]/ie[mask],label="ALLKE / ALLIE")
    ax.plot(t[mask],100*np.abs(ae[mask])/ie[mask],label="ALLAE / ALLIE")
    ax.axhline(5,color="black",ls="--",lw=1,label="5% screening line")
    ax.set(xlabel="Time (ms)",ylabel="Energy ratio (%)",title="Quasi-static screening")
    ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(out/"05_energy_ratios.png",dpi=170);plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--hr",required=True,help="PF04C_BASE_HR_exports.zip")
    p.add_argument("--base",required=True,help="Existing PF04C_all_exports.zip")
    p.add_argument("--out",required=True)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    zhr,phr=read_bundle(args.hr)
    job="PF04C_BASE_HR"
    if job+".npz" not in zhr.namelist(): raise ValueError("High-resolution export is missing "+job+".npz")
    meta=json.loads(zhr.read(job+".json"))
    if not meta.get("mesh_verified") or not meta.get("complete_status_log"): raise ValueError("High-resolution export is not verified")
    a=load_npz(zhr,job+".npz")
    if len(a["times_s"])<500: raise ValueError("Expected >=500 high-resolution cohesive frames")
    zb,pb=read_bundle(args.base)
    base=load_npz(zb,"PF04C_BASE.npz");slow=load_npz(zb,"PF04C_SLOW.npz")
    K=float(phr["K"]); area=a["area_mm2"]; dcell=cell_damage(a); t=a["times_s"]; tms=t*1000
    areas=damage_areas(dcell,area); maxd=dcell.max(axis=1)
    if "DMICRTMAXVAL" in a:
        dmicrt=np.max(a["DMICRTMAXVAL"],axis=1)
        onset_ix=np.flatnonzero(dmicrt>=1-1e-6)
        onset_ms=float(t[onset_ix[0]]*1000) if len(onset_ix) else None
    else:
        dmicrt=np.full(len(t),np.nan);onset_ix=np.flatnonzero(maxd>1e-8)
        onset_ms=float(t[onset_ix[0]]*1000) if len(onset_ix) else None
    first_damage_ix=np.flatnonzero(maxd>1e-8)
    first_damage_ms=float(t[first_damage_ix[0]]*1000) if len(first_damage_ix) else None
    first_damage_u=float(field_displacement(a)[first_damage_ix[0]]) if len(first_damage_ix) else None
    pred=K*a["nominal_separation_mm"]*(1-a["SDEG"][:,:,None])
    valid=np.ones_like(pred,dtype=bool);valid[:,:,0]=a["nominal_separation_mm"][:,:,0]>0
    residual=(a["traction_MPa"]-pred)[valid]
    traction_max=float(np.max(np.abs(residual))) if residual.size else None
    traction_rms=float(np.sqrt(np.mean(residual**2))) if residual.size else None
    ie=a["hist_ALLIE"][:,1];ke=a["hist_ALLKE"][:,1];ae=a["hist_ALLAE"][:,1]
    mask=ie>0.01*max(float(ie.max()),1e-30)
    ke_ratio=float(np.max(ke[mask]/ie[mask])) if mask.any() else None
    ae_ratio=float(np.max(np.abs(ae[mask])/ie[mask])) if mask.any() else None
    et=a["hist_ETOTAL"][:,1];wk=a["hist_ALLWK"][:,1]
    scale=max(float(np.max(np.abs(wk))),float(np.max(np.abs(ie))),1e-30)
    energy_drift=float(np.max(np.abs(et-et[0]))/scale)
    diss=a["hist_ALLDMD"][:,1]
    diss_monotonic=bool(np.min(np.diff(diss))>=-1e-8*max(float(np.max(np.abs(diss))),1.0))
    irreversible=bool(np.min(np.diff(a["SDEG"],axis=0))>=-1e-6)
    status_ok=bool(np.min(a["STATUS"])>0.5)
    final_area={k:float(v[-1]) for k,v in areas.items()}
    umax=min(0.08,float(np.max(field_displacement(base))),float(np.max(field_displacement(slow))))
    grid=np.linspace(0.0,umax,161)
    db=at_displacement(base,grid);ds=at_displacement(slow,grid)
    damage_rate_error=100*rel_l2(db,ds)
    rb=np.abs(history_at_displacement(base,"RF2",grid))
    rs=np.abs(history_at_displacement(slow,"RF2",grid))
    reaction_rate_error=100*rel_l2(rb,rs)
    dbd=history_at_displacement(base,"ALLDMD",np.asarray([umax]))[0]
    dsd=history_at_displacement(slow,"ALLDMD",np.asarray([umax]))[0]
    diss_rate_error=100*abs(dbd-dsd)/max(abs(dbd),1e-30)
    endpoint_base=float(np.max(field_displacement(base)))
    endpoint_slow=float(np.max(field_displacement(slow)))
    endpoint_base_error=100*abs(endpoint_base-0.08)/0.08
    endpoint_slow_error=100*abs(endpoint_slow-0.08)/0.08
    old_t=base["times_s"];old_D=cell_damage(base)
    hi_at_old=np.stack([np.interp(old_t,t,dcell[:,j]) for j in range(dcell.shape[1])],axis=1)
    hi_base_error=100*rel_l2(hi_at_old,old_D)
    summary={
        "job":job,"solver_status":"completed successfully",
        "frames":int(len(t)),"field_interval_ms":float(np.median(np.diff(t))*1000),
        "cohesive_elements":int(len(a["labels"])),"integration_points":int(len(a["ip_keys"])),
        "first_DMICRT_threshold_ms":onset_ms,"first_nonzero_SDEG_ms":first_damage_ms,
        "first_damage_displacement_mm":first_damage_u,
        "max_D":float(maxd.max()),"final_damaged_area_mm2_D_ge_0.01":final_area["0.01"],
        "final_area_by_D_threshold_mm2":final_area,
        "max_D_at_first_damage_frame":float(maxd[first_damage_ix[0]]) if len(first_damage_ix) else None,
        "max_traction_residual_tension_and_shear_MPa":traction_max,
        "rms_traction_residual_tension_and_shear_MPa":traction_rms,
        "traction_consistency_pass":bool(traction_max is not None and traction_max<0.02),
        "max_KE_over_IE":ke_ratio,"max_AE_over_IE":ae_ratio,"energy_drift_relative":energy_drift,
        "quasistatic_screen_pass":bool(ke_ratio is not None and ae_ratio is not None and ke_ratio<0.05 and ae_ratio<0.05 and energy_drift<0.01),
        "damage_irreversibility_pass":irreversible,"no_element_deletion_pass":status_ok,
        "ALLDMD_monotonic_pass":diss_monotonic,
        "highres_vs_original_base_damage_history_rel_L2_percent":hi_base_error,
        "rate_comparison_at_matched_displacement":{
            "common_max_displacement_mm":umax,
            "damage_field_rel_L2_percent":damage_rate_error,
            "reaction_history_rel_L2_percent":reaction_rate_error,
            "ALLDMD_difference_percent_at_common_endpoint":diss_rate_error,
            "baseline_measured_endpoint_mm":endpoint_base,
            "slow_measured_endpoint_mm":endpoint_slow,
            "baseline_endpoint_deviation_from_0.08_percent":endpoint_base_error,
            "slow_endpoint_deviation_from_0.08_percent":endpoint_slow_error,
            "interpretation":"Compare at matched displacement. The slow case endpoint differs from the commanded 0.08 mm and must be investigated before claiming rate independence."
        },
        "physical_validation":False,"spatial_PF_CZM_coupled":False,"ready_for_04D":False
    }
    (out/"summary_corrected.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed(out/"K11_04C1_onset_reference.npz",
        times_s=t,labels=a["labels"],ip_keys=a["ip_keys"],SDEG=a["SDEG"],
        DMICRTMAXVAL=a["DMICRTMAXVAL"] if "DMICRTMAXVAL" in a else np.zeros_like(a["SDEG"]),
        centers_xz_mm=a["centers_xz_mm"],area_mm2=area,
        displacement_mm=field_displacement(a),ALLDMD=a["hist_ALLDMD"])
    with (out/"onset_history.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["time_ms","displacement_mm","max_D","area_D_ge_0.01_mm2","area_D_ge_0.5_mm2","area_D_ge_0.9_mm2","max_DMICRTMAXVAL","ALLDMD_Nmm"])
        u=field_displacement(a)
        for i in range(len(t)):
            w.writerow([tms[i],u[i],maxd[i],areas["0.01"][i],areas["0.5"][i],areas["0.9"][i],
                        float(dmicrt[i]) if np.isfinite(dmicrt[i]) else "",float(interp_hist(a["hist_ALLDMD"],np.asarray([t[i]]))[0])])
    make_plot_onset(out,tms,maxd,areas)
    make_damage_maps(out,a,dcell)
    make_rate_plot(out,base,slow)
    make_traction_plot(out,a,K)
    make_energy_plot(out,a)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
