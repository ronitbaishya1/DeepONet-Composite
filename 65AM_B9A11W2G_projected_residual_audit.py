#!/usr/bin/env python3
"""B9A11W2-G: diagnostic projected-residual, Galerkin and LSPG comparison.

Uses EXISTING B9A9 fixed-q Abaqus reference cases, original B5, B9A11U-trained
B5 and the explicitly approximate B9A10L/K C3D8R candidate force law.

G1: split FEM displacement error into B5-modal and unresolved components.
G2: compare 1-step W2-like residual LS, displacement-space Galerkin and
    symmetric-positive Galerkin, with identical modal bases and correction cap.
G3: inspect projected force Jacobian singular values, modal stiffness symmetry,
    positive definiteness, force residual projection and true-error alignment.

OFFLINE FEM reference and oracle are for METRICS ONLY, never in candidate solves.
No checkpoint edits, no FEM solves, no GitHub writes, no production authorization.
Existing 24 B9A9 cases are DEVELOPMENT ONLY, not independent holdout validation.
"""
from __future__ import annotations
import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT_OUTPUT = "65AM_B9A11W2G_projected_residual_audit"
REGIONS = (("inner_left", "L"), ("inner_right", "R"))
MODELS = (("original_B5", "u0"), ("trained_B5", "u1"))
METHODS = ("W2_LSPG", "Galerkin", "Symmetric_Galerkin", "FEM_oracle_OFFLINE")


def rms(x):
    a = np.asarray(x, float)
    return float(np.sqrt(np.mean(a*a)))


def cosine(x, y):
    x = np.asarray(x,float).reshape(-1)
    y = np.asarray(y,float).reshape(-1)
    z = float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(x@ y / z) if z > 1e-30 else None


def change(after, before):
    return 100.*(float(after)/float(before)-1.) if before > 1e-30 else 0.


def csv_save(p, records):
    if not records: raise RuntimeError("No records for " + str(p))
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader();writer.writerows(records)


def finite_matrix(name, x):
    if not np.isfinite(x).all(): raise RuntimeError("Nonfinite " + name)


def orthobasis(V, bc):
    """Return free-DOF Euclidean Q and R: V_free^T = Q @ R.

    V is (m,n,3), exact-zero on prescribed nodes. Q is (3*nfree,m).
    """
    V=np.asarray(V,float)
    assert V.ndim==3 and V.shape[-1]==3
    if np.max(np.abs(V[:,bc,:]))>1e-10: raise RuntimeError("Basis changes known q")
    A=V[:,~bc,:].reshape(len(V),-1).T
    Q,R=np.linalg.qr(A,mode="reduced")
    sv=np.linalg.svd(R,compute_uv=False)
    if sv[-1] < max(sv[0],1.)*1e-10:
        raise RuntimeError("Nearly dependent correction modes; choose fewer modes")
    if np.linalg.norm(Q@R-A)/max(np.linalg.norm(A),1.)>1e-9:
        raise RuntimeError("Bad QR decomposition")
    return Q,R,sv


def inflate(free, shape, bc):
    d=np.zeros(shape,float)
    d[~bc]=np.asarray(free,float).reshape((-1,3))
    return d


def capped(d, cap):
    mag=rms(d)
    if mag>cap: d=d*(cap/mag)
    return d


def eigstats(K):
    s=np.linalg.svd(K,compute_uv=False)
    return float(s[0]/max(s[-1],1e-30)),float(s[-1]),float(s[0])


def physics_candidates(u,V,bc,force,cap,fd,ridge,J=None):
    """No FEM truth enters this solver. Corrections share an identical basis/cap.

    Galerkin: Q^T (r + KQ c) = 0. Galerkin is one linearized step, not a
    nonlinear equilibrium solve. Symmetric form is only tried if SPD.
    W2 LSPG matches W2's damped LS plus residual-only line-search rule.
    """
    if J is None:
        raise ValueError("Pass separately computed B5 force FD Jacobian")
    f0=force(u);r=f0[~bc].reshape(-1)
    Q,R,_=orthobasis(V,bc)
    KQ=np.linalg.solve(R.T,J.T).T   # J @ inv(R), no explicit inverse
    finite_matrix("KQ",KQ)
    gram=Q.T@KQ
    sym=.5*(gram+gram.T)
    sym_eig=np.linalg.eigvalsh(sym)
    ksv=np.linalg.svd(KQ,compute_uv=False)
    if ksv[-1]<1e-14: raise RuntimeError("Near-zero projected force tangent")
    gram_cond,_,_=eigstats(gram)
    # Residual LS matches W2 finite-difference LS scaling, same ridge and cap.
    scale=max(float(np.linalg.norm(f0[bc])),1e-10)
    A=(J/scale)*cap
    b=-r/scale
    coef=np.linalg.lstsq(np.vstack([A,math.sqrt(ridge)*np.eye(len(V))]),
            np.r_[b,np.zeros(len(V))],rcond=None)[0]
    d_lspg=capped(np.einsum("k,kij->ij",cap*coef,V),cap)
    # W2 line search: only accept corrections lowering approximate free residual.
    current=float(np.linalg.norm(r))/scale
    chosen=np.zeros_like(u);ls_factor=0.
    for fac in (1.,.5,.25,.125):
        trial=fac*d_lspg
        score=float(np.linalg.norm(force(u+trial)[~bc]))/scale
        if score<current*(1.-1e-4):
            chosen=trial;ls_factor=float(fac);break
    rhs=-Q.T@r
    # Small displacement-basis regularization is separate from W2 LS ridge.
    # Units are consistent: H [N/mm], regularizer is relative to H norm.
    reg=ridge*max(np.linalg.norm(gram,2),1e-20)
    try:
        c_gal=np.linalg.solve(gram+reg*np.eye(len(V)),rhs)
        d_gal=capped(inflate(Q@c_gal,u.shape,bc),cap)
    except np.linalg.LinAlgError:
        d_gal=None
    d_sym=None
    if sym_eig[0]>1e-8*max(abs(sym_eig[-1]),1e-20):
        try:
            c_sym=np.linalg.solve(sym+reg*np.eye(len(V)),rhs)
            d_sym=capped(inflate(Q@c_sym,u.shape,bc),cap)
        except np.linalg.LinAlgError:
            d_sym=None
    result={"W2_LSPG":chosen,"Galerkin":d_gal,
            "Symmetric_Galerkin":d_sym}
    for name,d in result.items():
        if d is not None:
            if rms(d)>cap*(1+1e-9) or np.max(abs(d[bc]))>1e-12:
                raise RuntimeError(name+" violates known q or cap")
    # The FEM error projected into Q is NOT used for any of the above candidates.
    diag={"Q":Q,"R":R,"KQ":KQ,"r":r,"gram":gram,
        "sym_eigen_min":float(sym_eig[0]),"sym_eigen_max":float(sym_eig[-1]),
        "gram_condition":gram_cond,"KQ_condition":float(ksv[0]/ksv[-1]),
        "KQ_sigma_min":float(ksv[-1]),"KQ_sigma_max":float(ksv[0]),
        "gram_skew_fraction":float(np.linalg.norm(gram-gram.T)/max(np.linalg.norm(gram),1e-30)),
        "line_search_factor_W2":ls_factor,"reference_force_norm_N":scale}
    return result,diag


def oracle_correction(e,Q,bc,cap):
    projected=Q@(Q.T@np.asarray(e)[~bc].reshape(-1))
    delta=inflate(projected,np.asarray(e).shape,bc)
    return capped(delta,cap)


def selftest():
    rng=np.random.default_rng(2026)
    n=9;bc=np.zeros(n,bool);bc[[0,-1]]=True
    V=np.zeros((2,n,3));V[0,1:-1,0]=1.;V[1,1:-1,1]=1.
    Q,R,_=orthobasis(V,bc)
    assert abs(np.linalg.norm(Q.T@Q-np.eye(2)))<1e-11
    # SPD and imposed external force produce exact free-DOF Galerkin result.
    K=np.diag(np.linspace(2.,5.,3*n))
    target=4e-6*V[0]-2e-6*V[1]
    def f(u):return (K@(u-target).reshape(-1)).reshape(n,3)
    J=np.stack([((f(np.zeros_like(target)+1e-6*v)-f(np.zeros_like(target)-1e-6*v))/(2e-6))[~bc].reshape(-1) for v in V],axis=1)
    methods,diag=physics_candidates(np.zeros_like(target),V,bc,f,1e-3,1e-6,1e-8,J)
    for name in ("W2_LSPG","Galerkin","Symmetric_Galerkin"):
        d=methods[name]
        assert d is not None and np.max(abs(d[bc]))==0
        assert np.linalg.norm(f(d)[~bc])<np.linalg.norm(f(np.zeros_like(target))[~bc])
    assert diag["sym_eigen_min"]>0
    e=target
    oracle=oracle_correction(e,Q,bc,1e-3)
    assert np.linalg.norm(oracle[~bc])<=np.linalg.norm(e[~bc])+1e-10
    assert rms(target-(methods["Galerkin"]))<rms(target)
    print("B9A11W2G SELFTEST PASS | QR | Galerkin | LS | SPD | fixed q | cap")


def run(args,write):
    root=Path(args.project).expanduser().resolve()
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    W0=importlib.import_module("65AM_B9A11W0_weak_form_gate")
    W2=importlib.import_module("65AM_B9A11W2_guarded_equilibrium_refinement")
    ctx=W0.context(root,args);ctx["root"]=root
    H=ctx["H"]
    records=[];diagrows=[];singular_rows=[]
    with np.load(root/W0.H_PATH,allow_pickle=False) as z:
        for region,letter in REGIONS:
            d=ctx["data"][region]
            tree=d["cKDTree"](d["coords"])
            for i in range(args.cases):
                job=f"B9A9_{letter}{i+1:02d}"
                fem=H.make_case(z,job)
                dist,mapping=tree.query(fem["X"],k=1)
                if float(np.max(dist))>2e-5 or len(np.unique(mapping))!=len(mapping):
                    raise RuntimeError("Bad node map " + job)
                bc=H.boundary(fem["X"]);u_fem=np.asarray(fem["U"],float)
                if np.max(abs(d["lift"][i][mapping][bc]-u_fem[bc]))>args.bc_tolerance_mm:
                    raise RuntimeError("Fixed-q FEM/B5 lift mismatch: "+job)
                force=W2.force_model_fem_and_b5(ctx,fem,d["branch"][i,:3])
                screen=W0.metrics(force(u_fem),fem["RF"],bc)
                if screen["force_gap_pct"]>args.max_reference_force_pct or screen["force_free_gap_pct"]>args.max_reference_free_pct:
                    raise RuntimeError("FEM reference gate failed " + job)
                group="material" if i<4 else "interface" if i<8 else "combined"
                # The FEM reference is NOT used to form any physics candidate.
                faces=W0.FACES[letter]
                true_forces=[];scales=[]
                for face in faces:
                    vec,scale=H.pca_force(fem,fem["RF"],ctx["anchor"],face)
                    true_forces.extend(np.asarray(vec,float).reshape(-1).tolist())
                    scales.extend(np.broadcast_to(np.asarray(scale,float),np.asarray(vec,float).shape).reshape(-1).tolist())
                true_forces=np.asarray(true_forces,float)
                scales=np.asarray(scales,float)
                if np.min(abs(scales))<1e-20:raise RuntimeError("Bad PCA scaling")
                for model,key in MODELS:
                    u=np.asarray(d[key][i][mapping],float)
                    if np.max(abs(u[bc]-u_fem[bc]))>args.bc_tolerance_mm:
                        raise RuntimeError("Fixed q changed "+job+model)
                    V=W2.make_basis(d["d"]["basis"],mapping,bc,args.modes)
                    J=W2.numerical_force_jacobian(force,u,V,bc,args.fd_mm)
                    physics,loc=physics_candidates(u,V,bc,force,args.cap_rms_mm,args.fd_mm,args.ridge,J)
                    e=u_fem-u
                    Q=loc["Q"]
                    delta_offline=oracle_correction(e,Q,bc,args.cap_rms_mm)
                    cand={**physics,"FEM_oracle_OFFLINE":delta_offline}
                    projected=Q@(Q.T@e[~bc].reshape(-1))
                    e_free=e[~bc].reshape(-1)
                    free_total=float(np.linalg.norm(e_free))
                    span_frac=float(np.linalg.norm(projected)/max(free_total,1e-30))
                    orth_res=np.linalg.norm(e_free-projected)
                    r=loc["r"];KQ=loc["KQ"]
                    modeled=KQ@np.linalg.lstsq(KQ,r,rcond=None)[0]
                    residual_mode_frac=float(np.linalg.norm(modeled)/max(np.linalg.norm(r),1e-30))
                    modal_true_grad=KQ.T@r
                    ideal_modal_projection=Q.T@e_free
                    # True-reference quantities appear ONLY in diagnostics below.
                    sd=dict(job=job,region=region,group=group,model=model,
                        modes=len(V),correction_cap_mm=args.cap_rms_mm,
                        reference_force_control_free_pct=screen["force_free_gap_pct"],
                        mode_projection_fraction=span_frac,
                        unresolved_fraction=float(orth_res/max(free_total,1e-30)),
                        projected_force_residual_fraction=residual_mode_frac,
                        local_modal_gram_condition=loc["gram_condition"],
                        local_force_J_condition=loc["KQ_condition"],
                        local_force_J_sigma_min=loc["KQ_sigma_min"],
                        local_force_J_sigma_max=loc["KQ_sigma_max"],
                        reduced_stiffness_skew_fraction=loc["gram_skew_fraction"],
                        reduced_sym_stiffness_min_eigen=loc["sym_eigen_min"],
                        reduced_sym_stiffness_max_eigen=loc["sym_eigen_max"],
                        modal_gradient_dot_oracle=float(modal_true_grad@ideal_modal_projection),
                        modal_gradient_oracle_cosine=cosine(modal_true_grad,ideal_modal_projection),
                        W2_LSPG_line_search_factor=loc["line_search_factor_W2"])
                    diagrows.append(sd)
                    singular=np.linalg.svd(KQ,compute_uv=False)
                    for j,sv in enumerate(singular,1):
                        singular_rows.append(dict(job=job,region=region,group=group,model=model,
                            singular_value_index=j,force_J_singular_value=sv,
                            reduced_Galerkin_stiffness_condition=loc["gram_condition"]))
                    f0=force(u)
                    before_f=float(np.linalg.norm(f0[~bc]))
                    before_err=rms(u-u_fem)
                    before_pca=[]
                    for face in faces:
                        vec,scale=H.pca_force(fem,f0,ctx["anchor"],face)
                        before_pca.extend((np.asarray(vec,float)/np.asarray(scale,float)).reshape(-1).tolist())
                    truth_pca=true_forces/scales
                    before_interface=rms(np.asarray(before_pca)-truth_pca)
                    for method in METHODS:
                        delta=cand[method]
                        present=delta is not None
                        row=dict(job=job,region=region,group=group,model=model,method=method,
                            method_available=bool(present),
                            correction_uses_FEM_truth=bool(method=="FEM_oracle_OFFLINE"),
                            correction_cap_mm=args.cap_rms_mm,
                            baseline_U_rmse_mm=before_err,
                            baseline_interface_RMS_65V=before_interface,
                            baseline_free_force_N=before_f,
                            before_reference_normalized_free_pct=float(100*before_f/max(np.linalg.norm(fem["RF"][bc]),1e-30)),
                            after_U_rmse_mm=None,displacement_error_change_pct=None,
                            after_interface_RMS_65V=None,interface_error_change_pct=None,
                            after_free_force_N=None,free_residual_change_pct=None,
                            correction_rms_mm=None,correction_cosine_to_FEM=None,
                            changes_prescribed_q=None,deployable_candidate=False)
                        if present:
                            corrected=u+delta
                            after_force=force(corrected)
                            force_norm=float(np.linalg.norm(after_force[~bc]))
                            pca=[]
                            for face in faces:
                                v,scale=H.pca_force(fem,after_force,ctx["anchor"],face)
                                pca.extend((np.asarray(v,float)/np.asarray(scale,float)).reshape(-1).tolist())
                            err=rms(corrected-u_fem)
                            force_err=rms(np.asarray(pca)-truth_pca)
                            q_changed=bool(np.max(abs(delta[bc]))>args.q_tolerance_mm)
                            if q_changed or rms(delta)>args.cap_rms_mm*(1+1e-6):
                                raise RuntimeError("Candidate violates q/cap "+job)
                            row.update(after_U_rmse_mm=err,
                                displacement_error_change_pct=change(err,before_err),
                                after_interface_RMS_65V=force_err,
                                interface_error_change_pct=change(force_err,before_interface),
                                after_free_force_N=force_norm,
                                free_residual_change_pct=change(force_norm,before_f),
                                correction_rms_mm=rms(delta),
                                correction_cosine_to_FEM=cosine(delta,e),
                                changes_prescribed_q=q_changed)
                        records.append(row)
                print("G",job,"done",flush=True)
    if not write:
        print("B9A11W2G CHECK PASS | FEM force control, fixed q, B5 mapping, all candidate methods")
        return
    out=root/"results"/ROOT_OUTPUT/args.tag
    if out.exists(): raise FileExistsError("Output exists: choose a NEW --tag: " + str(out))
    out.mkdir(parents=True)
    csv_save(out/"B9A11W2G_case_methods.csv",records)
    csv_save(out/"B9A11W2G_modal_diagnostics.csv",diagrows)
    csv_save(out/"B9A11W2G_force_singular_values.csv",singular_rows)
    summary={"stage":"B9A11W2-G","fixed_q":True,"data":"reused B9A9 development cases",
      "candidate_law":"B9A10L/K approximate; NOT Abaqus-exact",
      "oracle_only_for_diagnostics":True,"no_model_changes":True,"not_ready_for_coupling":True,
      "settings":{"cases_per_region":args.cases,"modes":args.modes,"cap_rms_mm":args.cap_rms_mm,
                  "fd_mm":args.fd_mm,"ridge":args.ridge},"regions":{}}
    for region,_ in REGIONS:
        summary["regions"][region]={}
        for group in ("material","interface","combined"):
            subset=[r for r in records if r["region"]==region and r["group"]==group]
            if not subset:continue
            summary["regions"][region][group]={}
            for method in METHODS:
                sel=[r for r in subset if r["method"]==method and r["method_available"]]
                summary["regions"][region][group][method]={
                    "n":len(sel),
                    "mean_U_change_pct":float(np.mean([r["displacement_error_change_pct"] for r in sel])) if sel else None,
                    "mean_interface_change_pct":float(np.mean([r["interface_error_change_pct"] for r in sel])) if sel else None,
                    "mean_force_residual_change_pct":float(np.mean([r["free_residual_change_pct"] for r in sel])) if sel else None,
                    "n_worse_U":sum(r["displacement_error_change_pct"]>0 for r in sel),
                    "n_worse_interface":sum(r["interface_error_change_pct"]>0 for r in sel),
                    "n_better_both":sum(r["displacement_error_change_pct"]<0 and r["interface_error_change_pct"]<0 for r in sel)}
    (out/"B9A11W2G_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
    for ax,(region,_) in zip(axes,REGIONS):
        subset=[r for r in records if r["region"]==region and r["method_available"]]
        names=("material","interface","combined")
        xx=np.arange(3)
        width=.19
        for j,method in enumerate(METHODS):
            yy=[]
            for group in names:
                tt=[r["displacement_error_change_pct"] for r in subset if r["group"]==group and r["method"]==method]
                yy.append(np.mean(tt) if tt else np.nan)
            ax.bar(xx+(j-1.5)*width,yy,width,label=method)
        ax.set_xticks(xx,names);ax.axhline(0,color="gray",lw=.8)
        ax.set_title(region);ax.set_ylabel("FEM displacement RMSE change (%) | negative improves")
        ax.legend(fontsize=7)
    fig.suptitle("W2G | LSPG vs Galerkin vs FEM oracle (offline) | same B5 span and cap")
    fig.tight_layout();fig.savefig(out/"B9A11W2G_correction_comparison.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for ax,(region,_) in zip(axes,REGIONS):
        subset=[r for r in records if r["region"]==region and r["method_available"] and r["method"]!="FEM_oracle_OFFLINE"]
        for method in ("W2_LSPG","Galerkin","Symmetric_Galerkin"):
            q=[r for r in subset if r["method"]==method]
            ax.scatter([r["displacement_error_change_pct"] for r in q],
                       [r["interface_error_change_pct"] for r in q],label=method,alpha=.7,s=22)
        ax.axhline(0,color="gray",lw=.8);ax.axvline(0,color="gray",lw=.8)
        ax.set_xlabel("FEM displacement error change (%)")
        ax.set_ylabel("Abaqus interface error change (%)")
        ax.set_title(region);ax.legend(fontsize=8)
    fig.suptitle("W2G | candidate tradeoffs: lower left is better | development only")
    fig.tight_layout();fig.savefig(out/"B9A11W2G_U_interface_tradeoff.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for ax,(region,_) in zip(axes,REGIONS):
        rr=[r for r in diagrows if r["region"]==region]
        for group in ("material","interface","combined"):
            pp=[r for r in rr if r["group"]==group]
            ax.scatter([r["mode_projection_fraction"] for r in pp],
                       [r["modal_gradient_oracle_cosine"] for r in pp],
                       alpha=.8,label=group)
        ax.axhline(0,color="gray",lw=.8)
        ax.set_ylim(-1.05,1.05)
        ax.set_xlabel("Fraction of displacement error within modal span")
        ax.set_ylabel("Modal residual-gradient / oracle cosine")
        ax.set_title(region);ax.legend(fontsize=8)
    fig.suptitle("W2G | basis capacity versus residual-gradient alignment")
    fig.tight_layout();fig.savefig(out/"B9A11W2G_modal_alignment.png",dpi=170);plt.close(fig)
    print("B9A11W2G DONE:",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",required=True,choices=("selftest","check","run"))
    p.add_argument("--project",default=".")
    p.add_argument("--candidate-tag",default="pilot01")
    p.add_argument("--tag",default="pilot01")
    p.add_argument("--cases",type=int,default=4)
    p.add_argument("--modes",type=int,default=6)
    p.add_argument("--cap-rms-mm",type=float,default=5e-6)
    p.add_argument("--fd-mm",type=float,default=1e-6)
    p.add_argument("--ridge",type=float,default=1e-4)
    p.add_argument("--bc-tolerance-mm",type=float,default=2e-4)
    p.add_argument("--q-tolerance-mm",type=float,default=1e-8)
    p.add_argument("--max-reference-force-pct",type=float,default=.5)
    p.add_argument("--max-reference-free-pct",type=float,default=.5)
    args=p.parse_args()
    if args.stage=="selftest": selftest();return
    if not 1<=args.cases<=12 or not 1<=args.modes<=24 or min(args.cap_rms_mm,args.fd_mm,args.ridge,args.bc_tolerance_mm,args.q_tolerance_mm)<=0:
        p.error("Invalid parameters")
    run(args,write=(args.stage=="run"))

if __name__=="__main__":main()
