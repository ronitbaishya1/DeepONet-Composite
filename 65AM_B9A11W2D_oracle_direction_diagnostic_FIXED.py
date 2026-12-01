#!/usr/bin/env python3
"""B9A11W2-D | Diagnostic-only B5 correction direction vs FEM oracle.

This script imports the existing W0/W2/W2C Mac programs from the project root.
It preserves known FEM q, checks converged-FEM force controls, and compares:
  (1) an APPROXIMATE-force-law correction, no FEM truth used to compute it;
  (2) a constrained oracle correction in the IDENTICAL B5 modal span, using
      FEM displacement ONLY for off-line analysis, never as runtime input.

The fitted B9A10K hourglass + B9A10L force law is not Abaqus-equivalent.
Previously inspected B9A9 cases are diagnostic/development data, not blind tests.
This is NOT a deployable correction or full FE-NO coupling solver.
"""
from __future__ import annotations
import argparse
import csv
import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REGIONS = (("inner_left", "L"), ("inner_right", "R"))
MODELS = (("original_B5", "u0"), ("trained_B5", "u1"))
OUTDIR = "65AM_B9A11W2D_direction_oracle"


def rms(x):
    a = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(a*a)))


def cosine(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    den = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a, b)/den) if den > 1e-20 else 0.0


def write_csv(path, records):
    if not records:
        raise RuntimeError("No records to write: "+str(path))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def parse_numbers(arg, converter, name):
    try:
        values = [converter(x.strip()) for x in arg.split(",")]
    except ValueError as exc:
        raise ValueError("Invalid "+name+": "+arg) from exc
    if (not values or len(values)!=len(set(values)) or
        any((not np.isfinite(x)) or x<=0 for x in values)):
        raise ValueError(name+" must be unique positive finite values")
    return sorted(values)


def modal_oracle(e, V, fixed, cap):
    """Exactly minimize ||e - delta||_2 over delta in span(V), RMS(delta)<=cap.

    SVD produces an orthonormal displacement-space basis, accounting for
    correlated/nonorthogonal B5 modes. The cap is RMS over all nodes/components.
    This uses the true FEM error e and MUST NOT be used as a deployable solver.
    """
    e = np.asarray(e, float); V = np.asarray(V, float)
    if e.ndim!=2 or e.shape[1]!=3 or V.ndim!=3 or V.shape[1:]!=e.shape:
        raise ValueError("Oracle dimension mismatch")
    if np.max(np.abs(V[:,fixed,:])) > 1e-9:
        raise RuntimeError("Oracle basis changes prescribed interface q")
    A = V[:,~fixed,:].reshape(len(V), -1).T  # 3*Nfree x modes
    U,s,_ = np.linalg.svd(A, full_matrices=False)
    tol = max(A.shape)*np.finfo(float).eps*max(float(s[0]),1.)
    rank = int(np.sum(s > tol))
    if rank < 1:
        raise RuntimeError("Degenerate correction basis")
    Q = U[:,:rank]
    projected = Q @ (Q.T @ e[~fixed,:].reshape(-1))
    unconstrained = np.zeros_like(e)
    unconstrained[~fixed,:] = projected.reshape(-1,3)
    size = rms(unconstrained)
    fraction = min(1., cap / size) if size > 1e-20 else 0.
    delta = unconstrained * fraction
    if rms(delta)>cap*(1+1e-10) or np.any(delta[fixed]!=0):
        raise RuntimeError("Oracle violated correction cap or fixed q")
    return delta, dict(oracle_span_rank=rank, oracle_unconstrained_rms_mm=size,
                       oracle_projection_fraction_free=float(np.linalg.norm(projected) /
                                  max(np.linalg.norm(e[~fixed]), 1e-30)),
                       oracle_cap_scale=fraction)


def error_change_percent(u_ref, u_before, correction):
    """Signed percent change in RMS error. Negative = improvement."""
    before = rms(u_before-u_ref)
    after = rms(u_before+correction-u_ref)
    if before < 1e-20:
        return 0.0
    return 100.*(after/before - 1.)


def directional_oracle_scale(error, update):
    """FEM-truth diagnostic: best scale between 0 and 1 of *given* correction."""
    den = float(np.sum(update*update))
    if den < 1e-30:
        return 0.
    return float(np.clip(float(np.sum(error*update))/den,0.,1.))


def selftest():
    fixed = np.zeros(12,bool); fixed[[0,11]]=True
    V = np.zeros((3,12,3)); x=np.linspace(0,1,12)
    V[0,:,0]=x*(1-x)
    V[1,:,0]=x*(1-x)*(x-.5)
    V[2,:,1]=x*(1-x)
    V[:,:,0][:,fixed]=0.;V[:,:,1][:,fixed]=0.
    e = 4.e-6*V[0] - 2.e-6*V[1] + 1.0e-5*V[2]
    u=np.zeros_like(e);ref=e.copy()
    delta,diag=modal_oracle(e,V,fixed,cap=2e-6)
    assert diag["oracle_span_rank"]==3
    assert rms(delta)<=2e-6*(1+1e-12)
    assert error_change_percent(ref,u,delta)<0
    assert cosine(e,delta)>.99999
    large, _ = modal_oracle(e,V,fixed,cap=1e-3)
    assert rms(e-large)<1e-15
    wrong=-delta
    assert cosine(e,wrong)<0 and error_change_percent(ref,u,wrong)>0
    assert directional_oracle_scale(e,wrong)==0.
    assert directional_oracle_scale(e,large)==1.
    # A basis lacking the z (second component) cannot recover that error.
    lacking,info=modal_oracle(e,V[:2],fixed,cap=1e-3)
    assert info["oracle_span_rank"]==2
    assert rms(e-lacking)>0
    print("B9A11W2D SELFTEST PASS | constrained oracle | direction | rank | fixed q")


def load_dependencies(root):
    for name in ("65AM_B9A11W0_weak_form_gate.py",
                 "65AM_B9A11W2_guarded_equilibrium_refinement.py",
                 "65AM_B9A11W2C_refinement_sweep.py"):
        if not (root/name).is_file():
            raise FileNotFoundError("Missing required Mac script: "+str(root/name))
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    return tuple(importlib.import_module(name) for name in
            ("65AM_B9A11W0_weak_form_gate", "65AM_B9A11W2_guarded_equilibrium_refinement",
             "65AM_B9A11W2C_refinement_sweep"))


def analyze(args, write):
    root=Path(args.project).expanduser().resolve()
    W0,W2,C=load_dependencies(root)
    modes=parse_numbers(args.modes,int,"modes")
    caps=parse_numbers(args.caps,float,"caps")
    if max(modes)>48: raise ValueError("Maximum B5 basis modes: 48")
    if args.cases<1 or args.cases>12: raise ValueError("--cases must be 1..12")
    if args.subset not in ("all","material","interface","combined"):
        raise ValueError("Invalid subset")
    if not 0<args.max_interface_drift<1:
        raise ValueError("Invalid predicted-interface drift limit")
    if args.stage=="check":
        modes=modes[:1];caps=caps[:1]
    ctx=W0.context(root,argparse.Namespace(project=str(root),
                   candidate_tag=args.candidate_tag,bc_tolerance_mm=args.bc_tolerance_mm))
    ctx.update({"root":root,"W0":W0})
    H=ctx["H"]
    case_rows=[]; mode_rows=[]
    # Reuse the source B9A10H export + checksum screening performed by W0.context.
    with np.load(root/W0.H_PATH,allow_pickle=False) as z:
        for region,letter in REGIONS:
            d=ctx["data"][region]
            tree=d["cKDTree"](d["coords"])
            for i in range(args.cases):
                group=C.case_group(i)
                if args.subset != "all" and args.subset != group:
                    continue
                job=f"B9A9_{letter}{i+1:02d}"
                a=H.make_case(z,job)
                distances,mapping=tree.query(a["X"],k=1)
                if np.max(distances)>2e-5 or len(np.unique(mapping))!=len(mapping):
                    raise RuntimeError("B5/FEM node map mismatch: "+job)
                fixed=H.boundary(a["X"])
                uref=np.asarray(a["U"],float)
                if np.max(abs(d["lift"][i][mapping][fixed]-uref[fixed]))>args.bc_tolerance_mm:
                    raise RuntimeError("Known FEM interface q mismatch: "+job)
                force=W2.force_model_fem_and_b5(ctx,a,d["branch"][i,:3])
                control=W0.metrics(force(uref),a["RF"],fixed)
                if (control["force_gap_pct"]>args.max_reference_force_pct or
                    control["force_free_gap_pct"]>args.max_reference_free_pct):
                    raise RuntimeError("Reference FEM force-law screen failed: "+job)
                fem_pca,labels=C.project_forces(H,a,a["RF"],ctx,letter)
                for name,field in MODELS:
                    ubefore=np.asarray(d[field][i][mapping],float)
                    if np.max(abs(ubefore[fixed]-uref[fixed]))>args.bc_tolerance_mm:
                        raise RuntimeError("B5 q does not match FEM: "+job+" "+name)
                    e=uref-ubefore
                    V=W2.make_basis(d["d"]["basis"],mapping,fixed,max(modes))
                    if len(V)<max(modes):
                        raise RuntimeError("Insufficient nonzero modes: "+job)
                    fbefore=force(ubefore)
                    before_pca,_=C.project_forces(H,a,fbefore,ctx,letter)
                    J=W2.numerical_force_jacobian(force,ubefore,V,fixed,args.fd_mm)
                    for imode in range(len(V)):
                        mode_rows.append(dict(job=job,region=region,group=group,
                            model=name,basis_index=imode+1,
                            mode_cosine_with_true_error=cosine(V[imode],e),
                            mode_norm_rms_mm=rms(V[imode]),
                            basis_max_fixed_q_mm=float(np.max(np.abs(V[imode][fixed])))))
                    for nmode in modes:
                        Vm=V[:nmode]
                        for cap in caps:
                            trial,ftrial,meta=C.solve_from_cached_jacobian(
                                force,ubefore,fbefore,fixed,Vm,J[:,:nmode],
                                cap=cap,ridge=args.ridge,
                                min_rel_decrease=args.min_rel_decrease)
                            delta=trial-ubefore
                            oracle_delta,ori=modal_oracle(e,Vm,fixed,cap)
                            # Runtime guard: prediction only, FEM truth NOT used.
                            p_trial,_=C.project_forces(H,a,ftrial,ctx,letter)
                            drift=rms(p_trial-before_pca)
                            runtime_accept=bool(meta["candidate_accepted"] and
                              meta["candidate_residual_gain_pct"]>=args.min_runtime_gain_pct and
                              drift<=args.max_interface_drift)
                            ag=directional_oracle_scale(e,delta)
                            diag_direction=cosine(e,delta)
                            dUraw=error_change_percent(uref,ubefore,delta)
                            dUoracle=error_change_percent(uref,ubefore,oracle_delta)
                            dUbestline=error_change_percent(uref,ubefore,ag*delta)
                            err0=rms(before_pca-fem_pca)
                            err1=rms(p_trial-fem_pca)
                            f0=np.linalg.norm(fbefore[~fixed]);
                            f1=np.linalg.norm(ftrial[~fixed]);
                            pca_gain=100.*(err1/err0-1.) if err0>1e-30 else 0.
                            # Oracle has NO runtime access: only report displacement geometry,
                            # never use it for candidate acceptance.
                            if np.max(abs(delta[fixed]))>args.q_tolerance_mm:
                                raise RuntimeError("Physics correction changed q: "+job)
                            record=dict(job=job,region=region,group=group,model=name,
                                modes=nmode,cap_rms_mm=cap,candidate_accepted=bool(meta["candidate_accepted"]),
                                runtime_guard_accept=runtime_accept,
                                predicted_interface_drift_rms=drift,
                                residual_gain_pct=meta["candidate_residual_gain_pct"],
                                candidate_correction_rms_mm=rms(delta),
                                direction_cosine=diag_direction,
                                direction_best_scale_oracle=ag,
                                direction_best_change_pct=dUbestline,
                                candidate_displacement_change_pct=dUraw,
                                guarded_displacement_change_pct=dUraw if runtime_accept else 0.,
                                oracle_displacement_change_pct=dUoracle,
                                oracle_span_rank=ori["oracle_span_rank"],
                                oracle_projection_fraction_free=ori["oracle_projection_fraction_free"],
                                oracle_cap_scale=ori["oracle_cap_scale"],
                                oracle_unconstrained_rms_mm=ori["oracle_unconstrained_rms_mm"],
                                free_residual_change_pct=100.*(f1/f0-1.) if f0>1e-30 else 0.,
                                candidate_interface_truth_change_pct=pca_gain,
                                baseline_displacement_rmse_mm=rms(e),
                                candidate_displacement_rmse_mm=rms(trial-uref),
                                oracle_displacement_rmse_mm=rms(ubefore+oracle_delta-uref),
                                baseline_interface_truth_rms=err0,
                                candidate_interface_truth_rms=err1,
                                q_change_max_mm=float(np.max(abs(delta[fixed]))),
                                oracle_available_only_offline=True)
                            case_rows.append(record)
                print("W2D",job,"complete | candidate vs modal oracle",flush=True)
    if not case_rows:
        raise RuntimeError("No cases matched --cases/--subset; for interface/combined use --cases 8/12")
    if not write:
        print("B9A11W2D CHECK PASS | FEM controls | q | modal oracle | candidate")
        return
    dest=root/"results"/OUTDIR/args.tag
    if dest.exists():
        raise FileExistsError("Refusing to overwrite results; use another --tag: "+str(dest))
    dest.mkdir(parents=True)
    write_csv(dest/"B9A11W2D_case_direction_oracle.csv",case_rows)
    write_csv(dest/"B9A11W2D_mode_alignment.csv",mode_rows)
    pooled=defaultdict(list)
    for r in case_rows:
        pooled[(r["region"],r["group"],r["model"],r["modes"],r["cap_rms_mm"])].append(r)
    aggregate=[]
    for key, rr in sorted(pooled.items()):
        def avg(k):return float(np.mean([r[k] for r in rr]))
        g=dict(region=key[0],group=key[1],model=key[2],modes=key[3],cap_rms_mm=key[4],n=len(rr),
            mean_raw_U_change_pct=avg("candidate_displacement_change_pct"),
            mean_guarded_U_change_pct=avg("guarded_displacement_change_pct"),
            mean_oracle_U_change_pct=avg("oracle_displacement_change_pct"),
            mean_direction_cosine=avg("direction_cosine"),
            n_candidate_harms_U=sum(r["candidate_displacement_change_pct"]>1e-9 for r in rr),
            n_oracle_helps_U=sum(r["oracle_displacement_change_pct"]<-1e-9 for r in rr),
            n_negative_direction=sum(r["direction_cosine"]<-1e-9 for r in rr),
            n_runtime_accept=sum(r["runtime_guard_accept"] for r in rr),
            n_guard_accept_harms_U=sum(r["runtime_guard_accept"] and
                  r["candidate_displacement_change_pct"]>1e-9 for r in rr),
            n_overshoot_like=sum(r["direction_cosine"]>1e-9 and
                  r["candidate_displacement_change_pct"]>1e-9 for r in rr),
            mean_candidate_interface_truth_change_pct=avg("candidate_interface_truth_change_pct"))
        aggregate.append(g)
    write_csv(dest/"B9A11W2D_group_diagnostics.csv",aggregate)
    settings=dict(cases_per_region=args.cases,subset=args.subset,
       modes=modes,caps_mm=caps,fd_mm=args.fd_mm,ridge=args.ridge,
       max_interface_drift=args.max_interface_drift,
       min_runtime_gain_pct=args.min_runtime_gain_pct)
    s=dict(stage="B9A11W2-D",scope="PREVIOUSLY INSPECTED fixed-q FEM development data",
       only_diagnostic_use_of_FEM_truth=True,
       oracle_must_not_be_used_at_inference=True,
       candidate_force_law="B9A10L/K approximate, NOT Abaqus validated",
       production_ready=False,full_coupling_ready=False,
       no_checkpoint_changes=True,settings=settings,
       n_rows=len(case_rows),n_mode_rows=len(mode_rows),
       n_negative_candidate_cosines=sum(r["direction_cosine"]<0 for r in case_rows),
       n_candidate_harms_U=sum(r["candidate_displacement_change_pct"]>0 for r in case_rows),
       n_oracle_helps_U=sum(r["oracle_displacement_change_pct"]<0 for r in case_rows),
       n_candidate_harms_despite_oracle=sum(
          r["candidate_displacement_change_pct"]>0 and
          r["oracle_displacement_change_pct"]<-1e-9 for r in case_rows),
       n_runtime_guard_accept_harms_U=sum(r["runtime_guard_accept"] and
                     r["candidate_displacement_change_pct"]>0 for r in case_rows))
    write_json(dest/"B9A11W2D_summary.json",s)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 1: capability of identical modal basis vs actual approximate-physics correction.
    fig,axs=plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True)
    for ax,(reg,_) in zip(axs,REGIONS):
        subset=[r for r in case_rows if r["region"]==reg]
        for label in ("material","interface","combined"):
            sub=[r for r in subset if r["group"]==label]
            if sub:
                ax.scatter([r["oracle_displacement_change_pct"] for r in sub],
                           [r["candidate_displacement_change_pct"] for r in sub],
                           label=label,alpha=.67,s=27)
        ax.axhline(0,color="gray",lw=.8)
        ax.set_title(reg)
        ax.set_xlabel("Constrained FEM oracle U error change (%)")
        ax.set_ylabel("Approximate-physics U error change (%)")
        ax.legend()
    fig.suptitle("B9A11W2D | same B5 span/cap | FEM oracle is OFFLINE ONLY")
    fig.tight_layout();fig.savefig(dest/"B9A11W2D_oracle_vs_physics.png",dpi=165);plt.close(fig)
    # 2: forensic right-region material comparison at the central correction cap.
    target_cap=min(caps,key=lambda cap:abs(cap-5e-6))
    fig,ax=plt.subplots(figsize=(10,5))
    keys=sorted(set(r["modes"] for r in case_rows))
    offset=np.arange(len(keys)); width=.22
    rr=[r for r in case_rows if r["region"]=="inner_right" and
        r["group"]=="material" and r["cap_rms_mm"]==target_cap]
    for k,(metric,label) in enumerate((("candidate_displacement_change_pct","Physics raw"),
                         ("guarded_displacement_change_pct","Runtime guard"),
                         ("oracle_displacement_change_pct","FEM modal oracle"))):
        values=[np.mean([r[metric] for r in rr if r["modes"]==m]) for m in keys]
        if not values or any(not np.isfinite(x) for x in values):
            continue
        ax.bar(offset+(k-1)*width,values,width,label=label)
    ax.set_xticks(offset,[str(x) for x in keys])
    ax.set_xlabel("B5 mode count")
    ax.set_ylabel("FEM displacement RMSE change (%) | negative is better")
    ax.set_title("Right material cases | cap %.2g mm | original + trained B5"%target_cap)
    ax.axhline(0,color="gray",lw=.8);ax.legend()
    fig.tight_layout();fig.savefig(dest/"B9A11W2D_right_material_oracle_gap.png",dpi=165);plt.close(fig)
    # 3: correction direction cosines in three experiment groups for six-mode candidate.
    target_nmode=min(keys,key=lambda n:abs(n-6))
    fig,ax=plt.subplots(figsize=(10,5))
    cats=[("inner_left","material"),("inner_left","interface"),("inner_left","combined"),
          ("inner_right","material"),("inner_right","interface"),("inner_right","combined")]
    for i,(reg,group) in enumerate(cats):
        ys=[r["direction_cosine"] for r in case_rows if r["region"]==reg and
            r["group"]==group and r["modes"]==target_nmode and r["cap_rms_mm"]==target_cap]
        if ys:
            ax.scatter(np.full(len(ys),i),ys,alpha=.7,s=25)
            ax.plot([i-.18,i+.18],[np.median(ys)]*2,color="black",lw=2)
    ax.set_xticks(np.arange(len(cats)),[reg.split("_")[-1]+" "+group for reg,group in cats],rotation=20)
    ax.axhline(0,color="gray",lw=.9)
    ax.set_ylim(-1.05,1.05)
    ax.set_ylabel("Cosine(true FEM error, physics correction)")
    ax.set_title("Diagnostic direction alignment | black bars = median")
    fig.tight_layout();fig.savefig(dest/"B9A11W2D_correction_direction.png",dpi=165);plt.close(fig)
    print("B9A11W2D DONE",dest,flush=True)
    print("RAW HARM",s["n_candidate_harms_U"],"ORACLE HELP",s["n_oracle_helps_U"],
          "HARM DESPITE ORACLE",s["n_candidate_harms_despite_oracle"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",required=True,choices=("selftest","check","run"))
    p.add_argument("--project",default=".")
    p.add_argument("--candidate-tag",default="pilot01")
    p.add_argument("--tag",default="material01")
    p.add_argument("--cases",type=int,default=4)
    p.add_argument("--subset",choices=("all","material","interface","combined"),default="material")
    p.add_argument("--modes",default="3,6,8")
    p.add_argument("--caps",default="2.5e-6,5e-6,1e-5")
    p.add_argument("--fd-mm",type=float,default=1e-6)
    p.add_argument("--ridge",type=float,default=1e-4)
    p.add_argument("--min-rel-decrease",type=float,default=1e-3)
    p.add_argument("--min-runtime-gain-pct",type=float,default=2.0)
    p.add_argument("--max-interface-drift",type=float,default=.03)
    p.add_argument("--max-reference-force-pct",type=float,default=.5)
    p.add_argument("--max-reference-free-pct",type=float,default=.5)
    p.add_argument("--bc-tolerance-mm",type=float,default=2e-4)
    p.add_argument("--q-tolerance-mm",type=float,default=1e-8)
    args=p.parse_args()
    if args.stage=="selftest": selftest();return
    for field in ("fd_mm","ridge","min_rel_decrease","max_reference_force_pct",
                  "max_reference_free_pct","q_tolerance_mm","bc_tolerance_mm"):
        if getattr(args,field)<=0: p.error(field+" must be positive")
    analyze(args,write=args.stage=="run")


if __name__=="__main__":main()
