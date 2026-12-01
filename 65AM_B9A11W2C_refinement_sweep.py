#!/usr/bin/env python3
"""B9A11W2-C | Read-only correction cap/basis sweep, using existing B9A9 FEM.

Intentionally non-production: B9A10L orthotropic C3D8R + fitted hourglass proxy
is NOT an Abaqus-equivalent constitutive force law. Fixed prescribed FEM q.

Reuses original B5, sensitivity-trained B5, 65AM_B9A11W0_weak_form_gate.py,
65AM_B9A11W2_guarded_equilibrium_refinement.py and existing B9A10H exports.
Never modifies checkpoints. FEM U and RF are used ONLY for validation/analysis,
not as ingredients in correction or runtime guard. Previously inspected B9A9
cases are development data, NOT newly blind hold-out cases.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REGIONS = (("inner_left", "L"), ("inner_right", "R"))
MODELS = (("original_B5", "u0"), ("trained_B5", "u1"))
OUTPUT = "65AM_B9A11W2C_trust_region_sweep"


def rms(a):
    arr = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def write_csv(path, rows):
    if not rows:
        raise RuntimeError("Empty CSV: " + str(path))
    with path.open("w", newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def parse_numbers(value, conv, name):
    try:
        xs = [conv(v.strip()) for v in value.split(",")]
    except ValueError as e:
        raise ValueError("Invalid %s list: %s" % (name, value)) from e
    if not xs or len(set(xs)) != len(xs) or any(not np.isfinite(x) or x <= 0 for x in xs):
        raise ValueError("%s must contain unique positive finite values" % name)
    return sorted(xs)


def case_group(i):
    if i < 4:
        return "material"
    if i < 8:
        return "interface"
    return "combined"


def solve_from_cached_jacobian(force, u0, f0, bc, V, J, *, cap, ridge,
                               min_rel_decrease):
    """Match W2 one-step least-squares, with a Jacobian cached across caps/modes."""
    f0 = np.asarray(f0, float)
    scale = max(float(np.linalg.norm(f0[bc])), 1e-10)
    score0 = float(np.linalg.norm(f0[~bc]) / scale)
    A = (J / scale) * cap
    b = -f0[~bc].reshape(-1) / scale
    aug = np.vstack([A, math.sqrt(ridge) * np.eye(len(V))])
    rhs = np.r_[b, np.zeros(len(V))]
    coeffs = np.linalg.lstsq(aug, rhs, rcond=None)[0]
    update = cap * np.einsum("k,kij->ij", coeffs, V)
    magnitude = rms(update)
    if magnitude > cap:
        update *= cap / magnitude
    if np.max(np.abs(update[bc])) > 1e-11:
        raise RuntimeError("Candidate changes hard-prescribed interface")
    for t in (1.0, 0.5, 0.25, 0.125):
        u_trial = u0 + t * update
        f_trial = force(u_trial)
        score = float(np.linalg.norm(f_trial[~bc]) / scale)
        if np.isfinite(score) and score < score0 * (1. - min_rel_decrease):
            actual_rms = rms(u_trial - u0)
            if actual_rms > cap * (1 + 1e-5):
                raise RuntimeError("Trust region exceeded")
            return u_trial, f_trial, {"candidate_accepted": True,
                 "candidate_residual_gain_pct": 100. * (1. - score / score0),
                 "correction_rms_mm": actual_rms, "line_search": t}
    return u0.copy(), f0.copy(), {"candidate_accepted": False,
          "candidate_residual_gain_pct": 0., "correction_rms_mm": 0.,
          "line_search": 0.}


def project_forces(H, a, f, ctx, letter):
    output = []
    labels = []
    for iface in ctx["W0"].FACES[letter]:
        q, scale = H.pca_force(a, f, ctx["anchor"], iface)
        for i, val in enumerate(np.asarray(q, float) / np.asarray(scale, float), 1):
            output.append(float(val)); labels.append((iface, i))
    return np.asarray(output, float), labels


def selftest():
    assert case_group(0) == "material" and case_group(4) == "interface"
    assert case_group(8) == "combined"
    modes = parse_numbers("3,6,8", int, "modes")
    caps = parse_numbers("2.5e-6,5e-6,1e-5", float, "caps")
    assert modes == [3, 6, 8] and abs(caps[0] - 2.5e-6) < 1e-15
    bc = np.zeros(8, bool); bc[[0, 7]] = True
    X = np.linspace(0, 1, 8)
    v1 = X * (1 - X); v2 = v1 * (X - .5)
    vv = np.zeros((2,8,3)); vv[0,:,0] = v1; vv[1,:,0] = v2
    basis = vv / np.sqrt(np.mean(vv[:,~bc,:] ** 2, axis=(1,2)))[:,None,None]
    target = basis[0] * 4e-6 + basis[1] * 2e-6
    def force(u):
        f = (np.asarray(u) - target) * 1e6
        f[0,1], f[7,1] = 20., -20.
        return f
    u0 = np.zeros((8,3)); f0 = force(u0)
    J = np.column_stack([(force(u0+1e-6*v)-force(u0-1e-6*v))[~bc].ravel()/2e-6 for v in basis])
    u1, f1, info = solve_from_cached_jacobian(force, u0, f0, bc, basis, J,
         cap=8e-6,ridge=1e-4,min_rel_decrease=1e-3)
    assert info["candidate_accepted"]
    assert rms(f1[~bc]) < rms(f0[~bc])
    assert rms(u1-u0) <= 8e-6 + 1e-12
    assert np.max(np.abs(u1[bc])) == 0
    # Force an isolated fail-safe rejection, without reference FEM data.
    _, _, no = solve_from_cached_jacobian(force, u0, f0, bc, basis, J,
         cap=1e-8,ridge=1e-4,min_rel_decrease=.99)
    assert not no["candidate_accepted"]
    print("B9A11W2C SELFTEST PASS | cached FD | fixed-q | cap | rejection")


def require_local(root):
    for name in ("65AM_B9A11W0_weak_form_gate.py",
                 "65AM_B9A11W2_guarded_equilibrium_refinement.py"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    W0 = importlib.import_module("65AM_B9A11W0_weak_form_gate")
    W2 = importlib.import_module("65AM_B9A11W2_guarded_equilibrium_refinement")
    return W0, W2


def analyze(args, run):
    root = Path(args.project).expanduser().resolve()
    W0, W2 = require_local(root)
    a = argparse.Namespace(project=str(root), candidate_tag=args.candidate_tag,
         bc_tolerance_mm=args.bc_tolerance_mm)
    ctx = W0.context(root, a)
    ctx["W0"] = W0; ctx["root"] = root
    H = ctx["H"]
    allrows, moderows = [], []
    caps = parse_numbers(args.caps, float, "caps")
    counts = parse_numbers(args.modes, int, "modes")
    if max(counts) > 48: raise ValueError("Maximum B5 modes is 48")
    if not run:
        # Lightweight preflight: one setting only, not the full parameter grid.
        caps = [caps[0]]
        counts = [counts[0]]
    if not 1 <= args.cases <= 12: raise ValueError("--cases must be 1..12")
    if not 0 < args.max_interface_drift < 1: raise ValueError("Invalid drift cutoff")
    with np.load(root / W0.H_PATH, allow_pickle=False) as z:
        for region, letter in REGIONS:
            ds = ctx["data"][region]
            kdtree = ds["cKDTree"](ds["coords"])
            for i in range(args.cases):
                job = "B9A9_%s%02d" % (letter, i+1)
                fem = H.make_case(z, job)
                dist, match = kdtree.query(fem["X"], k=1)
                if max(dist) > 2e-5 or len(set(match)) != len(match):
                    raise RuntimeError("FEM/B5 node mapping failed: "+job)
                bc = H.boundary(fem["X"])
                Uref = np.asarray(fem["U"], float)
                if np.max(abs(ds["lift"][i][match][bc]-Uref[bc])) > args.bc_tolerance_mm:
                    raise RuntimeError("Prescribed interface q mismatch: "+job)
                force = W2.force_model_fem_and_b5(ctx, fem, ds["branch"][i,:3])
                fem_force = force(Uref)
                control = W0.metrics(fem_force, fem["RF"], bc)
                if (control["force_gap_pct"] > args.max_reference_force_pct or
                        control["force_free_gap_pct"] > args.max_reference_free_pct):
                    raise RuntimeError("Failed FEM force-control gate: "+job)
                fem_proj, labels = project_forces(H, fem, fem["RF"], ctx, letter)
                for model, field in MODELS:
                    u0 = np.asarray(ds[field][i][match], float)
                    if np.max(abs(u0[bc]-Uref[bc])) > args.bc_tolerance_mm:
                        raise RuntimeError("B5 known q mismatch: "+job+" "+model)
                    before = force(u0)
                    proj0, _ = project_forces(H, fem, before, ctx, letter)
                    # Cache most expensive evaluations: 2*max(modes) force calls/model/case,
                    # then reuse the same local Jacobian for all caps and sub-bases.
                    V = W2.make_basis(ds["d"]["basis"], match, bc, max(counts))
                    if len(V) < max(counts):
                        raise RuntimeError("Some requested B5 basis modes are zero: "+job)
                    J = W2.numerical_force_jacobian(force, u0, V, bc, args.fd_mm)
                    for count in counts:
                        for cap in caps:
                            trial, f1, meta = solve_from_cached_jacobian(force,u0,before,bc,
                               V[:count],J[:,:count],cap=cap,ridge=args.ridge,
                               min_rel_decrease=args.min_rel_decrease)
                            p1,_=project_forces(H,fem,f1,ctx,letter)
                            interface_drift = rms(p1-proj0)
                            # A potential deployment guard: no FEM U or RF involved.
                            guard = bool(meta["candidate_accepted"] and
                                    meta["candidate_residual_gain_pct"] >= args.min_runtime_gain_pct and
                                    interface_drift <= args.max_interface_drift)
                            gated = trial if guard else u0
                            fg = f1 if guard else before
                            pg = p1 if guard else proj0
                            score0=100*np.linalg.norm(before[~bc])/max(np.linalg.norm(fem["RF"][bc]),1e-12)
                            score1=100*np.linalg.norm(f1[~bc])/max(np.linalg.norm(fem["RF"][bc]),1e-12)
                            scoreg=100*np.linalg.norm(fg[~bc])/max(np.linalg.norm(fem["RF"][bc]),1e-12)
                            ur0=rms(u0-Uref); ur1=rms(trial-Uref); urg=rms(gated-Uref)
                            e0=rms(proj0-fem_proj);e1=rms(p1-fem_proj);eg=rms(pg-fem_proj)
                            fixed_q=float(np.max(abs(trial[bc]-u0[bc])))
                            if fixed_q>args.q_tolerance_mm:
                                raise RuntimeError("Correction changed prescribed q")
                            allrows.append(dict(job=job,region=region,group=case_group(i),model=model,
                                 modes=count,cap_rms_mm=cap,candidate_accepted=meta["candidate_accepted"],
                                 runtime_guard_accept=guard,interface_drift_rms=interface_drift,
                                 residual_gain_pct=meta["candidate_residual_gain_pct"],
                                 correction_rms_mm=meta["correction_rms_mm"],
                                 q_change_max_mm=fixed_q,
                                 free_before_pct=score0,free_candidate_pct=score1,
                                 free_guarded_pct=scoreg,
                                 u_before_rmse_mm=ur0,u_candidate_rmse_mm=ur1,
                                 u_guarded_rmse_mm=urg,
                                 force_before_65V=e0,force_candidate_65V=e1,
                                 force_guarded_65V=eg,
                                 u_candidate_improved=ur1<ur0,
                                 u_guarded_improved=urg<ur0,
                                 force_candidate_improved=e1<e0,
                                 force_guarded_improved=eg<e0))
                            for k,(iface,idx) in enumerate(labels):
                                moderows.append(dict(job=job,region=region,group=case_group(i),
                                  model=model,modes=count,cap_rms_mm=cap,
                                  interface=iface,mode=idx,
                                  before_error=proj0[k]-fem_proj[k],
                                  candidate_error=p1[k]-fem_proj[k],
                                  guarded_error=pg[k]-fem_proj[k],
                                  predicted_force_drift=p1[k]-proj0[k]))
                    print("W2C",job,model,"complete | cached force Jacobian",flush=True)
    if not run:
        print("B9A11W2C CHECK PASS | FEM force controls | q | node mapping | candidate sweep")
        return
    out=root/"results"/OUTPUT/args.tag
    if out.exists():
        raise FileExistsError("Results already exist: use a new --tag: "+str(out))
    out.mkdir(parents=True)
    write_csv(out/"B9A11W2C_case_sweep.csv",allrows)
    write_csv(out/"B9A11W2C_interface_mode_sweep.csv",moderows)
    groups=defaultdict(list)
    for row in allrows:
        groups[(row["region"],row["model"],row["group"],row["modes"],row["cap_rms_mm"])].append(row)
    summary=[]
    for (region,model,group,mode,cap),rows in sorted(groups.items()):
        summary.append(dict(region=region,model=model,group=group,modes=mode,cap_rms_mm=cap,
           n=len(rows),n_candidate_accepted=sum(x["candidate_accepted"] for x in rows),
           n_guarded_accepted=sum(x["runtime_guard_accept"] for x in rows),
           candidate_u_improved=sum(x["u_candidate_improved"] for x in rows),
           guarded_u_improved=sum(x["u_guarded_improved"] for x in rows),
           candidate_force_improved=sum(x["force_candidate_improved"] for x in rows),
           guarded_force_improved=sum(x["force_guarded_improved"] for x in rows),
           mean_residual_gain_pct=float(np.mean([r["residual_gain_pct"] for r in rows])),
           mean_u_before_mm=float(np.mean([r["u_before_rmse_mm"] for r in rows])),
           mean_u_candidate_mm=float(np.mean([r["u_candidate_rmse_mm"] for r in rows])),
           mean_u_guarded_mm=float(np.mean([r["u_guarded_rmse_mm"] for r in rows])),
           mean_force_before_65V=float(np.mean([r["force_before_65V"] for r in rows])),
           mean_force_candidate_65V=float(np.mean([r["force_candidate_65V"] for r in rows])),
           mean_force_guarded_65V=float(np.mean([r["force_guarded_65V"] for r in rows]))))
    write_csv(out/"B9A11W2C_summary_table.csv",summary)
    write_json(out/"B9A11W2C_summary.json",dict(stage="B9A11W2-C",scope="Development diagnostic only; previously inspected B9A9 cases",
       force_law="Approximate B9A10L/K; NOT exact Abaqus",n_cases_per_region=args.cases,
       settings=dict(caps=caps,modes=counts,fd_mm=args.fd_mm,ridge=args.ridge,
          max_interface_drift=args.max_interface_drift,
          min_runtime_gain_pct=args.min_runtime_gain_pct),
       candidate_optimizes_without_FEM_truth=True,
       runtime_guard_uses_FEM_truth=False,
       all_fem_references_passed_screen=True,
       no_b5_checkpoints_modified=True,
       no_full_coupling_or_inverse_claim=True,
       files=["B9A11W2C_case_sweep.csv","B9A11W2C_summary_table.csv","B9A11W2C_interface_mode_sweep.csv"]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Right-side material cases: the critical failure from W2 full 24-case test.
    fig,ax=plt.subplots(figsize=(9,4.8))
    sub=[x for x in summary if x["region"]=="inner_right" and
         x["group"]=="material" and x["model"]=="original_B5"]
    if sub:
        xs=np.arange(len(sub))
        vals=[100*(x["mean_u_candidate_mm"] / x["mean_u_before_mm"]-1) for x in sub]
        labels=["%d / %.1g"%(x["modes"],x["cap_rms_mm"]) for x in sub]
        ax.bar(xs,vals)
        ax.axhline(0,linewidth=1)
        ax.set_xticks(xs,labels,rotation=45,ha='right')
        ax.set_ylabel("Right material: FEM U RMSE change (%) | negative is better")
        ax.set_xlabel("B5 modes / correction cap (mm)")
        ax.set_title("B9A11W2C: right-side material failure diagnostic")
        fig.tight_layout();fig.savefig(out/"B9A11W2C_right_material_tradeoff.png",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5.5))
    for region in ("inner_left","inner_right"):
        filt=[r for r in allrows if r["region"]==region and r["model"]=="original_B5"]
        xs=[100*(r["u_candidate_rmse_mm"]/r["u_before_rmse_mm"]-1) for r in filt]
        ys=[100*(r["force_candidate_65V"]/max(r["force_before_65V"],1e-12)-1) for r in filt]
        ax.scatter(xs,ys,label=region,alpha=.4,s=16)
    ax.axvline(0,linewidth=1);ax.axhline(0,linewidth=1)
    ax.set_xlabel("Change in FEM displacement RMSE (%)")
    ax.set_ylabel("Change in true generalized-force error (%)")
    ax.set_title("B9A11W2C: correction tradeoffs (lower-left is better)")
    ax.legend();fig.tight_layout();fig.savefig(out/"B9A11W2C_U_force_tradeoff.png",dpi=180);plt.close(fig)
    print("B9A11W2C DONE",out,"|",len(allrows),"candidate evaluations")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,choices=["selftest","check","run"])
    parser.add_argument("--project",default=".")
    parser.add_argument("--candidate-tag",default="pilot01")
    parser.add_argument("--tag",default="pilot_grid01")
    parser.add_argument("--cases",type=int,default=2)
    parser.add_argument("--caps",default="2.5e-6,5e-6,1e-5")
    parser.add_argument("--modes",default="3,6,8")
    parser.add_argument("--fd-mm",type=float,default=1e-6)
    parser.add_argument("--ridge",type=float,default=1e-4)
    parser.add_argument("--min-rel-decrease",type=float,default=1e-3)
    parser.add_argument("--max-interface-drift",type=float,default=.03,
                        help="max RMS change in normalized predicted interface PCA force")
    parser.add_argument("--min-runtime-gain-pct",type=float,default=2.,
                        help="min percent candidate free-force reduction for deployment-style guard")
    parser.add_argument("--max-reference-force-pct",type=float,default=.5)
    parser.add_argument("--max-reference-free-pct",type=float,default=.5)
    parser.add_argument("--bc-tolerance-mm",type=float,default=2e-4)
    parser.add_argument("--q-tolerance-mm",type=float,default=1e-8)
    args=parser.parse_args()
    if args.stage=="selftest":
        selftest();return
    if min(args.fd_mm,args.ridge,args.min_rel_decrease,args.q_tolerance_mm)<=0:
        parser.error("Finite-difference, ridge and tolerances must be positive")
    analyze(args,run=args.stage=="run")

if __name__=="__main__":
    main()
