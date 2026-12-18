#!/usr/bin/env python3
"""EC04A2B1: deterministic material-weighted interface residual metric.

Keeps the EC04A2 geometric P1 metric exact. Adds a constitutive weighting
obtained from the existing K11 aligned plane-stress tensor. This is an
interface-tangential residual metric, NOT a learned Hodge star and NOT a
validated DeepONet-FE solver.
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, solve

import EC04A2_interface_enrichment as A2

PROJECT = Path(__file__).resolve().parents[1]
FILTER_LENGTH_MM = 0.08
E_REF_MPA = None  # computed from the existing constitutive tensor


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def find_a1_archive(project: Path):
    results = project / "Results"
    candidates = []
    if not results.exists():
        return None
    for path in results.rglob("*.zip"):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "EC04A1_summary.json" not in names:
                    continue
                summary = json.loads(zf.read("EC04A1_summary.json"))
                if summary.get("study") == "standard" and summary.get("EC04A1_numerical_pass") is True:
                    candidates.append(path)
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def interface_constitutive_matrix(C_voigt, tangent):
    """Project plane-stress elasticity onto tangential displacement gradients.

    Voigt order is [eps_xx, eps_yy, gamma_xy], matching the Q4 B-matrix in
    EC04A1. For q = du/ds, eps_eng = B_t q, with
      B_t = [[t_x, 0], [0, t_y], [t_y, t_x]].
    The resulting 2x2 matrix is B_t.T C B_t.
    """
    tx, ty = np.asarray(tangent, dtype=float)
    B_t = np.array([[tx, 0.0], [0.0, ty], [ty, tx]], dtype=float)
    A_edge = B_t.T @ C_voigt @ B_t
    A_edge = 0.5 * (A_edge + A_edge.T)
    return B_t, A_edge


def constitutive_edge_operator(s, C_voigt, E_ref):
    """Return exact-topology, geometry-weighted, material-projected H_C.

    B0 is the exact incidence matrix. The geometric 1/h_e weights are
    retained; only the 2x2 constitutive weight on each edge is added.
    """
    s = np.asarray(s, dtype=float)
    h = np.diff(s)
    require(np.all(h > 0), "Interface coordinates must be strictly increasing")
    tangent = np.array([0.0, 1.0])  # EC04A2 interface is the vertical x=1 trace.
    B_t, A_edge = interface_constitutive_matrix(C_voigt, tangent)
    eig_A = np.linalg.eigvalsh(A_edge)
    require(float(eig_A.min()) > 0.0, "Projected constitutive edge matrix is not SPD")

    B0 = A2.A.inc(len(s))
    Bv = np.kron(B0, np.eye(2))
    edge_blocks = [A_edge / (E_ref * he) for he in h]
    W = block_diag(*edge_blocks)
    H_C = Bv.T @ W @ Bv
    H_C = 0.5 * (H_C + H_C.T)
    return H_C, A_edge, B_t, eig_A


def constitutive_basis(m, rank, g, G_metric):
    """Residual-driven enrichment using the material-weighted SPD metric."""
    Z = m["Z"].copy()
    solves = 0
    fallbacks = 0
    while Z.shape[1] < rank:
        v = A2.reduced(m["K"], g, Z)
        solves += 1
        residual = m["K"] @ v + g
        v_new = solve(G_metric, -residual, assume_a="pos")
        Z_new, accepted = A2.add(Z, v_new, m["M"])
        if (not accepted) or A2.norm(residual) < 1e-12 * max(A2.norm(g), 1e-30):
            Z_new = A2.extend(Z, m["E1"], m["M"], Z.shape[1] + 1)
            fallbacks += 1
        Z = Z_new
    return Z, solves, fallbacks


def numerical_gate(d):
    return bool(
        d["projected_weak_relative"] < 1e-8
        and d["orthogonality_error"] < 1e-8
        and d["constant_affine_span_error"] < 1e-8
        and d["interior_equilibrium_N"] < 1e-7
        and d["net_force_imbalance_N"] < 1e-7
        and d["net_moment_imbalance_Nmm"] < 1e-7
        and d["work_imbalance_Nmm"] < 1e-9
        and d["energy_above_full_Nmm"] >= -1e-10
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path, default=None,
                        help="Optional EC04A1 standard results ZIP; auto-discovered under Results/ if omitted.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--study", choices=["check", "pilot"], default="check")
    args = parser.parse_args()

    previous = args.previous or find_a1_archive(PROJECT)
    require(previous is not None and previous.exists(),
            "Could not find an accepted EC04A1 standard ZIP under Results/. Pass --previous with its exact path.")
    previous = previous.resolve()
    out = (args.out or (PROJECT / "Results" / f"EC04A2B1_material_operator_{args.study}")).resolve()
    require(not out.exists() or not any(out.iterdir()), f"Protected nonempty output directory: {out}")
    (out / "plots").mkdir(parents=True, exist_ok=True)
    (out / "interfaces").mkdir(parents=True, exist_ok=True)

    # Reuse the exact accepted EC04A1 source lock, just as EC04A2 does.
    src = A2.B.Source(str(previous))
    a1_summary = src.json("EC04A1_summary.json")
    a1_lock = src.json("source_hashes.json")
    require(a1_summary.get("study") == "standard" and a1_summary.get("EC04A1_numerical_pass") is True,
            "Need an accepted EC04A1 standard archive")
    require(a1_lock["script"] == A2.B.sha(Path(A2.A.__file__).read_bytes()),
            "EC04A1 source hash mismatch")
    require(a1_lock["mechanical"] == A2.B.sha(Path(A2.F.__file__).read_bytes()),
            "Mechanical source hash mismatch")

    # Use the existing K11 aligned plane-stress constitutive tensor. Do not
    # train or replace the geometric Hodge matrices in this stage.
    C_voigt = np.asarray(A2.F.C, dtype=float)
    require(C_voigt.shape == (3, 3), "Expected 2D plane-stress 3x3 constitutive matrix")
    require(np.max(np.abs(C_voigt - C_voigt.T)) < 1e-9, "Constitutive matrix is not symmetric")
    eig_C = np.linalg.eigvalsh(C_voigt)
    require(float(eig_C.min()) > 0.0, "Constitutive matrix is not positive definite")
    E_ref = float(np.linalg.norm(C_voigt, 2))
    require(E_ref > 0.0, "Invalid constitutive normalization")

    material = dict(
        name="K11_aligned_plane_stress",
        source_module=getattr(A2.F, "__name__", "unknown"),
        E1_MPa=float(getattr(A2.F, "E1", np.nan)),
        E3_MPa=float(getattr(A2.F, "E3", np.nan)),
        NU13=float(getattr(A2.F, "NU13", np.nan)),
        G13_MPa=float(getattr(A2.F, "G13", np.nan)),
        C_voigt_MPa=C_voigt.tolist(),
        C_min_eigenvalue_MPa=float(eig_C.min()),
        E_ref_MPa=E_ref,
        interface_tangent_global=[0.0, 1.0],
        status="existing numerical K11 plane-stress material; not a new calibration",
    )

    if args.study == "check":
        pairs = [(12, 23, True)]
        loads = ["localized"]
        ranks = [6]
    else:
        pairs = [(12, 23, False), (12, 23, True), (23, 12, True)]
        loads = ["smooth", "localized"]
        ranks = [6, 10]

    methods = ["adaptive_cochain", "adaptive_lumped_filter", "adaptive_schur_diag", "adaptive_constitutive"]
    reference_levels = (128, 64)  # same provisional fine reference as EC04A2; not certified convergence.
    fine = A2.reference(reference_levels[0], reference_levels[1], loads)
    for ref in fine.values():
        ref["traction_left"] = solve(ref["M"], ref["fl"], assume_a="pos")

    rows = []
    audits = []
    for ns, nt, graded in pairs:
        s = A2.A.grid(ns, graded)
        t = A2.A.grid(nt, graded)
        model = A2.model(A2.A.build(s, True, ns), A2.A.build(t, False, nt))
        H_C, A_edge, B_t, eig_A = constitutive_edge_operator(s, C_voigt, E_ref)
        G_C = model["M"] + FILTER_LENGTH_MM**2 * H_C
        G_C = 0.5 * (G_C + G_C.T)
        eig_G = np.linalg.eigvalsh(G_C)
        require(float(eig_G.min()) > 0.0, "Material-weighted residual metric is not SPD")
        audits.append(dict(
            mesh=f"S{ns}_T{nt}_G{int(graded)}",
            source_nodes=len(s), target_nodes=len(t), graded=bool(graded),
            min_edge_mm=float(np.min(np.diff(s))), max_edge_mm=float(np.max(np.diff(s))),
            A_edge_11=float(A_edge[0, 0]), A_edge_12=float(A_edge[0, 1]),
            A_edge_22=float(A_edge[1, 1]), A_edge_min_eigenvalue=float(eig_A.min()),
            C_min_eigenvalue_MPa=float(eig_C.min()), E_ref_MPa=E_ref,
            G_metric_min_eigenvalue=float(eig_G.min()),
            G_metric_condition=float(eig_G.max() / eig_G.min()),
            geometric_H_norm=float(np.linalg.norm(model["H"])),
            material_H_norm=float(np.linalg.norm(H_C)),
            filter_length_mm=FILTER_LENGTH_MM,
            metric_pass=bool(eig_G.min() > 0 and np.isfinite(eig_G).all()),
        ))

        L, R, V, K, M = model["L"], model["R"], model["V"], model["K"], model["M"]
        for load_kind in loads:
            a = A2.A.load(s, 0, load_kind)
            b = A2.A.load(t, 2, load_kind)
            g = L["C"] @ a + V.T @ (R["C"] @ b)
            v_full = solve(K, -g, assume_a="pos")
            _, e_left, _, _, _ = A2.A.state(L, v_full, a)
            _, e_right, _, _, _ = A2.A.state(R, V @ v_full, b)
            full_energy = e_left + e_right
            ref = fine[load_kind]
            mesh_label = f"S{ns}_T{nt}_G{int(graded)}"

            for rank in ranks:
                for method in methods:
                    started = time.perf_counter()
                    if method == "adaptive_constitutive":
                        Z, solves, fallbacks = constitutive_basis(model, rank, g, G_C)
                    else:
                        Z, solves, fallbacks = A2.basis(model, method, rank, g)
                    v = A2.reduced(K, g, Z)
                    diag, arrays = A2.diagnostics(model, load_kind, v, g, Z, ref, v_full, full_energy)
                    diag.update(
                        case=f"K11_{mesh_label}_{load_kind}_{method}_R{rank}",
                        material=material["name"], mesh=mesh_label, load=load_kind,
                        method=method, rank=rank, full_rank=len(K),
                        enrichment_reduced_solves=solves, rank_fill_fallbacks=fallbacks,
                        runtime_s=time.perf_counter() - started,
                    )
                    diag["numerical_pass"] = numerical_gate(diag)
                    rows.append(diag)
                    np.savez_compressed(
                        out / "interfaces" / f"{diag['case']}.npz",
                        s=s, t=t, P=model["P"], A_edge=A_edge, B_t=B_t,
                        C_voigt=C_voigt, H_constitutive=H_C, G_constitutive=G_C,
                        geometric_H=model["H"], **arrays,
                    )
        print(mesh_label, "completed", flush=True)

    # Matched comparisons: same material, mesh, load and rank.
    lookup = {(r["mesh"], r["load"], r["rank"], r["method"]): r for r in rows}
    paired = []
    for r in rows:
        if r["method"] != "adaptive_constitutive":
            continue
        for baseline_method in ("adaptive_cochain", "adaptive_lumped_filter", "adaptive_schur_diag"):
            base = lookup[(r["mesh"], r["load"], r["rank"], baseline_method)]
            paired.append(dict(
                candidate=r["case"], baseline=base["case"], mesh=r["mesh"],
                load=r["load"], rank=r["rank"], baseline_method=baseline_method,
                strong_traction_delta=r["strong_traction_relative"] - base["strong_traction_relative"],
                reference_trace_delta=r["reference_trace_relative"] - base["reference_trace_relative"],
                reference_energy_delta=r["reference_energy_relative"] - base["reference_energy_relative"],
                full_mortar_trace_delta=r["full_mortar_trace_relative"] - base["full_mortar_trace_relative"],
                runtime_delta_s=r["runtime_s"] - base["runtime_s"],
            ))

    A2.B.table(out / "case_metrics.csv", rows)
    A2.B.table(out / "material_operator_audit.csv", audits)
    A2.B.table(out / "paired_comparisons.csv", paired)
    A2.B.dump(out / "material_definition.json", material)
    A2.B.dump(out / "experiment_plan.json", dict(
        stage="EC04A2B1", study=args.study, pairs=pairs, loads=loads, ranks=ranks,
        methods=methods, filter_length_mm=FILTER_LENGTH_MM,
        reference_levels=reference_levels,
        geometric_hodge="unchanged exact P1 interface mass/edge metric from EC04A2",
        learned_operator=False,
        material_weighting="B_t.T @ C_plane_stress @ B_t, normalized by spectral norm of C",
        scope="Elastic FE-FE reduced interface benchmark; no DeepONet integration and no fracture-history transfer.",
    ))
    A2.B.dump(out / "source_hashes.json", dict(
        script=A2.B.sha(Path(__file__).read_bytes()),
        EC04A2_script=A2.B.sha(Path(A2.__file__).read_bytes()),
        EC04A1_script=A2.B.sha(Path(A2.A.__file__).read_bytes()),
        mechanical_script=A2.B.sha(Path(A2.F.__file__).read_bytes()),
        previous_EC04A1_summary=A2.B.sha(src.read("EC04A1_summary.json")),
    ))

    # Compact plots for the check/pilot study.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [r["method"] + f" R{r['rank']}" for r in rows]
    vals = [100.0 * r["strong_traction_relative"] for r in rows]
    ax.bar(np.arange(len(rows)), vals)
    ax.set_xticks(np.arange(len(rows)), labels, rotation=35, ha="right")
    ax.set_ylabel("Strong traction mismatch (%)")
    ax.set_title("EC04A2B1: material-weighted versus geometric residual metrics")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "plots" / "01_traction_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(len(audits)), [q["G_metric_condition"] for q in audits])
    ax.set_xticks(np.arange(len(audits)), [q["mesh"] for q in audits], rotation=25, ha="right")
    ax.set_ylabel("Condition number")
    ax.set_title("Material-weighted residual metric conditioning")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "plots" / "02_metric_conditioning.png", dpi=150)
    plt.close(fig)

    summary = dict(
        stage="EC04A2B1", study=args.study, expected_cases=len(pairs) * len(loads) * len(ranks) * len(methods),
        cases=len(rows), numerical_passes=sum(bool(r["numerical_pass"]) for r in rows),
        operator_audits=len(audits), operator_audits_passed=sum(bool(q["metric_pass"]) for q in audits),
        paired_comparisons=len(paired), material_source=material["source_module"],
        geometric_hodge_changed=False, constitutive_weighting_added=True,
        learned_operator_trained=False, hybrid_FE_NO_validated=False,
        material_aware_advantage_certified=False,
        physical_validation=False,
        scope="K11 aligned plane-stress FE-FE interface benchmark; deterministic constitutive-weighted residual smoother only.",
    )
    A2.B.dump(out / "EC04A2B1_summary.json", summary)
    with zipfile.ZipFile(out / "EC04A2B1_results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix != ".zip":
                zf.write(path, path.relative_to(out))
    print(json.dumps(summary, indent=2), flush=True)
    print("OUTPUT_DIRECTORY", out, flush=True)
    return 0 if summary["operator_audits_passed"] == len(audits) else 1


if __name__ == "__main__":
    raise SystemExit(main())
