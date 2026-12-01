#!/usr/bin/env python3
"""
PF-CZM Step 00: local constitutive-kernel verification.

IMPORTANT:
- This is a MATERIAL-POINT test only.
- It checks the PF-CZM finite elastic threshold, degradation function,
  history-field update, and damage irreversibility.
- It does NOT solve a spatial phase-field PDE, FE equilibrium, a DCB test,
  or delamination. The spatial gradient term ell*|grad(d)|^2 is intentionally
  absent here. Do not use this output as a material calibration.

The PF-CZM functions follow Eq. (15) and the threshold discussion in:
Wang, Krishnan U. & Goswami, "Axion: A differentiable, GPU-native finite
element framework, demonstrated on phase-field fracture", arXiv:2611.23682v1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar


# ---------------------------------------------------------------------
# SYNTHETIC DEMONSTRATION VALUES ONLY.
# Replace only after the laminate material orientation and interphase
# properties have been confirmed. E0 must be the effective modulus in
# the opening direction, not automatically E1 or E2.
# ---------------------------------------------------------------------
PARAMS = {
    "E0_MPa": 12000.0,       # synthetic demo value
    "ft_MPa": 40.0,          # synthetic interface/interphase strength
    "Gc_N_per_mm": 0.30,     # synthetic fracture energy
    "ell_mm": 0.25,          # phase-field regularization length
    "interphase_h_mm": 0.50, # maps opening delta to strain = delta / h
    "a2": -0.5,              # linear-softening calibration
    "a3": 0.0,
    "loading": "monotonic Mode-I opening",
    "note": "Synthetic numerical demonstration; NOT glass-epoxy calibration",
}


def alpha(d: np.ndarray | float) -> np.ndarray | float:
    """PF-CZM crack geometric function: alpha(d)=2d-d^2."""
    return 2.0 * d - d * d


def omega(d: np.ndarray | float, p: dict) -> np.ndarray | float:
    """Rational PF-CZM degradation function."""
    d = np.clip(np.asarray(d, dtype=float), 0.0, 1.0)
    a1, a2, a3 = p["a1"], p["a2"], p["a3"]
    numerator = (1.0 - d) ** 2
    P = 1.0 + a2 * d + a2 * a3 * d**2
    denominator = numerator + a1 * d * P
    if np.any(denominator <= 0.0):
        raise ValueError("PF-CZM degradation denominator must be positive.")
    result = numerator / denominator
    return float(result) if result.ndim == 0 else result


def omega_prime(d: float, p: dict) -> float:
    """Analytical derivative d omega / d d."""
    d = float(np.clip(d, 0.0, 1.0))
    a1, a2, a3 = p["a1"], p["a2"], p["a3"]

    n = (1.0 - d) ** 2
    np_ = -2.0 * (1.0 - d)

    P = 1.0 + a2 * d + a2 * a3 * d**2
    Pp = a2 + 2.0 * a2 * a3 * d

    den = n + a1 * d * P
    denp = np_ + a1 * (P + d * Pp)
    return float((np_ * den - n * denp) / den**2)


def make_parameters(user: dict) -> dict:
    E0 = float(user["E0_MPa"])
    ft = float(user["ft_MPa"])
    Gc = float(user["Gc_N_per_mm"])
    ell = float(user["ell_mm"])

    if min(E0, ft, Gc, ell, float(user["interphase_h_mm"])) <= 0.0:
        raise ValueError("E0, ft, Gc, ell and interphase thickness must be positive.")

    lch = E0 * Gc / ft**2
    a1 = (4.0 / math.pi) * (lch / ell)
    p = dict(user)
    p.update({
        "lch_mm": lch,
        "a1": a1,
        "c_alpha": math.pi,  # for alpha(d)=2d-d^2
        "H_threshold_MPa": ft**2 / (2.0 * E0),
        "strain_threshold": ft / E0,
        "opening_threshold_mm": float(user["interphase_h_mm"]) * ft / E0,
    })
    return p


def local_energy(d: float | np.ndarray, H: float, p: dict):
    """
    Local part of the PF-CZM energy density:
        omega(d)*H + Gc/c_alpha * alpha(d)/ell

    Spatial regularization Gc/c_alpha * ell*|grad(d)|^2 is omitted
    intentionally in this material-point verification.
    """
    return (
        omega(d, p) * H
        + p["Gc_N_per_mm"] / p["c_alpha"] * alpha(d) / p["ell_mm"]
    )


def minimize_local_damage(H: float, d_lower: float, p: dict) -> float:
    """
    Global 1-D scan plus local refinement. The lower bound enforces
    damage irreversibility: d_new >= d_previous.
    """
    grid = np.linspace(d_lower, 1.0, 2001)
    values = local_energy(grid, H, p)
    k = int(np.argmin(values))
    best_d = float(grid[k])
    best_value = float(values[k])

    lo = grid[max(0, k - 1)]
    hi = grid[min(len(grid) - 1, k + 1)]
    if hi > lo:
        opt = minimize_scalar(
            lambda z: float(local_energy(z, H, p)),
            bounds=(float(lo), float(hi)),
            method="bounded",
            options={"xatol": 1.0e-12},
        )
        if opt.success and float(opt.fun) < best_value:
            best_d = float(opt.x)

    # Include both admissible endpoints in the comparison.
    candidates = np.array([d_lower, best_d, 1.0], dtype=float)
    energies = local_energy(candidates, H, p)
    return float(candidates[int(np.argmin(energies))])


def run(user: dict, nsteps: int, delta_max: float) -> tuple[list[dict], dict]:
    p = make_parameters(user)
    d_old = 0.0
    H_old = 0.0
    rows = []

    for step, opening in enumerate(np.linspace(0.0, delta_max, nsteps + 1), start=0):
        strain = float(opening) / float(p["interphase_h_mm"])
        psi_plus = 0.5 * float(p["E0_MPa"]) * strain**2
        H = max(H_old, psi_plus)

        d_new = minimize_local_damage(H, d_old, p)
        w = float(omega(d_new, p))
        traction = w * float(p["E0_MPa"]) * strain

        rows.append({
            "step": step,
            "opening_mm": float(opening),
            "strain": strain,
            "history_H_MPa": H,
            "damage_d": d_new,
            "degradation_omega": w,
            "traction_MPa": traction,
        })

        d_old = d_new
        H_old = H

    # Numerical checks
    damage = np.array([r["damage_d"] for r in rows])
    if np.any(damage < -1e-12) or np.any(damage > 1.0 + 1e-12):
        raise RuntimeError("Damage left the admissible interval [0,1].")
    if np.min(np.diff(damage)) < -1e-10:
        raise RuntimeError("Irreversibility check failed: damage decreased.")

    p["first_damage_opening_mm"] = next(
        (r["opening_mm"] for r in rows if r["damage_d"] > 1e-8), None
    )
    p["damage_irreversibility_check"] = "PASS"
    p["damage_bounds_check"] = "PASS"
    p["scope_warning"] = (
        "Material-point kernel only. Spatial gradient, FE equilibrium, "
        "interface geometry and mixed-mode coupling are not solved."
    )
    return rows, p


def write_outputs(rows: list[dict], p: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty; choose a new --out-dir: {out_dir}"
        )

    csv_path = out_dir / "PF_CZM_00_material_point.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / "PF_CZM_00_parameters_and_checks.json"
    json_path.write_text(json.dumps(p, indent=2))

    opening = np.array([r["opening_mm"] for r in rows])
    traction = np.array([r["traction_MPa"] for r in rows])
    damage = np.array([r["damage_d"] for r in rows])
    degradation = np.array([r["degradation_omega"] for r in rows])

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(opening, traction)
    ax[0].axvline(p["opening_threshold_mm"], linestyle="--",
                  label="Analytical threshold")
    ax[0].set_xlabel("Opening (mm)")
    ax[0].set_ylabel("Traction (MPa)")
    ax[0].set_title("Local traction–opening response")
    ax[0].legend()

    ax[1].plot(opening, damage)
    ax[1].set_xlabel("Opening (mm)")
    ax[1].set_ylabel("Damage d")
    ax[1].set_ylim(-0.02, 1.02)
    ax[1].set_title("Irreversible damage")

    ax[2].plot(damage, degradation)
    ax[2].set_xlabel("Damage d")
    ax[2].set_ylabel("Degradation omega(d)")
    ax[2].set_title("PF-CZM degradation")

    fig.tight_layout()
    fig.savefig(out_dir / "PF_CZM_00_diagnostics.png", dpi=200)
    plt.close(fig)

    print("PF-CZM STEP 00 COMPLETE")
    print(f"E0                 : {p['E0_MPa']:.6g} MPa")
    print(f"Gc                 : {p['Gc_N_per_mm']:.6g} N/mm")
    print(f"ft                 : {p['ft_MPa']:.6g} MPa")
    print(f"ell                : {p['ell_mm']:.6g} mm")
    print(f"lch                 : {p['lch_mm']:.6g} mm")
    print(f"a1                  : {p['a1']:.6g}")
    print(f"Analytical H_th     : {p['H_threshold_MPa']:.6g} MPa")
    print(f"Analytical opening  : {p['opening_threshold_mm']:.6g} mm")
    print(f"First numerical d>0 : {p['first_damage_opening_mm']}")
    print("Irreversibility     : PASS")
    print("Bounds [0,1]        : PASS")
    print("WARNING             : local kernel only; not a delamination prediction")
    print(f"Outputs             : {out_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default="results/PF_CZM_00_material_point/demo01",
        help="New, empty output directory",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--delta-max", type=float, default=0.03)
    args = parser.parse_args()

    if args.steps < 10 or args.delta_max <= 0:
        raise ValueError("--steps must be >=10 and --delta-max must be positive.")

    rows, p = run(PARAMS, args.steps, args.delta_max)
    write_outputs(rows, p, Path(args.out_dir))


if __name__ == "__main__":
    main()
