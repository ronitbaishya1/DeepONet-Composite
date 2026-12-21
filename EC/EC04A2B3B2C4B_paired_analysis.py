#!/usr/bin/env python3
"""
EC04A2B3B2C4B paired, realization-level analysis.

Reads the standard C4 validation.csv, averages the two sides and three
training seeds within each independent realization, then performs paired
cluster bootstrap comparisons against GNN-33.

This is a post-hoc analysis only: it does not retrain models or use test data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODELS = [
    "GNN-33",
    "GNN-33-R2",
    "DEC-Grad-GNN",
    "DEC-Hodge-GNN",
    "DEC-Hodge-only-GNN",
]
METRICS = ["worst_energy", "stiffness", "reaction", "displacement", "energy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation", default="Results/EC04A2B3B2C4_standard/validation.csv")
    ap.add_argument("--out", default="Results/EC04A2B3B2C4B_paired_analysis")
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.validation)

    required = {"model", "seed", "realization", "side", "family", *METRICS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"validation.csv is missing columns: {sorted(missing)}")

    df = df[df["model"].isin(MODELS)].copy()
    # Independent unit is the material realization, not each side/seed row.
    # Average across the two sides and three model seeds before resampling.
    grouped = (df.groupby(["model", "realization", "family"], as_index=False)[METRICS]
                 .mean())

    wide = {}
    for metric in METRICS:
        w = grouped.pivot(index=["realization", "family"],
                          columns="model", values=metric)
        if "GNN-33" not in w.columns:
            raise ValueError("GNN-33 baseline is absent from validation.csv")
        wide[metric] = w

    rng = np.random.default_rng(args.seed)
    rows = []
    family_rows = []
    B = args.bootstrap

    for metric, w in wide.items():
        w = w.dropna(subset=["GNN-33"])
        for model in MODELS:
            if model == "GNN-33" or model not in w.columns:
                continue
            pair = w[["GNN-33", model]].dropna()
            diff = (pair[model] - pair["GNN-33"]).to_numpy()
            n = len(diff)
            boot = np.empty(B)
            for b in range(B):
                idx = rng.integers(0, n, n)
                boot[b] = diff[idx].mean()
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({
                "metric": metric,
                "model": model,
                "baseline": "GNN-33",
                "n_realizations": n,
                "mean_baseline": pair["GNN-33"].mean(),
                "mean_model": pair[model].mean(),
                "mean_difference_model_minus_baseline": diff.mean(),
                "bootstrap_95ci_low": lo,
                "bootstrap_95ci_high": hi,
                "bootstrap_fraction_difference_below_zero": float(np.mean(boot < 0)),
            })

            if metric == "worst_energy":
                temp = w.reset_index()
                for fam, sub in temp.groupby("family"):
                    d = (sub[model] - sub["GNN-33"]).to_numpy()
                    nf = len(d)
                    if nf == 0:
                        continue
                    bf = np.empty(B)
                    for b in range(B):
                        idx = rng.integers(0, nf, nf)
                        bf[b] = d[idx].mean()
                    flo, fhi = np.quantile(bf, [0.025, 0.975])
                    family_rows.append({
                        "family": fam,
                        "model": model,
                        "n_realizations": nf,
                        "mean_difference_model_minus_GNN33": d.mean(),
                        "bootstrap_95ci_low": flo,
                        "bootstrap_95ci_high": fhi,
                    })

    result = pd.DataFrame(rows)
    fam_result = pd.DataFrame(family_rows)
    result.to_csv(out / "paired_bootstrap.csv", index=False)
    fam_result.to_csv(out / "family_paired_bootstrap.csv", index=False)

    # Plot paired differences in mean worst-energy error.
    p = result[result["metric"] == "worst_energy"].copy()
    p = p.sort_values("mean_difference_model_minus_baseline")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(p))
    means = 100 * p["mean_difference_model_minus_baseline"].to_numpy()
    lows = 100 * p["bootstrap_95ci_low"].to_numpy()
    highs = 100 * p["bootstrap_95ci_high"].to_numpy()
    ax.errorbar(means, y, xerr=[means-lows, highs-means],
                fmt="o", capsize=4)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, p["model"])
    ax.set_xlabel("Paired change in worst generalized-energy error (percentage points)")
    ax.set_title("C4 paired realization-level comparison vs GNN-33")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "paired_worst_energy.png", dpi=180)
    plt.close(fig)

    if not fam_result.empty:
        pivot = fam_result.pivot(index="family", columns="model",
                                 values="mean_difference_model_minus_GNN33")
        ax = pivot.mul(100).plot(kind="bar", figsize=(10, 5))
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.set_ylabel("Change in worst generalized-energy error (percentage points)")
        ax.set_title("C4 family-wise paired differences vs GNN-33")
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(out / "family_paired_differences.png", dpi=180)
        plt.close()

    summary = {
        "input": args.validation,
        "independent_unit": "material realization; sides and seeds averaged within realization",
        "n_realizations": int(grouped["realization"].nunique()),
        "bootstrap_replicates": B,
        "baseline": "GNN-33",
        "interpretation": (
            "Negative paired difference favors the candidate model. "
            "A 95% interval crossing zero does not establish a reliable improvement. "
            "This is validation-set uncertainty analysis, not test-set generalization."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(result[result["metric"] == "worst_energy"].to_string(index=False))
    print(f"\nSaved paired analysis to: {out}")


if __name__ == "__main__":
    main()
