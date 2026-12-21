#!/usr/bin/env python3
"""Lightweight schema audit of existing FE exports for EC04A2B3B2C4C."""
from pathlib import Path
import argparse, csv, json

DEFAULT_GROUPS = [
    "Unused_Files/Sensitivity_Results",
    "Results/interface_information_audit",
    "Results/65AM_B9_coupled_feasibility/B9A5_strain_force_audit",
    "Results/fem_vs_hybrid_pointwise_comparison",
    "Results/65AM_B9_coupled_feasibility/B9A10B_force_gap_localization",
    "Results/65AM_B9_coupled_feasibility/B9A10E_element_patch_audit",
    "Results/65AM_B9_coupled_feasibility/B9A10G_constitutive_audit",
    "B9A11J_exports",
]

def inspect_csv(path):
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            sample = []
            n = 0
            for row in reader:
                n += 1
                if len(sample) < 3:
                    sample.append(row)
        return {"path": str(path), "rows_excluding_header": n,
                "columns": header, "sample_rows": sample, "error": None}
    except Exception as e:
        return {"path": str(path), "rows_excluding_header": None,
                "columns": [], "sample_rows": [], "error": repr(e)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="Results/EC04A2B3B2C_FE_schema_audit")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)

    records, missing_groups = [], []
    for rel in DEFAULT_GROUPS:
        folder = root / rel
        if not folder.exists():
            missing_groups.append(rel)
            continue
        for p in sorted(folder.rglob("*.csv")):
            # Ignore macOS metadata and generated caches.
            if "__MACOSX" in p.parts or ".git" in p.parts:
                continue
            records.append(inspect_csv(p))

    payload = {
        "project_root": str(root),
        "groups_scanned": DEFAULT_GROUPS,
        "missing_groups": missing_groups,
        "csv_count": len(records),
        "files": records,
    }
    (out / "schema_audit.json").write_text(json.dumps(payload, indent=2))
    with (out / "schema_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "rows_excluding_header", "n_columns", "columns", "error"])
        for r in records:
            w.writerow([r["path"], r["rows_excluding_header"],
                        len(r["columns"]), " | ".join(r["columns"]), r["error"]])
    print(f"Scanned {len(records)} CSV files.")
    print(f"Missing groups: {missing_groups}")
    print(f"Saved: {out / 'schema_summary.csv'}")
    print(f"Saved: {out / 'schema_audit.json'}")
    print("\nPriority files:")
    for r in records:
        name = Path(r["path"]).name.lower()
        if any(k in name for k in ["nodal_displacement", "strain_integration",
                                    "stress_integration", "traction_capture",
                                    "strain_components", "force_displacement"]):
            print(f"\n{r['path']}\n  rows={r['rows_excluding_header']}")
            print(f"  columns={r['columns']}")

if __name__ == "__main__":
    main()
