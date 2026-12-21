from pathlib import Path
import numpy as np

ROOT = Path("Results")

folders = [
    ROOT / "EC04A3D2B_standard/operators",
    ROOT / "EC04A2B3A1A_dataset_pilot/operators",
]

out = ["# FE Operator Archive Inspection\n"]

for folder in folders:
    out.append(f"\n## {folder}\n")

    files = sorted(folder.glob("*.npz")) if folder.exists() else []
    out.append(f"Number of archives: {len(files)}\n")

    for f in files[:3]:
        out.append(f"\n### {f.name}\n")
        try:
            with np.load(f, allow_pickle=False) as z:
                for k in z.files:
                    a = z[k]
                    if a.dtype.kind in "biufc":
                        stats = (
                            f"min={np.min(a):.5g}, "
                            f"max={np.max(a):.5g}"
                            if a.size else "empty"
                        )
                    else:
                        stats = "non-numeric"
                    out.append(
                        f"- {k}: shape={a.shape}, "
                        f"dtype={a.dtype}, {stats}\n"
                    )
        except Exception as e:
            out.append(f"ERROR: {e}\n")

Path("Results/EC04A3D2B2_inspection.md").write_text(
    "".join(out), encoding="utf-8"
)

print("Inspection completed.")
print("Results/EC04A3D2B2_inspection.md")
