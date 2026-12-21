
from pathlib import Path
import zipfile
import numpy as np
import json

archive = Path(
    "Results/EC04A2B3A1A_dataset_pilot/"
    "EC04A2B3A1A_results.zip"
)

out = Path("Results/EC04A3D3A3_pair_inspection")
out.mkdir(parents=True, exist_ok=True)

report = []

with zipfile.ZipFile(archive) as z:
    names = z.namelist()

    # Inspect NPZ archives, prioritizing names containing paired
    # or subdomain identifiers.
    npz_files = [n for n in names if n.endswith(".npz")]
    paired = [
        n for n in npz_files
        if any(k in n.lower()
               for k in ["pair", "subdomain", "side"])
    ]

    selected = paired[:12] if paired else npz_files[:12]

    for name in selected:
        entry = {"file": name, "arrays": []}

        try:
            with z.open(name) as f:
                with np.load(f, allow_pickle=False) as data:
                    for key in data.files:
                        a = data[key]
                        item = {
                            "name": key,
                            "shape": list(a.shape),
                            "dtype": str(a.dtype)
                        }

                        if a.dtype.kind in "fiu" and a.size:
                            item["min"] = float(np.nanmin(a))
                            item["max"] = float(np.nanmax(a))

                        entry["arrays"].append(item)

        except Exception as e:
            entry["error"] = str(e)

        report.append(entry)

result = {
    "archive": str(archive),
    "paired_files_found": len(paired),
    "files_inspected": len(selected),
    "inspection": report
}

(out / "pair_inspection.json").write_text(
    json.dumps(result, indent=2)
)

print("Inspection completed.")
print("Paired archives:", len(paired))
print("Inspected:", len(selected))
print("Output:", out / "pair_inspection.json")
