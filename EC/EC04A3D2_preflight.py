#!/usr/bin/env python3
"""Preflight/schema audit for EC04A3D2 coarse-residual correction.

Reads ZIP metadata and NumPy headers without extracting large arrays.
Does not modify source archives or run an FE correction.
"""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

DEFAULTS = {
    "ar3b": "Results/EC04A2B3B1AR3B_standard/EC04A2B3B1AR3B_results.zip",
    "ar3c": "Results/EC04A2B3B1AR3C_standard/EC04A2B3B1AR3C_results.zip",
    "coupling": "Results/EC04A3C_standard/EC04A3C_results.zip",
    "dataset": "Results/EC04A2B3A1A_dataset_pilot/EC04A2B3A1A_results.zip",
    "d1": "Results/EC04A3D1_standard_run2/EC04A3D1_results.zip",
}

def read_npy_header(zf, member):
    with zf.open(member, "r") as f:
        version = __import__("numpy").lib.format.read_magic(f)
        np = __import__("numpy")
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
    return {"shape": list(shape), "dtype": str(dtype), "fortran_order": bool(fortran)}

def inspect_archive(label, path, max_npz=8):
    item = {"label": label, "path": str(path), "exists": path.exists()}
    if not path.exists():
        item["error"] = "File not found"
        return item
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            names = z.namelist()
            item["zip_ok"] = bad is None
            item["file_count"] = len(names)
            item["top_level_files"] = [n for n in names if n.count("/") == 0][:40]
            item["summary"] = None
            item["manifest"] = None
            for candidate in ("summary.json", "manifest.json"):
                if candidate in names:
                    obj = json.loads(z.read(candidate))
                    if candidate == "summary.json":
                        item["summary"] = obj
                    else:
                        if isinstance(obj, list):
                            item["manifest"] = {
                                "type": "list", "entries": len(obj),
                                "sample": obj[:3],
                                "split_counts": {
                                    s: sum(1 for x in obj if x.get("split") == s)
                                    for s in sorted({x.get("split") for x in obj if isinstance(x, dict)})
                                }
                            }
                        else:
                            item["manifest"] = obj
            csv_info = {}
            for n in names:
                if n.lower().endswith(".csv") and (n.count("/") == 0 or any(k in n.lower() for k in ("audit", "comparison"))):
                    try:
                        with z.open(n) as f:
                            header = next(csv.reader(io.TextIOWrapper(f, encoding="utf-8")), [])
                        csv_info[n] = header
                    except Exception as e:
                        csv_info[n] = {"error": repr(e)}
            item["csv_headers"] = csv_info
            npz_members = [n for n in names if n.endswith(".npz")]
            item["npz_count"] = len(npz_members)
            selected = []
            # Prioritize prediction archives and a few representative operator archives.
            priorities = sorted(npz_members, key=lambda n: (
                0 if "predictions.npz" in n else
                1 if "operators/" in n and ("_5_q3" in n or "_8_" in n or "_16_" in n or "_32_" in n) else 2,
                n
            ))
            for n in priorities[:max_npz]:
                rec = {"member": n, "arrays": {}}
                try:
                    with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                        for a in inner.namelist():
                            if a.endswith(".npy"):
                                try:
                                    rec["arrays"][a[:-4]] = read_npy_header(inner, a)
                                except Exception as e:
                                    rec["arrays"][a[:-4]] = {"header_error": repr(e)}
                except Exception as e:
                    rec["error"] = repr(e)
                selected.append(rec)
            item["sample_npz_headers"] = selected
            # Detect likely coarse-resolution/operator naming without assuming it exists.
            item["coarse_like_members"] = [
                n for n in npz_members
                if any(token in n.lower() for token in ("_8_", "_16_", "_32_", "m8", "m16", "m32", "coarse"))
            ][:100]
    except Exception as e:
        item["error"] = repr(e)
    return item

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("Results/EC04A3D2_preflight"))
    ap.add_argument("--max-npz-per-archive", type=int, default=8)
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    a = ap.parse_args()
    root = a.root.resolve()
    out = a.out if a.out.is_absolute() else root / a.out
    out.mkdir(parents=True, exist_ok=True)

    reports = []
    for label in DEFAULTS:
        src = getattr(a, label)
        path = src if src.is_absolute() else root / src
        reports.append(inspect_archive(label, path, a.max_npz_per_archive))

    payload = {
        "study": "EC04A3D2 preflight only",
        "purpose": "Inspect source manifests, archive contents, CSV headers and NPZ array shapes before implementing coarse FE residual estimation.",
        "coarse_resolutions_to_investigate": [8, 16, 32],
        "archives": reports,
    }
    (out / "preflight.json").write_text(json.dumps(payload, indent=2, default=str))
    with (out / "archive_inventory.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "path", "exists", "zip_ok", "file_count", "npz_count", "error"])
        for r in reports:
            w.writerow([r.get("label"), r.get("path"), r.get("exists"),
                        r.get("zip_ok"), r.get("file_count"), r.get("npz_count"),
                        r.get("error", "")])
    print("EC04A3D2 preflight complete.")
    for r in reports:
        print(f"\n[{r['label']}] {r['path']}")
        print(f"  exists={r.get('exists')} zip_ok={r.get('zip_ok')} "
              f"files={r.get('file_count')} npz={r.get('npz_count')}")
        if r.get("summary"):
            print(f"  summary={r['summary']}")
        if r.get("error"):
            print(f"  ERROR={r['error']}")
    print(f"\nSaved: {out / 'preflight.json'}")
    print(f"Saved: {out / 'archive_inventory.csv'}")

if __name__ == "__main__":
    main()
