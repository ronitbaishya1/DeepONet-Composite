#!/usr/bin/env python3
"""EC04A3D3A: audit data availability for two-ply adaptive FE-NO allocation.

Read-only audit. It does not train a GNN, change FE/NO partitions, or infer
missing mechanical fields. It inventories CSV/NPZ/JSON members and identifies
candidate two-ply, interface, field, timing and mesh information.
"""
import argparse, csv, io, json, zipfile
from pathlib import Path
import numpy as np

TOKENS = {
    "displacement": ("u", "disp", "displacement", "u1", "u2", "u3"),
    "strain": ("strain", "le", "e11", "e22", "e33", "e12", "e13", "e23"),
    "stress": ("stress", "s11", "s22", "s33", "s12", "s13", "s23"),
    "interface": ("interface", "cohesive", "traction", "reaction", "contact", "coh"),
    "mesh": ("coord", "connect", "element", "node", "edge", "mesh", "x", "y", "z"),
    "material": ("material", "orientation", "ply", "constitutive", "c_over_ref"),
    "timing": ("time", "runtime", "timing", "seconds", "elapsed"),
    "partition": ("region", "partition", "domain", "subdomain", "fe_mask", "no_mask"),
}

def classify(name):
    s=name.lower()
    return [k for k, vals in TOKENS.items() if any(v in s for v in vals)]

def inspect_npz(zf, member):
    result={"member":member,"arrays":[]}
    with zf.open(member) as raw:
        import io as _io
        bio=_io.BytesIO(raw.read())
    try:
        with np.load(bio,allow_pickle=False) as d:
            for k in d.files:
                a=d[k]
                item={"name":k,"shape":list(a.shape),"dtype":str(a.dtype),
                      "categories":classify(k)}
                if a.dtype.kind in "fiu" and a.size:
                    item["finite_fraction"]=float(np.isfinite(a).mean())
                    if a.size < 2_000_000 and np.isfinite(a).any():
                        item["min"]=float(np.nanmin(a))
                        item["max"]=float(np.nanmax(a))
                result["arrays"].append(item)
    except Exception as e:
        result["error"]=repr(e)
    return result

def inspect_archive(path, max_npz, max_csv_rows):
    rec={"path":str(path),"exists":path.exists()}
    if not path.exists():
        rec["error"]="archive not found"
        return rec
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        rec["zip_ok"]=bad is None
        names=z.namelist()
        rec["member_count"]=len(names)
        rec["members"]=[{"name":n,"categories":classify(n)} for n in names
                        if not n.endswith("/")]
        rec["npz"]=[]
        npzs=[n for n in names if n.endswith(".npz")]
        for n in npzs[:max_npz]:
            rec["npz"].append(inspect_npz(z,n))
        rec["csv"]=[]
        for n in [x for x in names if x.endswith(".csv")][:40]:
            try:
                with z.open(n) as f:
                    reader=csv.reader(io.TextIOWrapper(f,encoding="utf-8"))
                    header=next(reader,[])
                    sample=[]
                    for _,row in zip(range(max_csv_rows),reader):
                        sample.append(row)
                rec["csv"].append({"member":n,"header":header,"sample_rows":sample,
                                   "categories":classify(n)})
            except Exception as e:
                rec["csv"].append({"member":n,"error":repr(e)})
        for n in ("summary.json","manifest.json"):
            if n in names:
                try:
                    obj=json.loads(z.read(n))
                    rec[n]=obj if n=="summary.json" else {
                        "type":type(obj).__name__,
                        "count":len(obj) if hasattr(obj,"__len__") else None,
                        "sample":obj[:3] if isinstance(obj,list) else obj
                    }
                except Exception as e: rec[n]={"error":repr(e)}
    return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path,required=True,
                    help="Existing two-ply dataset/results ZIP archive")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--max-npz",type=int,default=12)
    ap.add_argument("--csv-sample-rows",type=int,default=3)
    a=ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"Refusing to overwrite: {a.out}")
    report=inspect_archive(a.archive,a.max_npz,a.csv_sample_rows)
    report["study"]="EC04A3D3A adaptive FE-NO data audit"
    report["purpose"]="Determine whether existing two-ply data supports regional adaptive GNN features and labels."
    report["required_for_training"]={
        "mesh_graph":["node coordinates","element/node connectivity","region or ply identifiers"],
        "mechanics":["displacement","strain","stress"],
        "interfaces":["inter-ply cohesive interface fields","FE-NO interface displacement and traction"],
        "allocation_labels":["regional FE-vs-NO error or cost/accuracy labels"],
        "cost":["per-region FE solve time","NO inference time","coupling time"]
    }
    report["limitations"]=[
        "This is a read-only inventory, not an adaptive controller.",
        "An archive containing a stiffness matrix alone is insufficient to train a regional field controller.",
        "Do not use the physical inter-ply cohesive interface as a synonym for the artificial FE-NO partition interface.",
        "Training labels for adaptive allocation must be generated from matched FE and NO results."
    ]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,default=str))
    print("EC04A3D3A audit complete")
    print("Archive:",a.archive)
    print("ZIP integrity:",report.get("zip_ok"))
    print("Members:",report.get("member_count"))
    print("NPZ inspected:",len(report.get("npz",[])))
    print("CSV inspected:",len(report.get("csv",[])))
    print("Report:",a.out)

if __name__=="__main__": main()
