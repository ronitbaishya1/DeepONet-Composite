#!/usr/bin/env python3
"""EC04A3D3A2: inspect two-ply operator archive semantics before adaptive GNN work.

Read-only. Samples paired side-0/side-1 archives, reports NPZ keys/shapes,
CSV headers and manifest metadata, and creates diagnostic plots. It does NOT
assume that side=0/1 means ply 1/2 and does NOT train a model.
"""
import argparse, csv, io, json, re, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read_npz(zf, member):
    with zf.open(member) as f:
        raw=io.BytesIO(f.read())
    with np.load(raw, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}

def json_member(zf, name):
    try: return json.loads(zf.read(name))
    except Exception as e: return {"read_error":repr(e)}

def csv_info(zf, name, n=5):
    with zf.open(name) as f:
        rows=list(csv.reader(io.TextIOWrapper(f,encoding="utf-8")))
    return {"header":rows[0] if rows else [],"sample_rows":rows[1:n+1]}

def choose_members(names, max_pairs):
    # Prefer one example per family at 256 resolution, then one 512 pair if present.
    npzs=[n for n in names if n.endswith(".npz") and "/operators/" in n]
    groups={}
    for n in npzs:
        m=re.search(r"/([^/]+)_(\d+)_(\d+)_(256|512)_5_q3\.npz$",n)
        if not m: continue
        family,idx,side,res=m.groups()
        groups.setdefault((family,idx,res),{})[side]=n
    chosen=[]
    for key in sorted(groups):
        sides=groups[key]
        if "0" in sides and "1" in sides:
            chosen.append((key,sides["0"],sides["1"]))
    # deterministic spread across families/resolutions, bounded
    families=[]
    for item in chosen:
        if item[0][0] not in families: families.append(item[0][0])
    out=[]
    for fam in families:
        candidates=[x for x in chosen if x[0][0]==fam and x[0][2]=="256"]
        if candidates: out.append(candidates[0])
    for item in chosen:
        if item[0][2]=="512": out.append(item)
    return out[:max_pairs]

def finite_stats(a):
    if a.size==0 or a.dtype.kind not in "fiu": return {}
    x=a.astype(float)
    return {"finite_fraction":float(np.isfinite(x).mean()),
            "min":float(np.nanmin(x)) if np.isfinite(x).any() else None,
            "max":float(np.nanmax(x)) if np.isfinite(x).any() else None}

def plot_field(a, title, path):
    a=np.asarray(a)
    if a.ndim==3:
        # plot each channel as an independent panel
        c=a.shape[-1]
        fig,axs=plt.subplots(1,c,figsize=(3.2*c,3.0),squeeze=False)
        for j,ax in enumerate(axs[0]):
            im=ax.imshow(a[...,j],origin="lower",aspect="auto")
            ax.set_title(f"channel {j}")
            fig.colorbar(im,ax=ax,fraction=.046)
    elif a.ndim==2:
        fig,ax=plt.subplots(figsize=(5,4))
        im=ax.imshow(a,origin="lower",aspect="auto"); fig.colorbar(im,ax=ax)
    else:
        return
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--outdir",type=Path,required=True)
    ap.add_argument("--max-pairs",type=int,default=8)
    a=ap.parse_args()
    if not a.archive.exists(): raise SystemExit(f"Archive not found: {a.archive}")
    a.outdir.mkdir(parents=True,exist_ok=True)
    plotdir=a.outdir/"plots"; plotdir.mkdir(exist_ok=True)
    report={"step":"EC04A3D3A2","archive":str(a.archive),"plots":[],
            "interpretation_warning":"side=0/1 is NOT identified as ply 1/2 by this script."}
    with zipfile.ZipFile(a.archive) as zf:
        bad=zf.testzip()
        if bad: raise SystemExit(f"ZIP CRC failure: {bad}")
        names=zf.namelist()
        report["member_count"]=len(names)
        report["summary"]=json_member(zf,"EC04A2B3A1A_summary.json")
        report["manifest"]=json_member(zf,"manifest.json")
        for name in ("material_sampling.csv","operator_audit.csv","paired_fidelity.csv"):
            if name in names: report[name]=csv_info(zf,name)
        pairs=choose_members(names,a.max_pairs)
        report["sampled_pairs"]=[]
        for (family,idx,res),m0,m1 in pairs:
            pair={"family":family,"realization_index":int(idx),"resolution":int(res),"sides":{}}
            for side,member in (("0",m0),("1",m1)):
                arrays=read_npz(zf,member)
                sideinfo={"member":member,"arrays":{}}
                for k,v in arrays.items():
                    sideinfo["arrays"][k]={"shape":list(v.shape),"dtype":str(v.dtype),**finite_stats(v)}
                pair["sides"][side]=sideinfo
                # Spatial arrays are plotted, preserving raw channel indexing.
                for key in ("features","material_parameters","C_over_ref","x","z"):
                    if key in arrays:
                        safe=f"{family}_{idx}_{res}_side{side}_{key}".replace("/","_")
                        out=plotdir/(safe+".png")
                        plot_field(arrays[key],f"{family} {idx} res={res} side={side}: {key}",out)
                        if out.exists(): report["plots"].append(str(out))
            # Compare spatial coordinate arrays and selected field arrays only.
            pair["side_comparison"]={}
            d0=read_npz(zf,m0); d1=read_npz(zf,m1)
            for key in ("features","material_parameters","C_over_ref","x","z"):
                if key in d0 and key in d1 and d0[key].shape==d1[key].shape:
                    diff=np.asarray(d0[key],float)-np.asarray(d1[key],float)
                    pair["side_comparison"][key]={"same_shape":True,
                        "max_abs_difference":float(np.nanmax(np.abs(diff))),
                        "mean_abs_difference":float(np.nanmean(np.abs(diff)))}
            report["sampled_pairs"].append(pair)
    report["conclusions_to_check"]=[
      "Use generator/source-code documentation to assign semantic meaning to feature channels.",
      "Do not interpret paired sides as physical plies without source confirmation.",
      "The arrays listed here do not by themselves establish element connectivity or nodal FE fields.",
      "Do not train an adaptive controller until regional FE-vs-NO labels and actual runtime measurements are available."
    ]
    out=a.outdir/"EC04A3D3A2_report.json"
    out.write_text(json.dumps(report,indent=2,default=str))
    # concise human-readable markdown
    md=["# EC04A3D3A2 — Two-ply operator semantics diagnostic","",
        f"- Archive: `{a.archive}`",f"- Members: {report['member_count']}",
        f"- Paired examples inspected: {len(report['sampled_pairs'])}","",
        "## CSV headers"]
    for name in ("material_sampling.csv","operator_audit.csv","paired_fidelity.csv"):
        if name in report: md += [f"- `{name}`: `{report[name]['header']}`"]
    md += ["","## Sampled NPZ array shapes"]
    for pair in report["sampled_pairs"]:
        md += [f"### {pair['family']} realization {pair['realization_index']} — {pair['resolution']}"]
        for side,info in pair["sides"].items():
            shapes={k:v["shape"] for k,v in info["arrays"].items()}
            md += [f"- side {side}: `{shapes}`"]
        md += [f"- side comparison: `{pair['side_comparison']}`"]
    md += ["","## Important interpretation limits",
           "- `side=0/1` is not assumed to mean ply 1/2.",
           "- Feature-channel meanings must be confirmed from the generator.",
           "- This diagnostic is read-only; no model is trained."]
    (a.outdir/"EC04A3D3A2_report.md").write_text("\n".join(md)+"\n")
    print("EC04A3D3A2 complete")
    print("Report JSON:",out)
    print("Report Markdown:",a.outdir/"EC04A3D3A2_report.md")
    print("Plots:",plotdir)
    print("Paired samples:",len(report["sampled_pairs"]))
if __name__=="__main__": main()
