#!/usr/bin/env python3
"""EC04A3D2A: audit low-cost FE-NO residual indicators using D1 oracle data.

Uses only iteration-0 rows from the D1 benchmark. Learned-balance is treated
as a candidate inexpensive indicator; exact physical-balance, trace error,
reaction error and energy error are offline reference outcomes.
This is an indicator-validation study, not an online correction solver.
"""
import argparse, csv, io, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUP_KEYS = ["realization","family","side","trace_nodes","load","model","seed"]
INDICATORS = ["learned_balance"]
TARGETS = ["physical_balance","trace_error","physical_reaction_error","physical_energy_error"]

def read_csv_from_zip(path):
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f"Corrupt ZIP member: {bad}")
        name="comparison.csv"
        if name not in z.namelist(): raise RuntimeError(f"{name} not found in {path}")
        return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))

def rankdata(x):
    x=np.asarray(x,float)
    order=np.argsort(x,kind="mergesort")
    ranks=np.empty(len(x),float)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]: j+=1
        ranks[order[i:j]]=(i+j-1)/2+1
        i=j
    return ranks

def corr(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<3: return float("nan")
    x=x[ok]; y=y[ok]
    if np.std(x)==0 or np.std(y)==0: return float("nan")
    return float(np.corrcoef(x,y)[0,1])

def spearman(x,y):
    return corr(rankdata(x),rankdata(y))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--d1",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--indicator",choices=INDICATORS,default="learned_balance")
    ap.add_argument("--quantile",type=float,default=0.8)
    a=ap.parse_args()
    if not 0.5<a.quantile<1: raise ValueError("--quantile must be between 0.5 and 1")
    out=a.out
    if out.exists() and any(out.iterdir()): raise RuntimeError("Protected output directory")
    rows=read_csv_from_zip(a.d1)
    rows=[r for r in rows if int(r["iteration"])==0 and r["method"]=="learned"]
    for r in rows:
        for k in INDICATORS+TARGETS:
            r[k]=float(r[k])
    # Keep a single row per realization/configuration. At iteration zero the
    # three model metrics are independent candidate predictors; do not collapse models.
    valid=[r for r in rows if all(np.isfinite(r[k]) for k in INDICATORS+TARGETS)]
    if len(valid)<10: raise RuntimeError(f"Too few valid iteration-0 rows: {len(valid)}")
    summaries=[]
    for ind in INDICATORS:
        for target in TARGETS:
            summaries.append({"indicator":ind,"target":target,
                              "pearson":corr([r[ind] for r in valid],[r[target] for r in valid]),
                              "spearman":spearman([r[ind] for r in valid],[r[target] for r in valid]),
                              "n":len(valid)})
    # Grouped threshold audit: threshold is learned from the empirical indicator
    # distribution, while target severity is defined by its upper quantile.
    threshold=float(np.quantile([r[a.indicator] for r in valid],a.quantile))
    detection=[]
    for target in TARGETS:
        vals=np.array([r[target] for r in valid],float)
        sev=float(np.quantile(vals,a.quantile))
        pred=np.array([r[a.indicator]>=threshold for r in valid])
        truth=vals>=sev
        tp=int(np.sum(pred&truth)); fp=int(np.sum(pred&~truth))
        fn=int(np.sum(~pred&truth)); tn=int(np.sum(~pred&~truth))
        precision=tp/max(tp+fp,1); recall=tp/max(tp+fn,1)
        detection.append({"indicator":a.indicator,"target":target,
            "indicator_threshold":threshold,"target_severity_threshold":sev,
            "quantile":a.quantile,"tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "precision":precision,"recall":recall,
            "false_negative_rate":fn/max(fn+tp,1)})
    out.mkdir(parents=True,exist_ok=True)
    def write_csv(name,records):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write_csv("indicator_correlations.csv",summaries)
    write_csv("threshold_detection.csv",detection)
    # Per-configuration rows retained for later model/family stratification.
    keep=[]
    for r in valid:
        keep.append({k:r[k] for k in GROUP_KEYS+INDICATORS+TARGETS})
    write_csv("indicator_samples.csv",keep)
    for target in TARGETS:
        x=np.array([r[a.indicator] for r in valid]); y=np.array([r[target] for r in valid])
        fig,ax=plt.subplots()
        ax.scatter(x,y,s=12,alpha=.55)
        ax.set_xlabel(a.indicator); ax.set_ylabel(target)
        ax.set_title(f"Candidate indicator vs offline reference: {target}")
        fig.tight_layout(); fig.savefig(out/f"{target}_scatter.png",dpi=160); plt.close(fig)
    summary={
        "study":"EC04A3D2A residual indicator audit",
        "input":str(a.d1),"source_rows":len(rows),"valid_rows":len(valid),
        "iteration":0,"correction_method_filter":"learned",
        "candidate_indicator":a.indicator,"indicator_quantile":a.quantile,
        "numerical_pass":bool(len(valid)>=10),
        "scope":"Offline indicator validation using D1 oracle outcomes. Does not run FE correction or claim online speedup.",
        "interpretation_warning":"Correlation and threshold detection are exploratory. Use grouped/realization-level validation before selecting thresholds or claiming generalization.",
    }
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    with zipfile.ZipFile(out/"EC04A3D2A_results.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file() and f.suffix!=".zip": z.write(f,f.name)
    print(json.dumps(summary,indent=2))
    print("Outputs:",out.resolve())

if __name__=="__main__": main()
