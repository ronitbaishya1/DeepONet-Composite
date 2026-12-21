#!/usr/bin/env python3
"""EC04A3D3A2 source audit: trace dataset feature/operator definitions.

Scans project Python source files for definitions/usages of selected dataset
keys and mechanics terms. It does not execute project code or modify sources.
"""
from pathlib import Path
import argparse, re, json

TERMS = [
    "material_parameters", "features", "C_over_ref", "probes", "reactions",
    "K_c", "Q", "S", "R", "E", "A", "L", "paired", "side",
    "ply", "orientation", "connectivity", "coordinates", "displacement",
    "strain", "stress", "traction", "cohesive", "interface",
    "np.savez", "savez_compressed", "operator_audit"
]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("."))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--context",type=int,default=3)
    a=ap.parse_args()
    root=a.root.resolve()
    hits=[]
    for f in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in f.parts): continue
        try: lines=f.read_text(encoding="utf-8",errors="replace").splitlines()
        except Exception: continue
        matched=[]
        for i,line in enumerate(lines):
            found=[t for t in TERMS if re.search(r"(?<![A-Za-z0-9_])"+re.escape(t)+r"(?![A-Za-z0-9_])",line)]
            if found:
                lo=max(0,i-a.context); hi=min(len(lines),i+a.context+1)
                matched.append({"line":i+1,"terms":found,
                                "context":[{"line":j+1,"text":lines[j]} for j in range(lo,hi)]})
        if matched:
            hits.append({"file":str(f.relative_to(root)),"matches":matched})
    report={"study":"EC04A3D3A2 source provenance audit",
            "root":str(root),"files_with_matches":len(hits),
            "terms":TERMS,"matches":hits}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    md=["# EC04A3D3A2 — Source provenance audit\n",
        f"\nFiles with matches: {len(hits)}\n"]
    for item in hits:
        md.append(f"\n## `{item['file']}`\n")
        for m in item["matches"]:
            md.append(f"\n### Line {m['line']} — {', '.join(m['terms'])}\n")
            for c in m["context"]:
                md.append(f"- L{c['line']}: `{c['text']}`\n")
    a.out.with_suffix(".md").write_text("".join(md))
    print("Source audit complete")
    print("Files with matches:",len(hits))
    print("JSON:",a.out)
    print("Markdown:",a.out.with_suffix(".md"))
if __name__=="__main__": main()
