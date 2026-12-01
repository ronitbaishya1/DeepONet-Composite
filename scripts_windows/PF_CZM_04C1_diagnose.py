# Diagnose incomplete cohesive stress field output in PF04C_BASE_HR.ODB
# Run from C:\Users\rrb225_lehigh\Pictures\ODBS:
# abaqus python scripts\PF_CZM_04C1_diagnose.py --root .
import argparse, json, traceback
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

FIELDS = ("S", "LE", "SDEG", "DMICRTMAXVAL", "DMICRT", "MMIXDME", "NEEQ", "STATUS")

def get_inst(odb, mesh):
    expected = {int(k): list(map(int, v)) for k, v in mesh["coh_connectivity"].items()}
    found = []
    for inst in odb.rootAssembly.instances.values():
        conn = {int(e.label): list(map(int, e.connectivity))
                for e in inst.elements if e.type == "COH3D8"}
        if conn == expected:
            found.append(inst)
    if len(found) != 1:
        raise RuntimeError("Expected exactly one matching COH3D8 instance; found %d" % len(found))
    return found[0], set(expected)

def field_summary(frame, inst, expected, name):
    if name not in frame.fieldOutputs:
        return {"present": False}
    f0 = frame.fieldOutputs[name]
    out = {"present": True, "componentLabels": list(f0.componentLabels)}
    try:
        f1 = f0.getSubset(region=inst)
        out["instance_values"] = len(f1.values)
        try:
            f2 = f1.getSubset(elementType="COH3D8")
            vals = f2.values
            out["coh_values"] = len(vals)
            counts = Counter()
            positions = Counter()
            types = Counter()
            for v in vals:
                el = int(v.elementLabel)
                if el in expected:
                    counts[el] += 1
                    positions[str(v.position)] += 1
                    types[str(getattr(v, "elementType", "unknown"))] += 1
            missing = sorted(expected - set(counts))
            non4 = sorted((el, n) for el, n in counts.items() if n != 4)
            out["unique_cohesive_elements"] = len(counts)
            out["missing_count"] = len(missing)
            out["missing_first_30"] = missing[:30]
            out["non4_count"] = len(non4)
            out["non4_first_30"] = non4[:30]
            out["position_counts"] = dict(positions)
            out["element_type_counts"] = dict(types)
            out["min_ip_values_per_element"] = min(counts.values()) if counts else 0
            out["max_ip_values_per_element"] = max(counts.values()) if counts else 0
        except Exception as e:
            out["subset_error"] = repr(e)
    except Exception as e:
        out["region_error"] = repr(e)
    # Also inspect values from the field without elementType filtering.
    try:
        raw = f0.getSubset(region=inst).values
        raw_counts = Counter(int(v.elementLabel) for v in raw
                             if int(v.elementLabel) in expected)
        out["raw_instance_unique_elements"] = len(raw_counts)
        out["raw_instance_missing_count"] = len(expected - set(raw_counts))
        out["raw_instance_missing_first_30"] = sorted(expected-set(raw_counts))[:30]
    except Exception as e:
        out["raw_instance_error"] = repr(e)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--job", default="PF04C_BASE_HR")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    base = root / "results" / "PF_CZM_04C1_K11"
    modeldir = base / "models"
    solver = base / "solver"
    plan = json.loads((modeldir / "plan.json").read_text())
    spec = plan["jobs"][a.job]
    mesh = plan["mesh"][str(spec["nz"])]
    odb_path = solver / (a.job + ".odb")
    if not odb_path.is_file():
        raise RuntimeError("ODB not found: " + str(odb_path))
    if (solver / (a.job + ".lck")).exists():
        raise RuntimeError("ODB is locked. Close Abaqus/Viewer before diagnosis.")
    from odbAccess import openOdb
    odb = openOdb(path=str(odb_path), readOnly=True)
    report = []
    try:
        inst, expected = get_inst(odb, mesh)
        step = odb.steps[spec["step"]]
        frames = step.frames
        report.append("JOB: %s" % a.job)
        report.append("ODB: %s" % odb_path)
        report.append("INSTANCE: %s" % inst.name)
        report.append("EXPECTED COHESIVE ELEMENTS: %d" % len(expected))
        report.append("FRAMES: %d; TIME RANGE: %.9g to %.9g s" %
                      (len(frames), float(frames[0].frameValue), float(frames[-1].frameValue)))
        report.append("")
        bad_frames = defaultdict(list)
        key_frames = sorted(set([0, 1, 50, 99, 100, 101, 102, len(frames)-1]))
        for i, frame in enumerate(frames):
            # Full scan of all cohesive field output coverage.
            for name in FIELDS:
                s = field_summary(frame, inst, expected, name)
                if s.get("present") and s.get("missing_count", 0):
                    bad_frames[name].append((i, float(frame.frameValue), s["missing_count"],
                                             s["missing_first_30"], s["non4_first_30"]))
            if i in key_frames:
                report.append("FRAME %d TIME %.9g s" % (i, float(frame.frameValue)))
                for name in FIELDS:
                    s = field_summary(frame, inst, expected, name)
                    report.append("  %s: %s" % (name, json.dumps(s, sort_keys=True)))
                report.append("")
        report.append("FULL SCAN SUMMARY")
        for name in FIELDS:
            rows = bad_frames.get(name, [])
            report.append("%s: frames with missing element coverage = %d" % (name, len(rows)))
            if rows:
                report.append("  first bad frame: index=%d time=%.9g s missing=%d labels=%s" %
                              (rows[0][0], rows[0][1], rows[0][2], rows[0][3]))
                report.append("  last bad frame: index=%d time=%.9g s missing=%d labels=%s" %
                              (rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][3]))
        outdir = base / "diagnostics"
        outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / "PF04C_BASE_HR_field_coverage.txt"
        out.write_text("\n".join(report))
        print("\n".join(report))
        print("\nDIAGNOSTIC REPORT SAVED:", out)
    finally:
        odb.close()

if __name__ == "__main__":
    main()
