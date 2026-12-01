"""Prepare and export signed Abaqus displacement probes on an R5H-B cut."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BASE = "H5C9I_D10P_R5H_B"
TAG = "H5C9I_D10P_R5H_C"
STEPS = {"S": 2.5e-7, "L": 1e-6}  # terminal vector-displacement RMS, mm
AMPLITUDE = re.compile(r"^\*AMPLITUDE, NAME=R5HB_N(\d+)_U([123]),", re.I)


def hash_input(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_zip(z, label):
    return json.loads(z.read(label + ".json"))


def put_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    pending.replace(path)


def seed_direction(cut, frozen, left_rf, right_rf):
    # Use the mean nodal residual from the last eight frames as a fixed spatial direction.
    raw = {}
    for node in cut:
        a, b = left_rf[-8:], right_rf[-8:]
        key = str(node)
        raw[node] = [0.0] * 3 if node in frozen else [
            sum(x[key][i] + y[key][i] for x, y in zip(a, b)) / len(a)
            for i in range(3)
        ]
    norm = math.sqrt(sum(x*x for row in raw.values() for x in row) / len(cut))
    if not math.isfinite(norm) or norm <= 1e-15:
        raise ValueError("No finite force mismatch to define the probe direction.")
    return {n: [x/norm for x in row] for n, row in raw.items()}


def ramp_factor(time, stop):
    start = .0065
    x = max(0., min(1., (time-start)/(stop-start)))
    return x*x*x*(10.-15.*x+6.*x*x)


def probe_input(original, direction, signed_step, times):
    out, changed = [], set()
    lines = original.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        match = AMPLITUDE.match(line)
        if not match:
            continue
        node, axis = map(int, match.groups())
        key = (node, axis)
        if node not in direction or key in changed:
            raise ValueError("Unexpected probe amplitude " + line)
        changed.add(key)
        n_pairs = 0
        while i < len(lines) and not lines[i].lstrip().startswith("*"):
            parts = [x.strip() for x in lines[i].split(",") if x.strip()]
            if len(parts) % 2:
                raise ValueError("Incomplete time and amplitude pair: " + lines[i])
            for j in range(0, len(parts), 2):
                t, val = map(float, parts[j:j+2])
                if n_pairs >= len(times) or abs(times[n_pairs]-t) > 1e-9:
                    raise ValueError("Probe input frame times differ from the R5H-B bundle.")
                shift = signed_step * ramp_factor(t, times[-1]) * direction[node][axis-1]
                if shift:
                    parts[j+1] = "{:.12g}".format(val + shift)
                n_pairs += 1
            out.append(", ".join(parts))
            i += 1
        if n_pairs != len(times):
            raise ValueError("Missing amplitude samples for node {}".format(node))
    if len(changed) != 3 * len(direction):
        raise ValueError("Missing R5H-B cut amplitude curves.")
    return "\n".join(out) + "\n"


def build(root, variant):
    baseline_bundle = root / "results" / BASE / "R5HB_K11_exports.zip"
    old_models = root / (BASE + "_MODELS")
    out = root / "results" / TAG / variant
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)
    (out / "solver").mkdir(exist_ok=True)
    with ZipFile(baseline_bundle) as z:
        base = read_zip(z, "R5HB_K11_manifest")
        part = base["variants"][variant]
        ref = {role: read_zip(z, "R5HB_K11_{}_{}".format(variant, role))
               for role in ("LOCAL", "EXTERIOR")}
    cut = part["cut"]
    times = base["times_s"]
    direction = seed_direction(cut, set(part["baseline_frozen_nodes"]),
                               ref["LOCAL"]["rf"], ref["EXTERIOR"]["rf"])
    proposed = {}
    for role in ("LOCAL", "EXTERIOR"):
        base_job = "R5HB_K11_{}_{}".format(variant, role)
        original = old_models / (base_job + ".inp")
        if hash_input(original) != base["runs"][base_job]["deck_sha256"]:
            raise ValueError("R5H-B input does not match the solved deck: " + str(original))
        data = original.read_text()
        for size, step in STEPS.items():
            for sign, multiplier in (("P", 1), ("M", -1)):
                job = "R5HC_{}{}_{}".format(size, sign, role)
                revised = probe_input(data, direction, multiplier * step, times)
                new = models / (job + ".inp")
                if new.exists() and new.read_text() != revised:
                    raise ValueError("Existing probe deck differs: " + str(new))
                proposed[job] = (new, revised)
    hashes = {}
    for job, (path, revised) in proposed.items():
        if not path.exists():
            pending = path.with_suffix(".tmp")
            pending.write_text(revised)
            pending.replace(path)
        hashes[job] = hash_input(path)
    put_json(out / "R5HC_K11_plan.json", dict(
        case="K11", variant=variant, cut=cut, cut_xyz_mm=part["cut_xy"],
        frozen=part["baseline_frozen_nodes"], times_s=times, step_rms_mm=STEPS,
        direction=direction, input_sha256=hashes,
        reference_command_u=part["reference_u"],
        baseline={role: {key: run[key] for key in ("u", "rf")}
                  for role, run in ref.items()}
    ))
    print("Prepared", len(hashes), "inputs:", models)


def nodal(frame, name, cut):
    result = {}
    for v in frame.fieldOutputs[name].values:
        n = getattr(v, "nodeLabel", None)
        if n not in cut:
            continue
        data = v.dataDouble if str(v.precision) == "DOUBLE_PRECISION" else v.data
        vec = tuple(float(x) for x in data)
        if n in result or len(vec) != 3 or not all(math.isfinite(x) for x in vec):
            raise ValueError("Invalid or duplicate {} value at {}".format(name, n))
        result[n] = vec
    if set(result) != cut:
        raise ValueError("Missing {} at nodes {}".format(name, sorted(cut-result.keys())[:8]))
    return result


def export(root, variant):
    from odbAccess import openOdb

    out = root / "results" / TAG / variant
    plan_path = out / "R5HC_K11_plan.json"
    plan = json.loads(plan_path.read_text())
    cut = set(plan["cut"])
    final = out / ("R5HC_K11_{}_exports.zip".format(variant))
    staged = final.with_suffix(".tmp")
    with ZipFile(staged, "w", ZIP_DEFLATED) as z:
        z.write(plan_path, plan_path.name)
        for job, digest in plan["input_sha256"].items():
            if hash_input(out / "models" / (job + ".inp")) != digest:
                raise ValueError("Probe deck changed: " + job)
            stat = (out / "solver" / (job + ".sta")).read_text(errors="replace").upper()
            if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" not in stat:
                raise ValueError("Solver did not finish " + job)
            if ("DECOMPOSED INTO 4 DOMAINS" not in stat or
                    "SINGLE PRECISION PACKAGE AND EXPLICIT EXECUTABLES" not in stat):
                raise ValueError("Use the R5H-B four-domain single-precision setup: " + job)
            odb = openOdb(path=str(out / "solver" / (job + ".odb")), readOnly=True)
            try:
                frames = odb.steps["R5HB_REPLAY"].frames
                times = [float(fr.frameValue) for fr in frames]
                expected = plan["times_s"]
                if len(times) != len(expected) or any(abs(a-b)>2e-7 for a,b in zip(times,expected)):
                    raise ValueError("Probe and baseline frame times differ: " + job)
                fields = {"u": [nodal(fr, "U", cut) for fr in frames],
                          "rf": [nodal(fr, "RF", cut) for fr in frames]}
                z.writestr(job + ".json", json.dumps(fields, separators=(",", ":")))
            finally:
                odb.close()
            print("Exported", job)
    staged.replace(final)
    print("Copy this ZIP to Mac:", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "export"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--variant", choices=("FIXED", "GRAPH"), default="FIXED")
    args = p.parse_args()
    (build if args.mode == "build" else export)(args.root.resolve(), args.variant)
