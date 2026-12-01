"""Build and export the second-direction and mixed K11 Abaqus probes."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BASE = "H5C9I_D10P_R5H_C"
TAG = "H5C9I_D10P_R5H_E"
ROLES = ("LOCAL", "EXTERIOR")
AMPLITUDE = re.compile(r"^\*AMPLITUDE, NAME=R5HB_N(\d+)_U([123]),", re.I)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rms(direction):
    return math.sqrt(sum(v*v for row in direction.values() for v in row) / len(direction))


def dot(a, b):
    return sum(x*y for n in a for x, y in zip(a[n], b[n]))


def direction_b(cut, xyz, frozen, direction_a):
    eligible = {n for n in cut if abs(xyz[n][0]-9.0) < 1e-6 and n not in frozen}
    seed = {n: [0., float(n in eligible), 0.] for n in cut}
    vertical_a = {n: [0., direction_a[n][1] if n in eligible else 0., 0.] for n in cut}
    denom = dot(vertical_a, vertical_a)
    scale = dot(seed, vertical_a)/denom if denom > 0 else 0.
    b = {n: [0., seed[n][1]-scale*vertical_a[n][1], 0.] for n in cut}
    norm = rms(b)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Could not form an independent vertical cut direction.")
    b = {n: [v/norm for v in row] for n, row in b.items()}
    cosine = dot(direction_a, b) / math.sqrt(dot(direction_a, direction_a)*dot(b, b))
    if abs(cosine) > 1e-10:
        raise ValueError("The two command directions are not orthogonal.")
    return b, sorted(eligible), cosine


def ramp(t, last):
    x = max(0., min(1., (t-.0065)/(last-.0065)))
    return x*x*x*(10.-15.*x+6.*x*x)


def make_input(text, times, baseline, a, b, coeff):
    lines = text.splitlines()
    result, visited = [], set()
    i = 0
    for_shift = [ramp(t, times[-1]) for t in times]
    while i < len(lines):
        header = lines[i]
        i += 1
        result.append(header)
        found = AMPLITUDE.match(header)
        if found is None:
            continue
        node, dof = map(int, found.groups())
        if node not in a or (node, dof) in visited:
            raise ValueError("Unexpected amplitude in source deck: " + header)
        visited.add((node, dof))
        k = dof - 1
        delta = coeff[0]*a[node][k] + coeff[1]*b[node][k]
        frame = 0
        while i < len(lines) and not lines[i].lstrip().startswith("*"):
            cells = [c.strip() for c in lines[i].split(",") if c.strip()]
            if len(cells) % 2:
                raise ValueError("Malformed displacement amplitude row.")
            for j in range(0, len(cells), 2):
                if frame >= len(times) or abs(float(cells[j])-times[frame]) > 1e-9:
                    raise ValueError("K11 amplitude frames differ from the R5H-C plan.")
                val = baseline[frame][str(node)][k] + for_shift[frame]*delta
                cells[j+1] = "{:.12g}".format(val)
                frame += 1
            result.append(", ".join(cells))
            i += 1
        if frame != len(times):
            raise ValueError("Wrong number of samples in " + header)
    if len(visited) != len(a)*3:
        raise ValueError("A cut boundary amplitude is missing in the R5H-C input.")
    return "\n".join(result) + "\n"


def put_text(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def build(root):
    source = root / "results" / BASE / "FIXED"
    with ZipFile(source/"R5HC_K11_FIXED_exports.zip") as z:
        base = json.loads(z.read("R5HC_K11_plan.json"))
    if base["variant"] != "FIXED" or base["case"] != "K11":
        raise ValueError("Expected the fixed-cut K11 R5H-C export.")
    cut = base["cut"]
    xyz = {n: base["cut_xyz_mm"][str(n)] for n in cut}
    a = {n: base["direction"][str(n)] for n in cut}
    frozen = set(base["frozen"])
    if abs(rms(a)-1.) > 1e-10 or any(any(a[n]) for n in frozen):
        raise ValueError("The first direction is not the normalized R5H-C direction.")
    b, active_right, cosine = direction_b(cut, xyz, frozen, a)
    step = float(base["step_rms_mm"]["S"])
    combos = {"BP": [0., step], "BM": [0., -step], "MIX": [-step, step]}
    out = root / "results" / TAG / "FIXED"
    models = out/"models"
    models.mkdir(parents=True, exist_ok=True)
    (out/"solver").mkdir(exist_ok=True)
    pending = {}
    for role in ROLES:
        name = "R5HC_LP_" + role
        path = source/"models"/(name+".inp")
        if digest(path) != base["input_sha256"][name]:
            raise ValueError("Source deck differs from the completed R5H-C job: " + str(path))
        text = path.read_text()
        for probe, weights in combos.items():
            job = "R5HE_{}_{}".format(probe, role)
            data = make_input(text, base["times_s"], base["reference_command_u"], a, b, weights)
            target = models/(job+".inp")
            if target.exists() and target.read_text() != data:
                raise ValueError("Existing R5H-E deck differs: " + str(target))
            pending[job] = (target, data)
    for target, data in pending.values():
        if not target.exists():
            put_text(target, data)
    plan = dict(case="K11", variant="FIXED", cut=cut, times_s=base["times_s"],
                cut_xyz_mm=xyz, frozen=sorted(frozen), active_right=active_right,
                b_direction=b, a_b_cosine=cosine, probe_coefficients_mm=combos,
                first_direction_small_step_mm=step,
                first_direction_large_step_mm=base["step_rms_mm"]["L"],
                reference_command_u=base["reference_command_u"],
                input_sha256={name: digest(path) for name, (path, _) in pending.items()})
    put_text(out/"R5HE_K11_plan.json", json.dumps(plan, separators=(",", ":"))+"\n")
    print("Vertical mode: {} active right-cut nodes, A/B cosine {:.3g}".format(len(active_right), cosine))
    print("Prepared", len(pending), "inputs:", models)


def nodal(frame, field, cut):
    result = {}
    for value in frame.fieldOutputs[field].values:
        n = getattr(value, "nodeLabel", None)
        if n not in cut:
            continue
        v = value.dataDouble if str(value.precision) == "DOUBLE_PRECISION" else value.data
        row = [float(x) for x in v]
        if n in result or len(row) != 3 or not all(math.isfinite(x) for x in row):
            raise ValueError("Invalid or duplicate {} at node {}".format(field, n))
        result[n] = row
    if set(result) != cut:
        raise ValueError("Missing {} on the K11 cut.".format(field))
    return result


def export(root):
    from odbAccess import openOdb

    out = root / "results" / TAG / "FIXED"
    plan_path = out/"R5HE_K11_plan.json"
    plan = json.loads(plan_path.read_text())
    cut = set(plan["cut"])
    final = out/"R5HE_K11_FIXED_exports.zip"
    tmp = final.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        z.write(plan_path, plan_path.name)
        for name, expected in plan["input_sha256"].items():
            if digest(out/"models"/(name+".inp")) != expected:
                raise ValueError("Probe deck changed: " + name)
            stat = (out/"solver"/(name+".sta")).read_text(errors="replace").upper()
            if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" not in stat:
                raise ValueError("Abaqus solve did not finish: " + name)
            if ("DECOMPOSED INTO 4 DOMAINS" not in stat or
                    "SINGLE PRECISION PACKAGE AND EXPLICIT EXECUTABLES" not in stat):
                raise ValueError("Probe setup differs from the R5H-C Abaqus setup: " + name)
            odb = openOdb(path=str(out/"solver"/(name+".odb")), readOnly=True)
            try:
                frames = odb.steps["R5HB_REPLAY"].frames
                times = [float(f.frameValue) for f in frames]
                expected_times = plan["times_s"]
                if len(times) != len(expected_times) or any(
                        abs(a-b)>2e-7 for a,b in zip(times, expected_times)):
                    raise ValueError("Probe frames differ from R5H-C: " + name)
                fields = dict(u=[nodal(f, "U", cut) for f in frames],
                              rf=[nodal(f, "RF", cut) for f in frames])
                z.writestr(name+".json", json.dumps(fields, separators=(",", ":")))
            finally:
                odb.close()
            print("Exported", name)
    tmp.replace(final)
    print("Copy to Mac:", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("build", "export"))
    p.add_argument("--root", type=Path, default=Path("."))
    args = p.parse_args()
    (build if args.mode == "build" else export)(args.root.resolve())
