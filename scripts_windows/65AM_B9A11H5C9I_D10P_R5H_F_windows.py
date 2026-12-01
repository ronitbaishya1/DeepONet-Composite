"""Build and export repeatability and amplitude-scaling jobs for the fixed K11 cut."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

previous = importlib.import_module("65AM_B9A11H5C9I_D10P_R5H_E_windows")
TAG = "H5C9I_D10P_R5H_F"
REPEATS = ("BASE_R", "MIX_R")
LARGER = ("A2", "B2", "MIX2")


def read(z, key):
    return json.loads(z.read(key + ".json"))


def build(root):
    source_b = root/"results"/"H5C9I_D10P_R5H_B"/"R5HB_K11_exports.zip"
    source_e = root/"results"/"H5C9I_D10P_R5H_E"/"FIXED"
    with ZipFile(source_b) as z:
        b = read(z, "R5HB_K11_manifest")
    source_c = root/"results"/"H5C9I_D10P_R5H_C"/"FIXED"/"R5HC_K11_FIXED_exports.zip"
    with ZipFile(source_c) as z:
        c = read(z, "R5HC_K11_plan")
    with ZipFile(source_e/"R5HE_K11_FIXED_exports.zip") as z:
        e = read(z, "R5HE_K11_plan")
    cut = e["cut"]
    fixed_b = b["variants"]["FIXED"]
    if (e["case"] != "K11" or e["variant"] != "FIXED" or b["case"] != "K11"
        or cut != fixed_b["cut"] or e["times_s"] != b["times_s"]
        or e["reference_command_u"] != fixed_b["reference_u"]
        or c["cut"] != cut or c["times_s"] != e["times_s"]
        or c["reference_command_u"] != e["reference_command_u"]):
        raise ValueError("The R5H-B and R5H-E archives describe different K11 runs.")
    original_mix = [float(x) for x in e["probe_coefficients_mm"]["MIX"]]
    a_step, b_step = original_mix
    if (not a_step < 0. < b_step or e["probe_coefficients_mm"]["BP"] != [0., b_step]
            or a_step != -float(c["step_rms_mm"]["S"])):
        raise ValueError("Unexpected pure or mixed R5H-E amplitude.")
    a_small = {n: [a_step*v for v in c["direction"][str(n)]] for n in cut}
    b_small = {n: [b_step*v for v in e["b_direction"][str(n)]] for n in cut}
    out = root/"results"/TAG/"FIXED"
    models = out/"models"
    models.mkdir(parents=True, exist_ok=True)
    (out/"solver").mkdir(exist_ok=True)
    planned = {}
    command_shape = {}
    for side in previous.ROLES:
        mix_job = "R5HE_MIX_" + side
        mix_path = source_e/"models"/(mix_job+".inp")
        mix_text = mix_path.read_text()
        if previous.digest(mix_path) != e["input_sha256"][mix_job]:
            raise ValueError("R5H-E deck differs from the solved input: " + str(mix_path))
        zero = {n: [0.,0.,0.] for n in cut}
        nominal = e["reference_command_u"]
        t = e["times_s"]
        base_text = previous.make_input(mix_text, t, nominal, zero, zero, (0.,0.))
        baseline_hash = hashlib.sha256(base_text.encode("utf-8")).hexdigest()
        if baseline_hash != b["runs"]["R5HB_K11_FIXED_"+side]["deck_sha256"]:
            raise ValueError("Reconstructed baseline does not reproduce the original R5H-B deck.")
        mix = {n: [a_small[n][i]+b_small[n][i] for i in range(3)] for n in cut}
        if previous.make_input(mix_text,t,nominal,a_small,b_small,(1.,1.)) != mix_text:
            raise ValueError("Reconstructed mixed command differs from the original R5H-E deck.")
        flows = {"BASE_R": (zero,base_text), "MIX_R": (mix,mix_text),
                 "A2": ({n: [2*v for v in a_small[n]] for n in cut},None),
                 "B2": ({n: [2*v for v in b_small[n]] for n in cut},None),
                 "MIX2": ({n: [2*(a_small[n][i]+b_small[n][i]) for i in range(3)]
                           for n in cut},None)}
        for trial, (delta, data) in flows.items():
            if data is None:
                data = previous.make_input(mix_text,t,nominal,delta,zero,(1.,0.))
            path = models/("R5HF_{}_{}.inp".format(trial,side))
            if path.exists() and path.read_text() != data:
                raise ValueError("Existing R5H-F deck differs: " + str(path))
            planned[path] = data
            command_shape[trial] = delta

    for path, data in planned.items():
        if not path.exists():
            previous.put_text(path, data)
    plan = dict(case="K11", variant="FIXED", nodes=cut, times_s=e["times_s"],
                xyz_mm=e["cut_xyz_mm"], frozen=e["frozen"], command_terminal_mm=command_shape,
                original_coefficients_mm=original_mix, larger_scale=2,
                input_sha256={p.stem: previous.digest(p) for p in planned})
    previous.put_text(out/"R5HF_K11_plan.json", json.dumps(plan,separators=(",",":"))+"\n")
    print("Baseline and mixed repeat decks match the already solved inputs.")
    print("Prepared",len(planned),"decks:",models)


def export(root, phase):
    from odbAccess import openOdb

    out = root/"results"/TAG/"FIXED"
    plan_path = out/"R5HF_K11_plan.json"
    plan = json.loads(plan_path.read_text())
    nodes = set(plan["nodes"])
    rounds = REPEATS if phase=="repeat" else REPEATS+LARGER
    name = out/"R5HF_K11_{}_exports.zip".format(phase.upper())
    tmp = name.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        z.write(plan_path,plan_path.name)
        for trial in rounds:
            for side in previous.ROLES:
                job = "R5HF_{}_{}".format(trial,side)
                if previous.digest(out/"models"/(job+".inp")) != plan["input_sha256"][job]:
                    raise ValueError("Input deck changed: " + job)
                status = (out/"solver"/(job+".sta")).read_text(errors="replace").upper()
                required = ("THE ANALYSIS HAS COMPLETED SUCCESSFULLY", "DECOMPOSED INTO 4 DOMAINS",
                            "SINGLE PRECISION PACKAGE AND EXPLICIT EXECUTABLES")
                if any(word not in status for word in required):
                    raise ValueError("Job status or solver settings failed validation: " + job)
                odb = openOdb(path=str(out/"solver"/(job+".odb")),readOnly=True)
                try:
                    frames = odb.steps["R5HB_REPLAY"].frames
                    times = [float(fr.frameValue) for fr in frames]
                    expected = plan["times_s"]
                    if len(times)!=len(expected) or any(abs(a-b)>2e-7 for a,b in zip(times,expected)):
                        raise ValueError("Unexpected probe time samples: " + job)
                    fields = {key.lower(): [previous.nodal(fr,key,nodes) for fr in frames]
                              for key in ("U","RF")}
                    z.writestr(job+".json",json.dumps(fields,separators=(",",":")))
                finally:
                    odb.close()
                print("Exported",job)
    tmp.replace(name)
    print("Copy to Mac:",name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("build","export"))
    parser.add_argument("--phase",choices=("repeat","all"),default="repeat")
    parser.add_argument("--root",type=Path,default=Path("."))
    args = parser.parse_args()
    if args.mode=="build":
        build(args.root.resolve())
    else:
        export(args.root.resolve(),args.phase)
