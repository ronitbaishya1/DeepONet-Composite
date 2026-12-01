# PF_CZM_04C4_FRAME_SCHEDULE_AUDIT.py
# Abaqus Python / odbAccess read-only diagnostic.
#
# PURPOSE:
#   Determine whether the two previously flagged frames (161 and 502)
#   are separate frames from the PLY/contact and COH_ALL field-output
#   requests, rather than genuine missing cohesive history.
#
# WINDOWS PROJECT ROOT:
#   C:\Users\rrb225_lehigh\Pictures\ODBS
#
# EXPECTED ODB:
#   results\PF_CZM_04C1_K11\solver\PF04C_BASE_HR.odb
#
# EXPECTED CURRENT CANDIDATE INP:
#   results\PF_CZM_04C1_K11\models\PF04C_BASE_HR.inp
#
# RUN:
#   cd /d "C:\Users\rrb225_lehigh\Pictures\ODBS"
#   abaqus python scripts\PF_CZM_04C4_FRAME_SCHEDULE_AUDIT.py --root .
#
# OUTPUT:
#   results\PF_CZM_04C1_K11\diagnostics\
#       PF04C_BASE_HR_frame_schedule_audit.txt
#       PF04C_BASE_HR_frame_inventory.csv
#
# READ-ONLY: does not modify the ODB, INP, or solver files.

from __future__ import print_function
import argparse
import csv
import os
import re
import time
from collections import Counter

JOB = "PF04C_BASE_HR"
STEP_NAME = "D10P_R1_HEALTHY"
INSTANCE_PREFERRED = "PART-1-1"

FOCUS_TIMES = (0.016000038, 0.050000034)
FOCUS_TOL = 0.000025
PAIR_TOL = 0.000002

TRACKED_EXACT = set([
    "S", "LE", "SDEG", "MMIXDME", "NEEQ", "STATUS",
    "CPRESS", "CSHEAR1", "CSHEAR2"
])


def safe_mtime(path):
    if not os.path.isfile(path):
        return None
    return os.path.getmtime(path)


def fmt_time(value):
    try:
        return "%.12g" % float(value)
    except Exception:
        return str(value)


def read_inp_output_lines(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r") as stream:
        lines = stream.readlines()

    in_target_step = False
    in_field_output = False
    for i, line in enumerate(lines):
        s = line.strip()
        u = s.upper()

        if u.startswith("*STEP") and "NAME=" in u and STEP_NAME.upper() in u:
            in_target_step = True
        elif in_target_step and u.startswith("*END STEP"):
            in_target_step = False
            in_field_output = False

        if not in_target_step:
            continue

        if u.startswith("*OUTPUT"):
            in_field_output = "FIELD" in u
            rows.append((i + 1, s))
        elif u.startswith("*") and not u.startswith("**"):
            rows.append((i + 1, s))
        elif in_field_output and s and not s.startswith("**"):
            rows.append((i + 1, s))

    return rows


def discover_target_instance(odb):
    instances = odb.rootAssembly.instances
    candidates = []

    for name in instances.keys():
        inst = instances[name]
        counts = Counter()
        for element in inst.elements:
            counts[str(element.type)] += 1
        if counts.get("COH3D8", 0) > 0:
            candidates.append((name, counts))

    if INSTANCE_PREFERRED in instances:
        preferred = instances[INSTANCE_PREFERRED]
        preferred_counts = Counter(str(e.type) for e in preferred.elements)
        if preferred_counts.get("COH3D8", 0) > 0:
            return INSTANCE_PREFERRED, preferred_counts

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        raise RuntimeError("No assembly instance containing COH3D8 was found.")

    names = [x[0] for x in candidates]
    raise RuntimeError(
        "Multiple instances contain COH3D8. Set INSTANCE_PREFERRED explicitly. "
        "Candidates: " + ", ".join(names)
    )


def count_field_for_instance(field, instance_name, element_type_by_label):
    counts = Counter()
    total = 0
    no_element_label = 0

    for value in field.values:
        try:
            inst_name = value.instance.name
        except Exception:
            continue

        if inst_name != instance_name:
            continue

        total += 1
        try:
            label = int(value.elementLabel)
        except Exception:
            no_element_label += 1
            counts["NO_ELEMENT_LABEL"] += 1
            continue

        etype = element_type_by_label.get(label, "UNKNOWN_LABEL")
        counts[etype] += 1

    return total, counts, no_element_label


def relevant_field_keys(frame):
    result = []
    for key in frame.fieldOutputs.keys():
        upper = str(key).upper()
        if upper in TRACKED_EXACT or upper.startswith("DMICRT"):
            result.append(str(key))
    return sorted(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--odb", default=None)
    parser.add_argument("--inp", default=None)
    parser.add_argument("--step", default=STEP_NAME)
    args = parser.parse_args()

    root = os.path.abspath(args.root)

    odb_path = args.odb or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "solver", JOB + ".odb"
    )
    inp_path = args.inp or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "models", JOB + ".inp"
    )

    if not os.path.isfile(odb_path):
        raise RuntimeError("Production ODB not found: " + odb_path)

    lock_path = os.path.splitext(odb_path)[0] + ".lck"
    if os.path.exists(lock_path):
        raise RuntimeError(
            "ODB lock file exists. Close Abaqus/Viewer and rerun this read-only audit."
        )

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)

    report = []
    csv_rows = []

    try:
        if args.step not in odb.steps:
            raise RuntimeError(
                "Step not found: %s. Available steps: %s"
                % (args.step, list(odb.steps.keys()))
            )

        instance_name, type_counts = discover_target_instance(odb)
        instance = odb.rootAssembly.instances[instance_name]

        element_type_by_label = {}
        for element in instance.elements:
            element_type_by_label[int(element.label)] = str(element.type)

        coh_labels = set(
            int(e.label) for e in instance.elements if str(e.type) == "COH3D8"
        )
        solid_labels = set(
            int(e.label) for e in instance.elements if str(e.type) == "C3D8I"
        )

        report.append("PF-CZM-04C4 FRAME-SCHEDULE AUDIT")
        report.append("ODB: " + odb_path)
        report.append("INP CANDIDATE: " + inp_path)
        report.append("STEP: " + args.step)
        report.append("INSTANCE: " + instance_name)
        report.append("ELEMENT COUNTS: " + str(dict(type_counts)))
        report.append("COH3D8 ELEMENTS: %d" % len(coh_labels))
        report.append("C3D8I ELEMENTS: %d" % len(solid_labels))
        report.append("ODB MODIFIED: " + time.ctime(safe_mtime(odb_path)))
        if safe_mtime(inp_path) is not None:
            report.append("INP MODIFIED: " + time.ctime(safe_mtime(inp_path)))
            delta = safe_mtime(inp_path) - safe_mtime(odb_path)
            report.append("INP MINUS ODB MTIME (seconds): %.1f" % delta)
            if delta > 0:
                report.append(
                    "PROVENANCE WARNING: candidate INP is newer than ODB; "
                    "do not assume it is byte-for-byte the submitted deck."
                )
        else:
            report.append("INP CANDIDATE NOT FOUND.")
        report.append("")

        report.append("CANDIDATE INP OUTPUT REQUEST LINES")
        inp_rows = read_inp_output_lines(inp_path)
        if inp_rows:
            for line_no, line in inp_rows:
                report.append("L%05d  %s" % (line_no, line))
        else:
            report.append("No output lines found in the target step or INP unavailable.")
        report.append("")

        frames = odb.steps[args.step].frames
        report.append("TOTAL FRAMES: %d" % len(frames))
        report.append("")
        report.append("FRAME CLASSIFICATION:")
        report.append("  COH_PRESENT = at least one tracked field has COH3D8 values")
        report.append("  BULK_CONTACT_ONLY = solid S/LE and/or contact output, no cohesive values")
        report.append("  OTHER_OR_EMPTY = neither of the above")
        report.append("")

        for index, frame in enumerate(frames):
            try:
                frame_time = float(frame.frameValue)
            except Exception:
                frame_time = -1.0

            increment = getattr(frame, "incrementNumber", "")
            description = str(getattr(frame, "description", "")).replace(",", ";")
            keys = relevant_field_keys(frame)

            per_field = {}
            any_coh = False
            solid_s = 0
            solid_le = 0
            contact_total = 0

            for key in keys:
                field = frame.fieldOutputs[key]
                total, counts, no_label = count_field_for_instance(
                    field, instance_name, element_type_by_label
                )
                coh_count = counts.get("COH3D8", 0)
                solid_count = counts.get("C3D8I", 0)
                if coh_count > 0:
                    any_coh = True

                per_field[key] = {
                    "total": total,
                    "coh": coh_count,
                    "solid": solid_count,
                    "no_label": no_label,
                    "other": total - coh_count - solid_count
                }

                if key.upper() == "S":
                    solid_s = solid_count
                elif key.upper() == "LE":
                    solid_le = solid_count
                if key.upper().startswith("CPRESS") or key.upper().startswith("CSHEAR"):
                    contact_total += total

            if any_coh:
                classification = "COH_PRESENT"
            elif (solid_s > 0 or solid_le > 0 or contact_total > 0):
                classification = "BULK_CONTACT_ONLY"
            else:
                classification = "OTHER_OR_EMPTY"

            def get_count(field_name, kind):
                for actual in per_field:
                    if actual.upper() == field_name.upper():
                        return per_field[actual][kind]
                return 0

            dm_keys = [k for k in per_field if k.upper().startswith("DMICRT")]
            dm_summary = ";".join(
                "%s:C%d/S%d" % (
                    k, per_field[k]["coh"], per_field[k]["solid"]
                ) for k in dm_keys
            )

            row = {
                "frame_index": index,
                "time": fmt_time(frame_time),
                "increment": increment,
                "classification": classification,
                "field_keys": ";".join(keys),
                "S_COH": get_count("S", "coh"),
                "S_SOLID": get_count("S", "solid"),
                "LE_COH": get_count("LE", "coh"),
                "LE_SOLID": get_count("LE", "solid"),
                "SDEG_COH": get_count("SDEG", "coh"),
                "MMIXDME_COH": get_count("MMIXDME", "coh"),
                "NEEQ_COH": get_count("NEEQ", "coh"),
                "STATUS_COH": get_count("STATUS", "coh"),
                "DMICRT_fields": dm_summary,
                "contact_value_count": contact_total,
                "description": description
            }
            csv_rows.append(row)

        diagnostics_dir = os.path.join(
            root, "results", "PF_CZM_04C1_K11", "diagnostics"
        )
        if not os.path.isdir(diagnostics_dir):
            os.makedirs(diagnostics_dir)

        csv_path = os.path.join(
            diagnostics_dir, "PF04C_BASE_HR_frame_inventory.csv"
        )
        fieldnames = list(csv_rows[0].keys()) if csv_rows else []
        with open(csv_path, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)

        counts = Counter(row["classification"] for row in csv_rows)
        report.append("FRAME CLASSIFICATION COUNTS: " + str(dict(counts)))
        report.append("")

        report.append("FOCUS WINDOWS AROUND PREVIOUSLY FLAGGED TIMES")
        for target in FOCUS_TIMES:
            report.append("")
            report.append("--- TARGET TIME %.12g s ---" % target)
            selected = [
                row for row in csv_rows
                if abs(float(row["time"]) - target) <= FOCUS_TOL
            ]
            if not selected:
                report.append("No frames within +/- %.8g s." % FOCUS_TOL)
            for row in selected:
                report.append(
                    "frame=%s time=%s inc=%s class=%s "
                    "S(COH/SOLID)=%s/%s LE(COH/SOLID)=%s/%s "
                    "SDEG(COH)=%s STATUS(COH)=%s contact=%s fields=%s"
                    % (
                        row["frame_index"], row["time"], row["increment"],
                        row["classification"], row["S_COH"], row["S_SOLID"],
                        row["LE_COH"], row["LE_SOLID"], row["SDEG_COH"],
                        row["STATUS_COH"], row["contact_value_count"],
                        row["field_keys"]
                    )
                )

        report.append("")
        report.append("NEAR-DUPLICATE TIME PAIRS WITH DIFFERENT CLASSIFICATIONS")
        pairs = []
        for i in range(len(csv_rows)):
            ti = float(csv_rows[i]["time"])
            for j in range(i + 1, len(csv_rows)):
                tj = float(csv_rows[j]["time"])
                if tj - ti > PAIR_TOL:
                    break
                if abs(tj - ti) <= PAIR_TOL:
                    ci = csv_rows[i]["classification"]
                    cj = csv_rows[j]["classification"]
                    if ci != cj:
                        pairs.append((csv_rows[i], csv_rows[j]))
        if not pairs:
            report.append("No near-duplicate pairs found within %.8g s." % PAIR_TOL)
        else:
            for a, b in pairs:
                report.append(
                    "frame %s (%s, t=%s, inc=%s) <-> "
                    "frame %s (%s, t=%s, inc=%s)"
                    % (
                        a["frame_index"], a["classification"], a["time"], a["increment"],
                        b["frame_index"], b["classification"], b["time"], b["increment"]
                    )
                )

        report.append("")
        report.append("EXPECTED COHESIVE RECORD COUNTS FOR THIS MESH")
        report.append("COH3D8 integration-point variables: 576 x 4 = 2304 records.")
        report.append("COH3D8 whole-element STATUS: 576 records if available as element output.")
        report.append("Compare actual counts in the CSV; do not infer missing data from a")
        report.append("frame that belongs only to the PLY/contact field-output request.")
        report.append("")
        report.append("DECISION RULE")
        report.append("A. If the flagged times have a nearby COH_PRESENT frame containing the")
        report.append("   expected cohesive records, treat the bulk/contact-only frame as a")
        report.append("   separate output-request frame, not a missing cohesive sample.")
        report.append("B. If the scheduled cohesive output times themselves lack COH3D8 values,")
        report.append("   investigate the submitted deck and solver records before changing anything.")
        report.append("C. This audit does not interpolate, rewrite, or modify any results.")

        txt_path = os.path.join(
            diagnostics_dir, "PF04C_BASE_HR_frame_schedule_audit.txt"
        )
        with open(txt_path, "w") as stream:
            stream.write("\n".join(report) + "\n")

        print("\n".join(report))
        print("")
        print("TEXT REPORT: " + txt_path)
        print("FRAME CSV:   " + csv_path)

    finally:
        odb.close()


if __name__ == "__main__":
    main()
