# Read-only frame/STATUS audit for PF04C_BASE_HR.ODB
# Does not modify the ODB and does not rerun Abaqus.
#
# Run from:
# C:\Users\rrb225_lehigh\Pictures\ODBS
#
# Command:
# abaqus python scripts\PF_CZM_04C1_frame_gap_audit.py --root .
#
# The audit examines the two anomalous frames and their neighbors:
# 159-163 and 499-504.

import argparse
import json
import os
from collections import Counter

JOB = "PF04C_BASE_HR"
INSTANCE_NAME = "PART-1-1"
FIELD_NAMES = (
    "S", "LE", "SDEG", "DMICRTMAXVAL",
    "MMIXDME", "NEEQ", "STATUS"
)
FOCUS_FRAMES = (159, 160, 161, 162, 163,
                499, 500, 501, 502, 503, 504)


def get_instance_name(value):
    try:
        return value.instance.name
    except Exception:
        return "<NO_INSTANCE>"


def scalar_value(data):
    try:
        if isinstance(data, (tuple, list)):
            if len(data) == 1:
                return float(data[0])
            return None
        return float(data)
    except Exception:
        return None


def inspect_field(field, instance_name, cohesive_labels):
    values = field.values
    instance_counts = Counter()
    position_counts = Counter()
    target_counts = Counter()
    per_element = Counter()
    status_counts = Counter()
    status_samples = []

    for value in values:
        v_instance = get_instance_name(value)
        instance_counts[v_instance] += 1

        try:
            position_counts[str(value.position)] += 1
        except Exception:
            position_counts["<UNKNOWN>"] += 1

        try:
            label = int(value.elementLabel)
        except Exception:
            continue

        if v_instance != instance_name or label not in cohesive_labels:
            continue

        target_counts[label] += 1

        if field.name == "STATUS":
            val = scalar_value(value.data)
            if val is not None:
                status_counts[round(val, 8)] += 1
                if len(status_samples) < 20:
                    status_samples.append((label, val))

    target_unique = len(target_counts)
    missing = sorted(cohesive_labels - set(target_counts.keys()))
    non4 = sorted((label, count) for label, count in target_counts.items()
                  if count != 4)

    result = {
        "total_field_values": len(values),
        "values_by_instance": dict(instance_counts),
        "position_counts_all_instances": dict(position_counts),
        "target_cohesive_value_count": sum(target_counts.values()),
        "target_cohesive_unique_elements": target_unique,
        "target_cohesive_missing_elements": len(missing),
        "target_cohesive_missing_first_20": missing[:20],
        "target_cohesive_non4_count": len(non4),
        "target_cohesive_non4_first_20": non4[:20],
    }

    if field.name == "STATUS":
        result["status_value_distribution"] = dict(status_counts)
        result["status_sample_element_value_pairs"] = status_samples

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    result_dir = os.path.join(root, "results", "PF_CZM_04C1_K11")
    solver_dir = os.path.join(result_dir, "solver")
    models_dir = os.path.join(result_dir, "models")
    diagnostics_dir = os.path.join(result_dir, "diagnostics")

    plan_path = os.path.join(models_dir, "plan.json")
    odb_path = os.path.join(solver_dir, JOB + ".odb")

    if not os.path.isfile(plan_path):
        raise RuntimeError("Missing plan file: " + plan_path)
    if not os.path.isfile(odb_path):
        raise RuntimeError("Missing ODB: " + odb_path)
    if os.path.exists(os.path.join(solver_dir, JOB + ".lck")):
        raise RuntimeError("ODB lock exists. Close Abaqus/Viewer before auditing.")

    with open(plan_path, "r") as stream:
        plan = json.load(stream)

    spec = plan["jobs"][JOB]
    step_name = spec["step"]

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)
    report = []

    try:
        if INSTANCE_NAME not in odb.rootAssembly.instances:
            raise RuntimeError(
                "Instance %s not found. Available instances: %s"
                % (INSTANCE_NAME, list(odb.rootAssembly.instances.keys()))
            )

        inst = odb.rootAssembly.instances[INSTANCE_NAME]
        cohesive_labels = set(
            int(element.label) for element in inst.elements
            if element.type == "COH3D8"
        )

        if not cohesive_labels:
            raise RuntimeError("No COH3D8 elements found in " + INSTANCE_NAME)

        frames = odb.steps[step_name].frames

        report.append("JOB: " + JOB)
        report.append("ODB: " + odb_path)
        report.append("STEP: " + step_name)
        report.append("INSTANCE: " + INSTANCE_NAME)
        report.append("COH3D8 ELEMENT COUNT: %d" % len(cohesive_labels))
        report.append("FRAME COUNT: %d" % len(frames))
        report.append("")

        for index in FOCUS_FRAMES:
            if index >= len(frames):
                continue

            frame = frames[index]
            report.append("=" * 78)
            report.append(
                "FRAME %d | TIME %.12g s | %.9f ms"
                % (index, float(frame.frameValue),
                   float(frame.frameValue) * 1000.0)
            )

            try:
                report.append("INCREMENT NUMBER: %s" % frame.incrementNumber)
            except Exception:
                report.append("INCREMENT NUMBER: unavailable")

            try:
                report.append("DESCRIPTION: %r" % frame.description)
            except Exception:
                report.append("DESCRIPTION: unavailable")

            field_names = sorted(list(frame.fieldOutputs.keys()))
            report.append("FIELD OUTPUT KEYS: " + ", ".join(field_names))

            for field_name in FIELD_NAMES:
                if field_name not in frame.fieldOutputs:
                    report.append("  %s: FIELD ABSENT" % field_name)
                    continue

                field = frame.fieldOutputs[field_name]
                result = inspect_field(field, INSTANCE_NAME, cohesive_labels)
                report.append("  %s: %s" % (field_name, json.dumps(result, sort_keys=True)))

            report.append("")

        report.append("AUDIT NOTES")
        report.append("1. STATUS=1 normally indicates an active element; STATUS=0 indicates an inactive/deleted element.")
        report.append("2. The status distribution is reported only for the 576 target COH3D8 elements.")
        report.append("3. Values are counted by actual ODB instance name and cohesive element label.")
        report.append("4. This script is read-only; it does not edit or regenerate the ODB.")

        if not os.path.isdir(diagnostics_dir):
            os.makedirs(diagnostics_dir)

        output_path = os.path.join(
            diagnostics_dir, "PF04C_BASE_HR_frame_gap_status_audit.txt"
        )
        with open(output_path, "w") as stream:
            stream.write("\n".join(report) + "\n")

        print("\n".join(report))
        print("\nAUDIT SAVED: " + output_path)

    finally:
        odb.close()


if __name__ == "__main__":
    main()
