# PF_CZM_04C2_EVENT_FRAME_ELEMENT_AUDIT.py
# Read-only ODB audit. Does not modify the ODB or rerun the analysis.
#
# Run from:
# C:\Users\rrb225_lehigh\Pictures\ODBS
#
# Command:
# abaqus python scripts\PF_CZM_04C2_EVENT_FRAME_ELEMENT_AUDIT.py --root .
#
# It maps S/LE/STATUS and contact-related output values to actual element types
# in the two anomalous frames and their neighboring frames.

import argparse
import json
import os
from collections import Counter, defaultdict

JOB = "PF04C_BASE_HR"
INSTANCE_NAME = "PART-1-1"
STEP_NAME = "D10P_R1_HEALTHY"

FOCUS_FRAMES = (
    159, 160, 161, 162, 163,
    499, 500, 501, 502, 503, 504
)

BASE_FIELDS = ("S", "LE", "SDEG", "DMICRTMAXVAL", "MMIXDME", "NEEQ", "STATUS")


def safe_instance_name(value):
    try:
        return value.instance.name
    except Exception:
        return "<NO_INSTANCE>"


def safe_position(value):
    try:
        return str(value.position)
    except Exception:
        return "<UNKNOWN>"


def safe_int_attr(value, attr):
    try:
        return int(getattr(value, attr))
    except Exception:
        return None


def summarize_field(field, element_type_by_label):
    by_type = defaultdict(list)
    position_counts = Counter()
    instance_counts = Counter()
    no_element_label = 0
    no_node_label = 0
    sample_unmapped = []

    for value in field.values:
        inst_name = safe_instance_name(value)
        instance_counts[inst_name] += 1
        position = safe_position(value)
        position_counts[position] += 1

        label = safe_int_attr(value, "elementLabel")
        node_label = safe_int_attr(value, "nodeLabel")

        if label is None:
            no_element_label += 1
            if node_label is None:
                no_node_label += 1
            continue

        if inst_name != INSTANCE_NAME:
            continue

        element_type = element_type_by_label.get(label, "<LABEL_NOT_IN_INSTANCE>")
        by_type[element_type].append((label, position))

        if element_type == "<LABEL_NOT_IN_INSTANCE>" and len(sample_unmapped) < 12:
            sample_unmapped.append(label)

    type_summary = {}
    for element_type in sorted(by_type.keys()):
        records = by_type[element_type]
        labels = set(record[0] for record in records)
        per_element = Counter(record[0] for record in records)
        positions = Counter(record[1] for record in records)

        type_summary[element_type] = {
            "value_count": len(records),
            "unique_element_count": len(labels),
            "position_counts": dict(positions),
            "values_per_element_min": min(per_element.values()) if per_element else 0,
            "values_per_element_max": max(per_element.values()) if per_element else 0,
            "sample_element_labels": sorted(labels)[:12]
        }

    return {
        "field_name": field.name,
        "total_values": len(field.values),
        "instance_counts": dict(instance_counts),
        "all_position_counts": dict(position_counts),
        "values_without_element_label": no_element_label,
        "values_without_element_or_node_label": no_node_label,
        "by_element_type_in_target_instance": type_summary,
        "unmapped_element_label_samples": sample_unmapped
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--odb", default=None)
    parser.add_argument("--step", default=STEP_NAME)
    parser.add_argument("--instance", default=INSTANCE_NAME)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    if args.odb:
        odb_path = os.path.abspath(args.odb)
    else:
        odb_path = os.path.join(
            root, "results", "PF_CZM_04C1_K11",
            "solver", JOB + ".odb"
        )

    if not os.path.isfile(odb_path):
        raise RuntimeError("ODB not found: " + odb_path)

    if os.path.exists(os.path.splitext(odb_path)[0] + ".lck"):
        raise RuntimeError("ODB lock exists. Close Abaqus/Viewer before auditing.")

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)

    lines = []
    try:
        if args.instance not in odb.rootAssembly.instances:
            raise RuntimeError(
                "Instance not found: %s. Available: %s"
                % (args.instance, list(odb.rootAssembly.instances.keys()))
            )

        if args.step not in odb.steps:
            raise RuntimeError(
                "Step not found: %s. Available: %s"
                % (args.step, list(odb.steps.keys()))
            )

        instance = odb.rootAssembly.instances[args.instance]
        element_type_by_label = {}
        element_type_counts = Counter()
        cohesive_labels = set()

        for element in instance.elements:
            label = int(element.label)
            element_type = str(element.type)
            element_type_by_label[label] = element_type
            element_type_counts[element_type] += 1
            if element_type == "COH3D8":
                cohesive_labels.add(label)

        frames = odb.steps[args.step].frames

        lines.append("PF_CZM_04C2 EVENT-FRAME ELEMENT-TYPE AUDIT")
        lines.append("ODB: " + odb_path)
        lines.append("STEP: " + args.step)
        lines.append("INSTANCE: " + args.instance)
        lines.append("FRAME COUNT: %d" % len(frames))
        lines.append("TOTAL INSTANCE ELEMENTS: %d" % len(instance.elements))
        lines.append("ELEMENT COUNTS BY TYPE: " + json.dumps(dict(element_type_counts), sort_keys=True))
        lines.append("COH3D8 COUNT: %d" % len(cohesive_labels))
        lines.append("")

        for frame_index in FOCUS_FRAMES:
            if frame_index >= len(frames):
                continue

            frame = frames[frame_index]
            lines.append("=" * 90)
            lines.append(
                "FRAME %d | TIME %.12g s | INCREMENT %s"
                % (frame_index, float(frame.frameValue),
                   str(getattr(frame, "incrementNumber", "<unavailable>")))
            )
            lines.append("DESCRIPTION: %s" % str(getattr(frame, "description", "<unavailable>")))

            field_keys = sorted(list(frame.fieldOutputs.keys()))
            lines.append("FIELD KEYS: " + ", ".join(field_keys))

            selected_keys = []
            for key in field_keys:
                upper = key.upper()
                if key in BASE_FIELDS or upper.startswith("CPRESS") or upper.startswith("CSHEAR"):
                    selected_keys.append(key)

            for key in selected_keys:
                field = frame.fieldOutputs[key]
                summary = summarize_field(field, element_type_by_label)
                lines.append("FIELD " + key + ":")
                lines.append(json.dumps(summary, sort_keys=True))

            lines.append("")

        lines.append("INTERPRETATION GUIDE")
        lines.append("- Check which element types carry S and LE at frames 161 and 502.")
        lines.append("- Compare those element types with the full instance element-type inventory.")
        lines.append("- STATUS is whole-element output; do not expect four integration-point values per element.")
        lines.append("- Contact output may be nodal/surface-associated; its records need not map like S/LE.")
        lines.append("- This script is read-only and does not modify the ODB.")

        output_dir = os.path.join(
            root, "results", "PF_CZM_04C1_K11", "diagnostics"
        )
        if not os.path.isdir(output_dir):
            os.makedirs(output_dir)

        output_path = os.path.join(
            output_dir, "PF04C_BASE_HR_event_frame_element_type_audit.txt"
        )
        with open(output_path, "w") as stream:
            stream.write("\n".join(lines) + "\n")

        print("\n".join(lines))
        print("\nAUDIT SAVED: " + output_path)

    finally:
        odb.close()


if __name__ == "__main__":
    main()
