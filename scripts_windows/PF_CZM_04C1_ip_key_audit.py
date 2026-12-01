# Exact integration-point key audit for PF04C_BASE_HR.ODB
# Read-only. Does not modify the ODB or rerun Abaqus.
#
# Run from:
# C:\Users\rrb225_lehigh\Pictures\ODBS
#
# Command:
# abaqus python scripts\PF_CZM_04C1_ip_key_audit.py --root .

import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

FIELDS = ("S", "LE", "SDEG", "DMICRTMAXVAL", "MMIXDME", "NEEQ", "STATUS")
IP_FIELDS = ("S", "LE", "SDEG", "DMICRTMAXVAL", "MMIXDME", "NEEQ")
FOCUS = (0, 1, 99, 100, 101, 102, 159, 160, 161, 162, 163,
         499, 500, 501, 502, 503, 504, 542)


def safe_section_point(value):
    section = getattr(value, "sectionPoint", None)
    if section is None:
        return "None"
    number = getattr(section, "number", None)
    description = getattr(section, "description", None)
    return "number=%s;description=%s" % (number, description)


def get_field_values(frame, inst, field_name):
    if field_name not in frame.fieldOutputs:
        return None, None
    field = frame.fieldOutputs[field_name]
    subset = field.getSubset(region=inst)
    try:
        subset = subset.getSubset(elementType="COH3D8")
    except Exception:
        # Keep the region subset so the report can show what Abaqus returned.
        pass
    return field, subset.values


def inspect_field(frame, inst, field_name, expected_elements):
    field, values = get_field_values(frame, inst, field_name)
    if field is None:
        return {"present": False}

    element_counts = Counter()
    ip_keys = []
    ip_missing = 0
    positions = Counter()
    section_points = Counter()
    ip_numbers = Counter()
    sample = []

    for value in values:
        element = int(value.elementLabel)
        if element not in expected_elements:
            continue
        element_counts[element] += 1
        positions[str(value.position)] += 1
        section_points[safe_section_point(value)] += 1

        ip = getattr(value, "integrationPoint", None)
        if ip is None:
            ip_missing += 1
            key = None
        else:
            ip = int(ip)
            ip_numbers[ip] += 1
            key = (element, ip)
            ip_keys.append(key)

        if len(sample) < 12:
            sample.append({
                "element": element,
                "integrationPoint": ip,
                "position": str(value.position),
                "sectionPoint": safe_section_point(value),
                "data_width": len(value.data) if hasattr(value.data, "__len__") else 1,
            })

    unique_keys = set(ip_keys)
    duplicates = len(ip_keys) - len(unique_keys)
    missing_elements = sorted(expected_elements - set(element_counts))
    non4 = sorted((label, count) for label, count in element_counts.items() if count != 4)

    return {
        "present": True,
        "value_count": len(values),
        "unique_elements": len(element_counts),
        "missing_element_count": len(missing_elements),
        "missing_elements_first_20": missing_elements[:20],
        "per_element_count_min": min(element_counts.values()) if element_counts else 0,
        "per_element_count_max": max(element_counts.values()) if element_counts else 0,
        "non4_element_count": len(non4),
        "non4_first_20": non4[:20],
        "position_counts": dict(positions),
        "integration_point_number_counts": dict(ip_numbers),
        "integration_point_attribute_missing_values": ip_missing,
        "unique_element_ip_keys": len(unique_keys),
        "duplicate_element_ip_keys": duplicates,
        "sample_values": sample,
        "_keys": unique_keys,
    }


def get_instance(odb, expected_connectivity):
    matches = []
    for inst in odb.rootAssembly.instances.values():
        connectivity = {
            int(element.label): [int(node) for node in element.connectivity]
            for element in inst.elements if element.type == "COH3D8"
        }
        if connectivity == expected_connectivity:
            matches.append(inst)
    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one matching cohesive instance; found %d" % len(matches)
        )
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    result = root / "results" / "PF_CZM_04C1_K11"
    models = result / "models"
    solver = result / "solver"
    job = "PF04C_BASE_HR"

    plan = json.loads((models / "plan.json").read_text())
    spec = plan["jobs"][job]
    mesh = plan["mesh"][str(spec["nz"])]
    expected_connectivity = {
        int(label): list(map(int, nodes))
        for label, nodes in mesh["coh_connectivity"].items()
    }
    expected_elements = set(expected_connectivity)
    odb_path = solver / (job + ".odb")

    if not odb_path.is_file():
        raise RuntimeError("ODB not found: " + str(odb_path))
    if (solver / (job + ".lck")).exists():
        raise RuntimeError("ODB is locked. Close Abaqus/Viewer before running audit.")

    from odbAccess import openOdb
    odb = openOdb(path=str(odb_path), readOnly=True)
    lines = []
    mismatch_frames = defaultdict(list)
    try:
        inst = get_instance(odb, expected_connectivity)
        frames = odb.steps[spec["step"]].frames
        lines.append("JOB: " + job)
        lines.append("ODB: " + str(odb_path))
        lines.append("INSTANCE: " + inst.name)
        lines.append("COHESIVE ELEMENTS: %d" % len(expected_elements))
        lines.append("FRAMES: %d" % len(frames))
        lines.append("FOCUS FRAMES: " + str([i for i in FOCUS if i < len(frames)]))
        lines.append("")

        baseline_keys = None
        for index, frame in enumerate(frames):
            if index % 100 == 0:
                print("Auditing exact IP keys: frame %d / %d" % (index + 1, len(frames)), flush=True)

            frame_results = {}
            for field_name in FIELDS:
                frame_results[field_name] = inspect_field(
                    frame, inst, field_name, expected_elements
                )

            if index == 0 and frame_results["S"].get("present"):
                baseline_keys = frame_results["S"]["_keys"]

            # Use the first-frame stress keys as the fixed reference.
            # At frames 161 and 502, S and LE themselves are absent, so
            # comparing SDEG against same-frame S would be misleading.
            reference_keys = baseline_keys if baseline_keys is not None else set()
            for field_name in IP_FIELDS:
                result_field = frame_results[field_name]
                if not result_field.get("present"):
                    mismatch_frames[field_name].append(
                        (index, float(frame.frameValue), "FIELD_ABSENT")
                    )
                    continue
                current_keys = result_field.get("_keys", set())
                if current_keys != reference_keys:
                    missing = sorted(reference_keys - current_keys)
                    extra = sorted(current_keys - reference_keys)
                    mismatch_frames[field_name].append(
                        (index, float(frame.frameValue), len(missing), len(extra),
                         missing[:8], extra[:8])
                    )

            if index in FOCUS:
                lines.append(
                    "FRAME %d TIME %.12g s (%.6f ms)"
                    % (index, float(frame.frameValue), float(frame.frameValue) * 1000.0)
                )
                for field_name in FIELDS:
                    result_field = frame_results[field_name].copy()
                    keys = result_field.pop("_keys", None)
                    if keys is not None:
                        result_field["first_12_element_ip_keys"] = sorted(keys)[:12]
                    lines.append("  %s: %s" % (
                        field_name, json.dumps(result_field, sort_keys=True)
                    ))
                lines.append("")

        lines.append("FULL-FRAME EXACT KEY COMPARISON")
        lines.append("Comparison is against the fixed S integration-point key set from frame 0.")
        for field_name in IP_FIELDS:
            rows = mismatch_frames.get(field_name, [])
            lines.append("%s: mismatched frames = %d" % (field_name, len(rows)))
            for row in rows[:20]:
                lines.append("  " + repr(row))
        lines.append("")
        lines.append("INTERPRETATION GUIDE")
        lines.append("1. If SDEG has 2304 values but IP keys differ from S, inspect the IP numbers and sectionPoint metadata.")
        lines.append("2. If SDEG is absent, the ODB has no SDEG field at that frame.")
        lines.append("3. If SDEG keys match S but exporter failed, the exporter logic or expected-key construction is wrong.")
        lines.append("4. STATUS is whole-element output and is not compared with integration-point keys.")

        outdir = result / "diagnostics"
        outdir.mkdir(parents=True, exist_ok=True)
        report_path = outdir / "PF04C_BASE_HR_exact_ip_key_audit.txt"
        report_path.write_text("\n".join(lines))
        print("\n".join(lines))
        print("\nAUDIT SAVED:", report_path)
    finally:
        odb.close()


if __name__ == "__main__":
    main()
