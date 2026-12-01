# PF_CZM_04C5R_STATUS_DUPLICATE_AUDIT.py
# Read-only audit of STATUS records for the 576 COH3D8 elements.
#
# Run from:
#   C:\Users\rrb225_lehigh\Pictures\ODBS
#
# Command:
#   abaqus python scripts\PF_CZM_04C5R_STATUS_DUPLICATE_AUDIT.py --root .
#
# Outputs:
#   results\PF_CZM_04C1_K11\diagnostics\
#       PF04C_BASE_HR_STATUS_record_summary.txt
#       PF04C_BASE_HR_STATUS_records_per_frame.csv
#       PF04C_BASE_HR_STATUS_sample_records.csv
#
# This script does not modify the ODB.

from __future__ import print_function
import argparse
import csv
import os
from collections import Counter, defaultdict

JOB = "PF04C_BASE_HR"
STEP_NAME = "D10P_R1_HEALTHY"
INSTANCE_NAME = "PART-1-1"
SAMPLE_FRAMES = set([0, 1, 5, 10, 160, 161, 162, 500, 501, 502, 503, 542])


def section_info(value):
    try:
        sp = value.sectionPoint
    except Exception:
        sp = None
    if sp is None:
        return "", ""
    return (
        str(getattr(sp, "number", "")),
        str(getattr(sp, "description", ""))
    )


def scalar_data(value):
    data = value.data
    try:
        if isinstance(data, (tuple, list)):
            if len(data) == 1:
                return float(data[0])
            return "|".join("%.12g" % float(x) for x in data)
        return "%.12g" % float(data)
    except Exception:
        try:
            return "|".join("%.12g" % float(x) for x in data)
        except Exception:
            return str(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--odb", default=None)
    parser.add_argument("--step", default=STEP_NAME)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    odb_path = args.odb or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "solver", JOB + ".odb"
    )
    if not os.path.isfile(odb_path):
        raise RuntimeError("ODB not found: " + odb_path)
    if os.path.exists(os.path.splitext(odb_path)[0] + ".lck"):
        raise RuntimeError("ODB lock exists. Close Abaqus/Viewer first.")

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)

    try:
        if args.step not in odb.steps:
            raise RuntimeError("Step not found: " + args.step)
        if INSTANCE_NAME not in odb.rootAssembly.instances:
            raise RuntimeError("Instance not found: " + INSTANCE_NAME)

        inst = odb.rootAssembly.instances[INSTANCE_NAME]
        coh_labels = set(
            int(e.label) for e in inst.elements if str(e.type) == "COH3D8"
        )
        if len(coh_labels) != 576:
            raise RuntimeError("Expected 576 COH3D8 elements; found %d" % len(coh_labels))

        frames = odb.steps[args.step].frames
        frame_rows = []
        sample_rows = []
        overall_signatures = Counter()
        frame_pattern_counts = Counter()
        duplicate_frames = []
        inconsistent_frames = []

        for frame_index, frame in enumerate(frames):
            if "STATUS" not in frame.fieldOutputs:
                frame_rows.append({
                    "frame_index": frame_index,
                    "time": "%.12g" % float(frame.frameValue),
                    "increment": getattr(frame, "incrementNumber", ""),
                    "records": 0,
                    "unique_elements": 0,
                    "min_records_per_element": 0,
                    "max_records_per_element": 0,
                    "signature_counts": "FIELD_MISSING",
                    "elements_with_nonidentical_status_records": 0
                })
                continue

            field = frame.fieldOutputs["STATUS"]
            values = field.getSubset(region=inst).values

            per_element = defaultdict(list)
            signature_counts = Counter()
            raw_records = []

            for value in values:
                try:
                    if value.instance.name != INSTANCE_NAME:
                        continue
                    label = int(value.elementLabel)
                except Exception:
                    continue
                if label not in coh_labels:
                    continue

                ip = getattr(value, "integrationPoint", None)
                ip_text = "" if ip is None else str(ip)
                section_number, section_description = section_info(value)
                position = str(value.position)
                data_text = scalar_data(value)

                signature = (
                    position, section_number, section_description, ip_text
                )
                signature_counts[signature] += 1
                overall_signatures[signature] += 1
                per_element[label].append((signature, data_text))

                if frame_index in SAMPLE_FRAMES:
                    raw_records.append({
                        "frame_index": frame_index,
                        "time": "%.12g" % float(frame.frameValue),
                        "increment": getattr(frame, "incrementNumber", ""),
                        "element_label": label,
                        "position": position,
                        "integration_point": ip_text,
                        "section_point_number": section_number,
                        "section_point_description": section_description,
                        "status_data": data_text
                    })

            record_count = sum(len(v) for v in per_element.values())
            element_record_counts = [len(per_element.get(label, [])) for label in coh_labels]
            nonidentical = 0
            for label, records in per_element.items():
                data_values = set(x[1] for x in records)
                if len(data_values) > 1:
                    nonidentical += 1

            sig_text = " ; ".join(
                "%s|SP%s|IP%s=%d" % (
                    sig[0], sig[1], sig[3], count
                )
                for sig, count in sorted(signature_counts.items(), key=lambda x: str(x[0]))
            )
            frame_rows.append({
                "frame_index": frame_index,
                "time": "%.12g" % float(frame.frameValue),
                "increment": getattr(frame, "incrementNumber", ""),
                "records": record_count,
                "unique_elements": len(per_element),
                "min_records_per_element": min(element_record_counts) if element_record_counts else 0,
                "max_records_per_element": max(element_record_counts) if element_record_counts else 0,
                "signature_counts": sig_text,
                "elements_with_nonidentical_status_records": nonidentical
            })

            frame_pattern_counts[record_count] += 1
            if record_count != 576:
                duplicate_frames.append(frame_index)
            if nonidentical:
                inconsistent_frames.append((frame_index, nonidentical))

            sample_rows.extend(raw_records)

        diagnostics = os.path.join(
            root, "results", "PF_CZM_04C1_K11", "diagnostics"
        )
        if not os.path.isdir(diagnostics):
            os.makedirs(diagnostics)

        frame_csv = os.path.join(
            diagnostics, "PF04C_BASE_HR_STATUS_records_per_frame.csv"
        )
        with open(frame_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(frame_rows)

        sample_csv = os.path.join(
            diagnostics, "PF04C_BASE_HR_STATUS_sample_records.csv"
        )
        sample_columns = [
            "frame_index", "time", "increment", "element_label", "position",
            "integration_point", "section_point_number",
            "section_point_description", "status_data"
        ]
        with open(sample_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sample_columns)
            writer.writeheader()
            writer.writerows(sample_rows)

        report = []
        report.append("PF-CZM-04C5R STATUS DUPLICATE AUDIT")
        report.append("ODB: " + odb_path)
        report.append("STEP: " + args.step)
        report.append("INSTANCE: " + INSTANCE_NAME)
        report.append("COH3D8 ELEMENTS: %d" % len(coh_labels))
        report.append("TOTAL FRAMES: %d" % len(frames))
        report.append("")
        report.append("STATUS RECORD COUNT DISTRIBUTION:")
        for count, nframes in sorted(frame_pattern_counts.items()):
            report.append("  %d records: %d frames" % (count, nframes))
        report.append("")
        report.append("OVERALL POSITION / SECTION POINT / IP SIGNATURE COUNTS:")
        for signature, count in sorted(overall_signatures.items(), key=lambda x: str(x[0])):
            report.append("  %s | SP=%s | IP=%s | records=%d" %
                          (signature[0], signature[1], signature[3], count))
        report.append("")
        report.append("FRAMES WITH RECORD COUNT OTHER THAN 576:")
        report.append("  " + (", ".join(map(str, duplicate_frames)) if duplicate_frames else "None"))
        report.append("")
        report.append("FRAMES WHERE DUPLICATE STATUS VALUES DIFFER WITHIN AN ELEMENT:")
        if inconsistent_frames:
            for frame_index, count in inconsistent_frames:
                report.append("  frame %d: %d elements" % (frame_index, count))
        else:
            report.append("  None detected.")
        report.append("")
        report.append("SAMPLE FRAMES INSPECTED:")
        report.append("  " + ", ".join(map(str, sorted(SAMPLE_FRAMES))))
        report.append("")
        report.append("Interpretation:")
        report.append("- If the 1152 records split into two distinct positions or section points,")
        report.append("  they are separate output locations, not necessarily duplicate data.")
        report.append("- If signatures are identical twice per element, inspect why Abaqus")
        report.append("  wrote repeated records before using STATUS as a graph/damage feature.")
        report.append("- If values differ within one element, do not collapse them without")
        report.append("  understanding the output positions.")
        report.append("")
        report.append("FRAME CSV: " + frame_csv)
        report.append("SAMPLE RECORD CSV: " + sample_csv)

        report_path = os.path.join(
            diagnostics, "PF04C_BASE_HR_STATUS_record_summary.txt"
        )
        with open(report_path, "w") as f:
            f.write("\n".join(report) + "\n")

        print("\n".join(report))
        print("")
        print("REPORT: " + report_path)
        print("FRAME CSV: " + frame_csv)
        print("SAMPLE RECORD CSV: " + sample_csv)

    finally:
        odb.close()


if __name__ == "__main__":
    main()
