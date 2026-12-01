# PF_CZM_04C5_COHESIVE_HISTORY_VALIDATION.py
# Read-only Abaqus ODB validation for PF04C_BASE_HR.
#
# Purpose:
#   1. Reclassify frames using the complete cohesive variable set.
#   2. Validate COH3D8 element coverage and 4 integration points per element.
#   3. Check finite values for all required cohesive variables.
#   4. Validate the regular 0.0001 s cohesive output schedule.
#   5. Produce frame-level damage summaries for the 541 expected snapshots.
#
# Run from:
#   C:\Users\rrb225_lehigh\Pictures\ODBS
#
# Command:
#   abaqus python scripts\PF_CZM_04C5_COHESIVE_HISTORY_VALIDATION.py --root .
#
# Outputs:
#   results\PF_CZM_04C1_K11\diagnostics\
#       PF04C_BASE_HR_cohesive_validation.txt
#       PF04C_BASE_HR_cohesive_frame_quality.csv
#       PF04C_BASE_HR_incomplete_frames.csv
#
# This script is READ-ONLY. It does not modify the ODB, INP, or solver files.

from __future__ import print_function
import argparse
import csv
import math
import os
import time
from collections import Counter

JOB = "PF04C_BASE_HR"
STEP_NAME = "D10P_R1_HEALTHY"
PREFERRED_INSTANCE = "PART-1-1"

EXPECTED_COH_ELEMENTS = 576
EXPECTED_IP_PER_ELEMENT = 4
EXPECTED_RECORDS_PER_IP_FIELD = EXPECTED_COH_ELEMENTS * EXPECTED_IP_PER_ELEMENT

EXPECTED_DT = 0.0001
TIME_TOL = 0.000002
EXPECTED_COMPLETE_FRAMES = 541

REQUIRED_IP_FIELDS = [
    "S", "LE", "SDEG", "MMIXDME", "NEEQ",
    "DMICRTMAXVAL", "DMICRTPOS", "DMICRTTYPE"
]
SUMMARY_SCALAR_FIELDS = ["SDEG", "MMIXDME", "NEEQ", "DMICRTMAXVAL"]


def safe_mtime(path):
    if not os.path.isfile(path):
        return None
    return os.path.getmtime(path)


def is_finite_number(value):
    try:
        number = float(value)
        return not (math.isnan(number) or math.isinf(number))
    except Exception:
        return False


def flatten_data(data):
    if isinstance(data, (tuple, list)):
        result = []
        for item in data:
            result.extend(flatten_data(item))
        return result
    try:
        return [float(data)]
    except Exception:
        try:
            return [float(x) for x in data]
        except Exception:
            return []


def get_instance_values(field, instance_name, coh_labels):
    selected = []
    for value in field.values:
        try:
            if value.instance.name != instance_name:
                continue
            label = int(value.elementLabel)
        except Exception:
            continue
        if label in coh_labels:
            selected.append(value)
    return selected


def inspect_ip_field(frame, field_name, instance_name, coh_labels):
    result = {
        "field": field_name,
        "present": False,
        "records": 0,
        "unique_elements": 0,
        "unique_element_ip_pairs": 0,
        "bad_ip_records": 0,
        "duplicate_element_ip_pairs": 0,
        "missing_elements": 0,
        "bad_ip_coverage_elements": 0,
        "nonfinite_components": 0,
        "min": "",
        "max": "",
        "mean": "",
        "ok": False,
        "reason": ""
    }

    if field_name not in frame.fieldOutputs:
        result["reason"] = "FIELD_MISSING"
        return result, []

    result["present"] = True
    values = get_instance_values(
        frame.fieldOutputs[field_name], instance_name, coh_labels
    )
    result["records"] = len(values)

    labels = set()
    pair_counts = Counter()
    ip_sets = {}
    numeric_values = []

    for value in values:
        label = int(value.elementLabel)
        labels.add(label)

        ip = getattr(value, "integrationPoint", None)
        if ip is None:
            result["bad_ip_records"] += 1
        else:
            ip = int(ip)
            pair_counts[(label, ip)] += 1
            ip_sets.setdefault(label, set()).add(ip)

        data_values = flatten_data(value.data)
        for number in data_values:
            if not is_finite_number(number):
                result["nonfinite_components"] += 1
            else:
                numeric_values.append(float(number))

    result["unique_elements"] = len(labels)
    result["unique_element_ip_pairs"] = len(pair_counts)
    result["duplicate_element_ip_pairs"] = sum(
        1 for key in pair_counts if pair_counts[key] > 1
    )
    result["missing_elements"] = len(coh_labels - labels)

    bad_coverage = 0
    expected_ips = set(range(1, EXPECTED_IP_PER_ELEMENT + 1))
    for label in coh_labels:
        actual = ip_sets.get(label, set())
        if actual != expected_ips:
            bad_coverage += 1
    result["bad_ip_coverage_elements"] = bad_coverage

    if numeric_values:
        result["min"] = min(numeric_values)
        result["max"] = max(numeric_values)
        result["mean"] = sum(numeric_values) / float(len(numeric_values))

    reasons = []
    if result["records"] != EXPECTED_RECORDS_PER_IP_FIELD:
        reasons.append("RECORD_COUNT_%d" % result["records"])
    if result["unique_elements"] != EXPECTED_COH_ELEMENTS:
        reasons.append("ELEMENT_COVERAGE_%d" % result["unique_elements"])
    if result["unique_element_ip_pairs"] != EXPECTED_RECORDS_PER_IP_FIELD:
        reasons.append("IP_PAIR_COUNT_%d" % result["unique_element_ip_pairs"])
    if result["bad_ip_records"]:
        reasons.append("MISSING_IP_NUMBER_%d" % result["bad_ip_records"])
    if result["duplicate_element_ip_pairs"]:
        reasons.append("DUPLICATE_IP_PAIRS_%d" % result["duplicate_element_ip_pairs"])
    if result["missing_elements"]:
        reasons.append("MISSING_ELEMENTS_%d" % result["missing_elements"])
    if result["bad_ip_coverage_elements"]:
        reasons.append("BAD_IP_COVERAGE_ELEMENTS_%d" % result["bad_ip_coverage_elements"])
    if result["nonfinite_components"]:
        reasons.append("NONFINITE_COMPONENTS_%d" % result["nonfinite_components"])

    result["ok"] = (len(reasons) == 0)
    result["reason"] = "OK" if result["ok"] else ";".join(reasons)
    return result, values


def inspect_status(frame, instance_name, coh_labels):
    result = {
        "present": False,
        "records": 0,
        "unique_elements": 0,
        "missing_elements": 0,
        "nonfinite_components": 0,
        "ok": False,
        "reason": ""
    }
    if "STATUS" not in frame.fieldOutputs:
        result["reason"] = "FIELD_MISSING"
        return result

    result["present"] = True
    values = get_instance_values(
        frame.fieldOutputs["STATUS"], instance_name, coh_labels
    )
    labels = set()
    for value in values:
        labels.add(int(value.elementLabel))
        for number in flatten_data(value.data):
            if not is_finite_number(number):
                result["nonfinite_components"] += 1

    result["records"] = len(values)
    result["unique_elements"] = len(labels)
    result["missing_elements"] = len(coh_labels - labels)
    result["ok"] = (
        result["unique_elements"] == EXPECTED_COH_ELEMENTS
        and result["missing_elements"] == 0
        and result["nonfinite_components"] == 0
    )
    result["reason"] = "OK" if result["ok"] else "STATUS_COVERAGE_OR_VALUE_CHECK_FAILED"
    return result


def choose_cohesive_instance(odb):
    instances = odb.rootAssembly.instances
    candidates = []
    for name in instances.keys():
        counts = Counter(str(e.type) for e in instances[name].elements)
        if counts.get("COH3D8", 0):
            candidates.append((name, counts.get("COH3D8", 0)))
    if PREFERRED_INSTANCE in instances:
        counts = Counter(str(e.type) for e in instances[PREFERRED_INSTANCE].elements)
        if counts.get("COH3D8", 0) == EXPECTED_COH_ELEMENTS:
            return PREFERRED_INSTANCE
    exact = [name for name, count in candidates if count == EXPECTED_COH_ELEMENTS]
    if len(exact) == 1:
        return exact[0]
    raise RuntimeError(
        "Could not identify one instance with exactly %d COH3D8 elements. "
        "Candidates: %s" % (EXPECTED_COH_ELEMENTS, str(candidates))
    )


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
        raise RuntimeError("ODB not found: " + odb_path)

    lock_path = os.path.splitext(odb_path)[0] + ".lck"
    if os.path.exists(lock_path):
        raise RuntimeError(
            "ODB lock exists. Close Abaqus/Viewer and rerun the read-only validation."
        )

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)

    try:
        if args.step not in odb.steps:
            raise RuntimeError(
                "Step not found: %s. Available: %s"
                % (args.step, list(odb.steps.keys()))
            )

        instance_name = choose_cohesive_instance(odb)
        instance = odb.rootAssembly.instances[instance_name]
        coh_labels = set(
            int(e.label) for e in instance.elements if str(e.type) == "COH3D8"
        )

        if len(coh_labels) != EXPECTED_COH_ELEMENTS:
            raise RuntimeError(
                "Expected %d COH3D8 elements, found %d."
                % (EXPECTED_COH_ELEMENTS, len(coh_labels))
            )

        frames = odb.steps[args.step].frames
        quality_rows = []
        incomplete_rows = []
        complete_times = []
        complete_indices = []
        field_failure_counts = Counter()

        for frame_index, frame in enumerate(frames):
            frame_time = float(frame.frameValue)
            field_results = {}
            field_values_cache = {}
            all_fields_ok = True

            for field_name in REQUIRED_IP_FIELDS:
                result, values = inspect_ip_field(
                    frame, field_name, instance_name, coh_labels
                )
                field_results[field_name] = result
                field_values_cache[field_name] = values
                if not result["ok"]:
                    all_fields_ok = False
                    field_failure_counts[field_name] += 1

            status_result = inspect_status(frame, instance_name, coh_labels)

            if all_fields_ok:
                complete_times.append(frame_time)
                complete_indices.append(frame_index)
                row = {
                    "frame_index": frame_index,
                    "time": "%.12g" % frame_time,
                    "increment": getattr(frame, "incrementNumber", ""),
                    "classification": "COH_COMPLETE",
                    "S_records": field_results["S"]["records"],
                    "LE_records": field_results["LE"]["records"],
                    "SDEG_records": field_results["SDEG"]["records"],
                    "MMIXDME_records": field_results["MMIXDME"]["records"],
                    "NEEQ_records": field_results["NEEQ"]["records"],
                    "DMICRTMAXVAL_records": field_results["DMICRTMAXVAL"]["records"],
                    "DMICRTPOS_records": field_results["DMICRTPOS"]["records"],
                    "DMICRTTYPE_records": field_results["DMICRTTYPE"]["records"],
                    "STATUS_records": status_result["records"],
                    "STATUS_unique_elements": status_result["unique_elements"],
                    "STATUS_ok": status_result["ok"]
                }

                for field_name in SUMMARY_SCALAR_FIELDS:
                    result = field_results[field_name]
                    row[field_name + "_min"] = result["min"]
                    row[field_name + "_max"] = result["max"]
                    row[field_name + "_mean"] = result["mean"]

                quality_rows.append(row)
            else:
                missing = []
                for field_name in REQUIRED_IP_FIELDS:
                    if not field_results[field_name]["ok"]:
                        missing.append(
                            field_name + ":" + field_results[field_name]["reason"]
                        )
                incomplete_rows.append({
                    "frame_index": frame_index,
                    "time": "%.12g" % frame_time,
                    "increment": getattr(frame, "incrementNumber", ""),
                    "classification": "COH_INCOMPLETE",
                    "missing_or_invalid_fields": "|".join(missing),
                    "STATUS_records": status_result["records"],
                    "STATUS_unique_elements": status_result["unique_elements"],
                    "STATUS_ok": status_result["ok"]
                })

        diagnostics_dir = os.path.join(
            root, "results", "PF_CZM_04C1_K11", "diagnostics"
        )
        if not os.path.isdir(diagnostics_dir):
            os.makedirs(diagnostics_dir)

        quality_path = os.path.join(
            diagnostics_dir, JOB + "_cohesive_frame_quality.csv"
        )
        incomplete_path = os.path.join(
            diagnostics_dir, JOB + "_incomplete_frames.csv"
        )
        report_path = os.path.join(
            diagnostics_dir, JOB + "_cohesive_validation.txt"
        )

        if quality_rows:
            with open(quality_path, "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(quality_rows[0].keys()))
                writer.writeheader()
                writer.writerows(quality_rows)

        with open(incomplete_path, "w", newline="") as stream:
            columns = [
                "frame_index", "time", "increment", "classification",
                "missing_or_invalid_fields", "STATUS_records",
                "STATUS_unique_elements", "STATUS_ok"
            ]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(incomplete_rows)

        report = []
        report.append("PF-CZM-04C5 COHESIVE HISTORY VALIDATION")
        report.append("ODB: " + odb_path)
        report.append("STEP: " + args.step)
        report.append("INSTANCE: " + instance_name)
        report.append("COH3D8 ELEMENTS: %d" % len(coh_labels))
        report.append("TOTAL ODB FRAMES: %d" % len(frames))
        report.append("COH_COMPLETE FRAMES: %d" % len(quality_rows))
        report.append("COH_INCOMPLETE FRAMES: %d" % len(incomplete_rows))
        report.append("EXPECTED COMPLETE FRAMES: %d" % EXPECTED_COMPLETE_FRAMES)
        report.append("")

        report.append("REQUIRED FIELD VALIDATION")
        for field_name in REQUIRED_IP_FIELDS:
            report.append(
                "%s: failed frames=%d"
                % (field_name, field_failure_counts.get(field_name, 0))
            )
        report.append("STATUS is checked separately for cohesive element coverage.")
        report.append("")

        report.append("INCOMPLETE FRAMES")
        if incomplete_rows:
            for row in incomplete_rows:
                report.append(
                    "frame=%s time=%s increment=%s status_records=%s "
                    "status_unique_elements=%s issues=%s"
                    % (
                        row["frame_index"], row["time"], row["increment"],
                        row["STATUS_records"], row["STATUS_unique_elements"],
                        row["missing_or_invalid_fields"]
                    )
                )
        else:
            report.append("None.")
        report.append("")

        report.append("COHESIVE TIME-SCHEDULE CHECK")
        if complete_times:
            report.append("First complete time: %.12g s" % complete_times[0])
            report.append("Last complete time: %.12g s" % complete_times[-1])
            report.append("Complete time samples: %d" % len(complete_times))
            dt_values = [
                complete_times[i + 1] - complete_times[i]
                for i in range(len(complete_times) - 1)
            ]
            if dt_values:
                report.append("Minimum complete-frame dt: %.12g s" % min(dt_values))
                report.append("Maximum complete-frame dt: %.12g s" % max(dt_values))
                bad_dt = [
                    (i, dt) for i, dt in enumerate(dt_values)
                    if abs(dt - EXPECTED_DT) > TIME_TOL
                ]
                report.append("Intervals outside %.8g +/- %.8g s: %d"
                              % (EXPECTED_DT, TIME_TOL, len(bad_dt)))
                for i, dt in bad_dt[:20]:
                    report.append(
                        "  between complete frame indices %s and %s: dt=%.12g"
                        % (complete_indices[i], complete_indices[i + 1], dt)
                    )
            grid_errors = [
                abs(t - round(t / EXPECTED_DT) * EXPECTED_DT)
                for t in complete_times
            ]
            report.append("Maximum distance from 0.0001 s grid: %.12g s"
                          % max(grid_errors))
        else:
            report.append("No complete cohesive frames found.")
        report.append("")

        report.append("INPUT-DECK PROVENANCE")
        report.append("ODB modified: " + time.ctime(safe_mtime(odb_path)))
        if safe_mtime(inp_path) is not None:
            report.append("Candidate INP modified: " + time.ctime(safe_mtime(inp_path)))
            delta = safe_mtime(inp_path) - safe_mtime(odb_path)
            report.append("Candidate INP minus ODB mtime: %.1f seconds" % delta)
            if delta > 0:
                report.append(
                    "WARNING: candidate INP is newer than ODB. Its exact provenance "
                    "is not established by this validation."
                )
        else:
            report.append("Candidate INP not found.")
        report.append("")

        pass_conditions = (
            len(quality_rows) == EXPECTED_COMPLETE_FRAMES
            and len(incomplete_rows) == 2
            and len(complete_times) == EXPECTED_COMPLETE_FRAMES
            and all(
                abs((complete_times[i + 1] - complete_times[i]) - EXPECTED_DT)
                <= TIME_TOL
                for i in range(len(complete_times) - 1)
            )
        )

        report.append("OVERALL RESULT: " + ("PASS" if pass_conditions else "REVIEW"))
        report.append(
            "PASS means the expected cohesive snapshots are complete at the "
            "record/IP/finite-value level and form the expected regular time sequence."
        )
        report.append(
            "This does not independently prove which exact INP file generated the ODB."
        )
        report.append("")
        report.append("QUALITY CSV: " + quality_path)
        report.append("INCOMPLETE-FRAME CSV: " + incomplete_path)

        with open(report_path, "w") as stream:
            stream.write("\n".join(report) + "\n")

        print("\n".join(report))
        print("")
        print("REPORT: " + report_path)
        print("QUALITY CSV: " + quality_path)
        print("INCOMPLETE CSV: " + incomplete_path)

    finally:
        odb.close()


if __name__ == "__main__":
    main()
