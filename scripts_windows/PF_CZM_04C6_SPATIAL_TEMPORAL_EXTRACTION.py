# PF_CZM_04C6_SPATIAL_TEMPORAL_EXTRACTION.py
# Read-only extraction of the validated cohesive interface history.
#
# RUN FROM:
#   C:\Users\rrb225_lehigh\Pictures\ODBS
#
# COMMAND:
#   abaqus python scripts\PF_CZM_04C6_SPATIAL_TEMPORAL_EXTRACTION.py --root .
#
# INPUT ODB:
#   results\PF_CZM_04C1_K11\solver\PF04C_BASE_HR.odb
#
# OUTPUT FOLDER:
#   results\PF_CZM_04C1_K11\extracted\PF04C_BASE_HR\
#
# OUTPUTS:
#   coh_mesh_elements.csv
#   coh_mesh_nodes.csv
#   coh_frame_manifest.csv
#   coh_ip_history.csv.gz
#   coh_element_frame_features.csv.gz
#   coh_status_history.csv.gz
#   PF04C_BASE_HR_extraction_summary.txt
#
# The two known non-cohesive output frames are recorded in the manifest
# and excluded from the cohesive integration-point history.
#
# STATUS duplicates are reduced to one value per element/frame ONLY after
# verifying that all repeated values for that element are identical.
#
# READ-ONLY: does not modify the ODB, INP, or solver files.

from __future__ import print_function
import argparse
import csv
import gzip
import math
import os
import sys
from collections import Counter, defaultdict

JOB = "PF04C_BASE_HR"
STEP_NAME = "D10P_R1_HEALTHY"
PREFERRED_INSTANCE = "PART-1-1"

EXPECTED_COH_ELEMENTS = 576
EXPECTED_IPS = (1, 2, 3, 4)
EXPECTED_IP_RECORDS = EXPECTED_COH_ELEMENTS * len(EXPECTED_IPS)
EXPECTED_COMPLETE_FRAMES = 541

REQUIRED_FIELDS = [
    "S", "LE", "SDEG", "MMIXDME", "NEEQ",
    "DMICRTMAXVAL", "DMICRTPOS", "DMICRTTYPE"
]

SCALAR_SUMMARY_FIELDS = [
    "SDEG", "MMIXDME", "NEEQ", "DMICRTMAXVAL"
]


def csv_open(path, compressed=False):
    if compressed:
        return gzip.open(path, "wt", newline="")
    return open(path, "w", newline="")


def numeric_components(data):
    if isinstance(data, (tuple, list)):
        return [float(x) for x in data]
    try:
        return [float(data)]
    except Exception:
        try:
            return [float(x) for x in data]
        except Exception:
            raise RuntimeError("Could not convert field data to numeric components: %s" % str(data))


def encode_components(data):
    values = numeric_components(data)
    return ";".join("%.16g" % x for x in values)


def all_finite(data):
    try:
        return all(not (math.isnan(x) or math.isinf(x)) for x in numeric_components(data))
    except Exception:
        return False


def vector_mean(data_list):
    vectors = [numeric_components(x) for x in data_list]
    if not vectors:
        return ""
    ncomp = len(vectors[0])
    if any(len(v) != ncomp for v in vectors):
        raise RuntimeError("Inconsistent component count while computing element mean.")
    means = []
    for j in range(ncomp):
        means.append(sum(v[j] for v in vectors) / float(len(vectors)))
    return ";".join("%.16g" % x for x in means)


def scalar_values(data_list, field_name):
    values = []
    for data in data_list:
        comp = numeric_components(data)
        if len(comp) != 1:
            raise RuntimeError(
                "%s expected scalar data for element-level summary, got %d components."
                % (field_name, len(comp))
            )
        values.append(comp[0])
    return values


def field_values_for_instance(field, instance_name, coh_labels):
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


def choose_instance(odb):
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
        "Could not identify a unique instance with %d COH3D8 elements. Candidates: %s"
        % (EXPECTED_COH_ELEMENTS, str(candidates))
    )


def make_field_map(frame, field_name, instance_name, coh_labels):
    if field_name not in frame.fieldOutputs:
        return None, "FIELD_MISSING"

    field = frame.fieldOutputs[field_name]
    values = field_values_for_instance(field, instance_name, coh_labels)
    value_map = {}
    bad_finite = 0
    bad_ip = 0

    for value in values:
        try:
            label = int(value.elementLabel)
            ip = int(value.integrationPoint)
        except Exception:
            bad_ip += 1
            continue

        key = (label, ip)
        if key in value_map:
            return None, "DUPLICATE_ELEMENT_IP_%s" % str(key)

        if not all_finite(value.data):
            bad_finite += 1

        value_map[key] = value.data

    expected_keys = set(
        (label, ip) for label in coh_labels for ip in EXPECTED_IPS
    )
    actual_keys = set(value_map.keys())

    if bad_ip:
        return None, "MISSING_OR_INVALID_IP_NUMBER_%d" % bad_ip
    if bad_finite:
        return None, "NONFINITE_VALUES_%d" % bad_finite
    if actual_keys != expected_keys:
        return None, "KEY_COVERAGE_%d_OF_%d" % (len(actual_keys), len(expected_keys))

    return value_map, "OK"


def get_status_map(frame, instance_name, coh_labels):
    if "STATUS" not in frame.fieldOutputs:
        return None, "STATUS_FIELD_MISSING", 0, 0

    values = field_values_for_instance(
        frame.fieldOutputs["STATUS"], instance_name, coh_labels
    )
    grouped = defaultdict(list)

    for value in values:
        label = int(value.elementLabel)
        grouped[label].append(value.data)

    if set(grouped.keys()) != set(coh_labels):
        return None, "STATUS_ELEMENT_COVERAGE_%d_OF_%d" % (
            len(grouped), len(coh_labels)
        ), len(values), 0

    result = {}
    duplicate_extra_records = 0

    for label in coh_labels:
        entries = grouped[label]
        encoded = [encode_components(x) for x in entries]
        if len(set(encoded)) != 1:
            return None, "STATUS_DUPLICATES_DIFFER_FOR_ELEMENT_%d" % label, len(values), 0
        if len(entries) > 1:
            duplicate_extra_records += len(entries) - 1
        result[label] = entries[0]

    return result, "OK", len(values), duplicate_extra_records


def write_dict_rows(path, fieldnames, rows, compressed=False):
    with csv_open(path, compressed=compressed) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    if sys.version_info[0] < 3:
        raise RuntimeError(
            "This extraction script requires Abaqus Python 3. "
            "Check your Abaqus Python version before running."
        )

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--odb", default=None)
    parser.add_argument("--step", default=STEP_NAME)
    parser.add_argument("--expected-frames", type=int, default=EXPECTED_COMPLETE_FRAMES)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    odb_path = args.odb or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "solver", JOB + ".odb"
    )

    if not os.path.isfile(odb_path):
        raise RuntimeError("ODB not found: " + odb_path)

    if os.path.exists(os.path.splitext(odb_path)[0] + ".lck"):
        raise RuntimeError("ODB lock exists. Close Abaqus/Viewer before extraction.")

    output_dir = os.path.join(
        root, "results", "PF_CZM_04C1_K11", "extracted", JOB
    )
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    from odbAccess import openOdb
    odb = openOdb(path=odb_path, readOnly=True)

    try:
        if args.step not in odb.steps:
            raise RuntimeError(
                "Step not found: %s. Available: %s"
                % (args.step, list(odb.steps.keys()))
            )

        instance_name = choose_instance(odb)
        instance = odb.rootAssembly.instances[instance_name]

        coh_elements = [
            e for e in instance.elements if str(e.type) == "COH3D8"
        ]
        coh_labels = set(int(e.label) for e in coh_elements)

        if len(coh_labels) != EXPECTED_COH_ELEMENTS:
            raise RuntimeError(
                "Expected %d cohesive elements, found %d."
                % (EXPECTED_COH_ELEMENTS, len(coh_labels))
            )

        node_map = {}
        for node in instance.nodes:
            node_map[int(node.label)] = tuple(float(x) for x in node.coordinates)

        element_rows = []
        used_node_labels = set()

        for element in sorted(coh_elements, key=lambda x: int(x.label)):
            connectivity = [int(x) for x in element.connectivity]
            if len(connectivity) != 8:
                raise RuntimeError(
                    "COH3D8 element %d has %d connectivity entries, expected 8."
                    % (int(element.label), len(connectivity))
                )

            coords = []
            for node_label in connectivity:
                if node_label not in node_map:
                    raise RuntimeError(
                        "Node %d from cohesive element %d is missing."
                        % (node_label, int(element.label))
                    )
                coords.append(node_map[node_label])
                used_node_labels.add(node_label)

            ndim = max(len(x) for x in coords)
            centroid = []
            for j in range(ndim):
                vals = [c[j] if len(c) > j else 0.0 for c in coords]
                centroid.append(sum(vals) / float(len(vals)))

            row = {
                "element_label": int(element.label),
                "element_type": str(element.type),
                "centroid_x": centroid[0] if len(centroid) > 0 else 0.0,
                "centroid_y": centroid[1] if len(centroid) > 1 else 0.0,
                "centroid_z": centroid[2] if len(centroid) > 2 else 0.0
            }
            for j in range(8):
                row["node_%d" % (j + 1)] = connectivity[j]
            element_rows.append(row)

        element_columns = [
            "element_label", "element_type",
            "node_1", "node_2", "node_3", "node_4",
            "node_5", "node_6", "node_7", "node_8",
            "centroid_x", "centroid_y", "centroid_z"
        ]
        write_dict_rows(
            os.path.join(output_dir, "coh_mesh_elements.csv"),
            element_columns, element_rows
        )

        node_rows = []
        for label in sorted(used_node_labels):
            xyz = node_map[label]
            node_rows.append({
                "node_label": label,
                "x": xyz[0] if len(xyz) > 0 else 0.0,
                "y": xyz[1] if len(xyz) > 1 else 0.0,
                "z": xyz[2] if len(xyz) > 2 else 0.0
            })
        write_dict_rows(
            os.path.join(output_dir, "coh_mesh_nodes.csv"),
            ["node_label", "x", "y", "z"], node_rows
        )

        frames = odb.steps[args.step].frames

        manifest_rows = []
        complete_frame_count = 0
        incomplete_frames = []
        status_duplicate_extra_total = 0
        status_record_distribution = Counter()
        field_component_labels = {}

        ip_path = os.path.join(output_dir, "coh_ip_history.csv.gz")
        element_history_path = os.path.join(
            output_dir, "coh_element_frame_features.csv.gz"
        )
        status_path = os.path.join(output_dir, "coh_status_history.csv.gz")

        ip_columns = [
            "frame_index", "time", "increment", "element_label", "integration_point",
            "S_components", "LE_components", "SDEG", "MMIXDME", "NEEQ",
            "DMICRTMAXVAL", "DMICRTPOS_components", "DMICRTTYPE_components"
        ]
        element_history_columns = [
            "frame_index", "time", "increment", "element_label",
            "centroid_x", "centroid_y", "centroid_z",
            "S_mean_components", "LE_mean_components",
            "SDEG_min", "SDEG_mean", "SDEG_max",
            "MMIXDME_min", "MMIXDME_mean", "MMIXDME_max",
            "NEEQ_min", "NEEQ_mean", "NEEQ_max",
            "DMICRTMAXVAL_min", "DMICRTMAXVAL_mean", "DMICRTMAXVAL_max",
            "DMICRTYPE_values"
        ]
        status_columns = [
            "frame_index", "time", "increment", "element_label",
            "STATUS", "raw_records_for_element", "duplicate_records_removed"
        ]

        element_geometry_by_label = {
            row["element_label"]: row for row in element_rows
        }

        with csv_open(ip_path, compressed=True) as ip_stream, \
             csv_open(element_history_path, compressed=True) as elem_stream, \
             csv_open(status_path, compressed=True) as status_stream:

            ip_writer = csv.DictWriter(ip_stream, fieldnames=ip_columns)
            elem_writer = csv.DictWriter(elem_stream, fieldnames=element_history_columns)
            status_writer = csv.DictWriter(status_stream, fieldnames=status_columns)

            ip_writer.writeheader()
            elem_writer.writeheader()
            status_writer.writeheader()

            for frame_index, frame in enumerate(frames):
                frame_time = float(frame.frameValue)
                increment = getattr(frame, "incrementNumber", "")

                status_map, status_reason, status_raw_count, status_extra = get_status_map(
                    frame, instance_name, coh_labels
                )
                status_record_distribution[status_raw_count] += 1

                if status_map is not None:
                    status_duplicate_extra_total += status_extra
                    # Recount raw per-element records for audit trail.
                    raw_status_counts = defaultdict(int)
                    for value in field_values_for_instance(
                        frame.fieldOutputs["STATUS"], instance_name, coh_labels
                    ):
                        raw_status_counts[int(value.elementLabel)] += 1

                    for label in sorted(coh_labels):
                        status_writer.writerow({
                            "frame_index": frame_index,
                            "time": "%.12g" % frame_time,
                            "increment": increment,
                            "element_label": label,
                            "STATUS": encode_components(status_map[label]),
                            "raw_records_for_element": raw_status_counts[label],
                            "duplicate_records_removed": raw_status_counts[label] - 1
                        })

                field_maps = {}
                field_reasons = {}
                frame_complete = True

                for field_name in REQUIRED_FIELDS:
                    value_map, reason = make_field_map(
                        frame, field_name, instance_name, coh_labels
                    )
                    field_maps[field_name] = value_map
                    field_reasons[field_name] = reason
                    if value_map is None:
                        frame_complete = False

                    if field_name not in field_component_labels and field_name in frame.fieldOutputs:
                        try:
                            field_component_labels[field_name] = list(
                                frame.fieldOutputs[field_name].componentLabels
                            )
                        except Exception:
                            field_component_labels[field_name] = []

                manifest_row = {
                    "frame_index": frame_index,
                    "time": "%.12g" % frame_time,
                    "increment": increment,
                    "cohesive_history_complete": int(frame_complete),
                    "status_ok": int(status_map is not None),
                    "status_raw_records": status_raw_count,
                    "status_duplicate_records_removed": status_extra,
                    "status_reason": status_reason
                }
                for field_name in REQUIRED_FIELDS:
                    manifest_row[field_name + "_check"] = field_reasons[field_name]
                manifest_rows.append(manifest_row)

                if not frame_complete:
                    incomplete_frames.append(manifest_row)
                    continue

                complete_frame_count += 1

                # Full integration-point history: one row per element/IP.
                for label in sorted(coh_labels):
                    for ip in EXPECTED_IPS:
                        key = (label, ip)
                        ip_writer.writerow({
                            "frame_index": frame_index,
                            "time": "%.12g" % frame_time,
                            "increment": increment,
                            "element_label": label,
                            "integration_point": ip,
                            "S_components": encode_components(field_maps["S"][key]),
                            "LE_components": encode_components(field_maps["LE"][key]),
                            "SDEG": encode_components(field_maps["SDEG"][key]),
                            "MMIXDME": encode_components(field_maps["MMIXDME"][key]),
                            "NEEQ": encode_components(field_maps["NEEQ"][key]),
                            "DMICRTMAXVAL": encode_components(field_maps["DMICRTMAXVAL"][key]),
                            "DMICRTPOS_components": encode_components(field_maps["DMICRTPOS"][key]),
                            "DMICRTTYPE_components": encode_components(field_maps["DMICRTTYPE"][key])
                        })

                # Element-level features: aggregate the four IPs per element.
                for label in sorted(coh_labels):
                    geom = element_geometry_by_label[label]
                    keys = [(label, ip) for ip in EXPECTED_IPS]

                    s_values = [field_maps["S"][k] for k in keys]
                    le_values = [field_maps["LE"][k] for k in keys]
                    row = {
                        "frame_index": frame_index,
                        "time": "%.12g" % frame_time,
                        "increment": increment,
                        "element_label": label,
                        "centroid_x": geom["centroid_x"],
                        "centroid_y": geom["centroid_y"],
                        "centroid_z": geom["centroid_z"],
                        "S_mean_components": vector_mean(s_values),
                        "LE_mean_components": vector_mean(le_values)
                    }

                    for field_name in SCALAR_SUMMARY_FIELDS:
                        values = scalar_values(
                            [field_maps[field_name][k] for k in keys],
                            field_name
                        )
                        row[field_name + "_min"] = min(values)
                        row[field_name + "_mean"] = sum(values) / float(len(values))
                        row[field_name + "_max"] = max(values)

                    type_values = [
                        encode_components(field_maps["DMICRTTYPE"][k]) for k in keys
                    ]
                    row["DMICRTYPE_values"] = "|".join(type_values)
                    elem_writer.writerow(row)

        manifest_columns = list(manifest_rows[0].keys()) if manifest_rows else []
        write_dict_rows(
            os.path.join(output_dir, "coh_frame_manifest.csv"),
            manifest_columns, manifest_rows
        )

        if complete_frame_count != args.expected_frames:
            raise RuntimeError(
                "Extraction completed, but complete-frame count is %d; expected %d. "
                "Review coh_frame_manifest.csv and do not treat this dataset as approved."
                % (complete_frame_count, args.expected_frames)
            )

        summary_path = os.path.join(
            output_dir, "PF04C_BASE_HR_extraction_summary.txt"
        )
        summary = []
        summary.append("PF-CZM-04C6 SPATIAL-TEMPORAL EXTRACTION")
        summary.append("ODB: " + odb_path)
        summary.append("STEP: " + args.step)
        summary.append("INSTANCE: " + instance_name)
        summary.append("COHESIVE ELEMENTS: %d" % len(coh_labels))
        summary.append("COHESIVE NODES: %d" % len(used_node_labels))
        summary.append("TOTAL ODB FRAMES: %d" % len(frames))
        summary.append("COMPLETE COHESIVE FRAMES EXPORTED: %d" % complete_frame_count)
        summary.append("INCOMPLETE / NON-COHESIVE FRAMES EXCLUDED: %d" % len(incomplete_frames))
        summary.append("EXPECTED IP RECORDS PER FIELD/FRAME: %d" % EXPECTED_IP_RECORDS)
        summary.append("IP HISTORY ROWS: %d" % (complete_frame_count * EXPECTED_IP_RECORDS))
        summary.append("ELEMENT-FRAME FEATURE ROWS: %d" % (complete_frame_count * len(coh_labels)))
        summary.append("")
        summary.append("STATUS RAW RECORD DISTRIBUTION:")
        for count, nframes in sorted(status_record_distribution.items()):
            summary.append("  %d raw records: %d frames" % (count, nframes))
        summary.append("STATUS duplicate records removed after equality validation: %d"
                       % status_duplicate_extra_total)
        summary.append("")
        summary.append("INCOMPLETE FRAMES:")
        if incomplete_frames:
            for row in incomplete_frames:
                reasons = []
                for field_name in REQUIRED_FIELDS:
                    if row[field_name + "_check"] != "OK":
                        reasons.append(field_name + "=" + row[field_name + "_check"])
                summary.append(
                    "  frame=%s time=%s increment=%s : %s"
                    % (row["frame_index"], row["time"], row["increment"], "; ".join(reasons))
                )
        else:
            summary.append("  None.")
        summary.append("")
        summary.append("FIELD COMPONENT LABELS:")
        for field_name in REQUIRED_FIELDS:
            summary.append("  %s: %s" % (
                field_name, str(field_component_labels.get(field_name, []))
            ))
        summary.append("")
        summary.append("OUTPUT FILES:")
        summary.append("  coh_mesh_elements.csv")
        summary.append("  coh_mesh_nodes.csv")
        summary.append("  coh_frame_manifest.csv")
        summary.append("  coh_ip_history.csv.gz")
        summary.append("  coh_element_frame_features.csv.gz")
        summary.append("  coh_status_history.csv.gz")
        summary.append("")
        summary.append("NOTES:")
        summary.append("- Mesh centroid is the arithmetic mean of the 8 COH3D8 nodal coordinates.")
        summary.append("- It is a representative element location, not an exact quadrature-point coordinate.")
        summary.append("- Full S and LE component arrays are preserved in the IP history.")
        summary.append("- Element-frame features average the four IP vectors and report scalar min/mean/max.")
        summary.append("- STATUS duplicates are collapsed only after per-element equality checking.")
        summary.append("- STATUS is kept separate from the eight cohesive damage/history variables.")
        summary.append("- No interpolation, smoothing, or modification of the ODB is performed.")

        with open(summary_path, "w") as stream:
            stream.write("\n".join(summary) + "\n")

        print("\n".join(summary))
        print("")
        print("EXTRACTION FOLDER: " + output_dir)
        print("SUMMARY: " + summary_path)

    finally:
        odb.close()


if __name__ == "__main__":
    main()
