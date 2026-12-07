# PF_CZM_04C8R_CAUSAL_FEATURE_EXPORT.py
#
# Purpose:
#   Create leakage-safe, causal graph features from the validated PF-CZM-04C8
#   dynamic graph tables. The original 04C8 files remain unchanged.
#
# This script uses Python standard-library modules only.
# It does not open or modify the Abaqus ODB and does not run a simulation.
#
# Output folder:
#   ...\graph_analysis\PF04C_BASE_HR\dynamic_features_causal\
#
# The script package contains this Python file only. No README or command file.

from __future__ import print_function

import argparse
import csv
import gzip
import math
import os
from array import array
from collections import defaultdict

JOB = "PF04C_BASE_HR"
EXPECTED_NODES = 576
EXPECTED_FRAMES = 541
EXPECTED_NODE_ROWS = EXPECTED_NODES * EXPECTED_FRAMES
EXPECTED_EDGE_ROWS = 1004 * EXPECTED_FRAMES
EXPECTED_TARGET_ROWS = EXPECTED_NODES * (EXPECTED_FRAMES - 1)

SERIES_FIELDS = [
    "SDEG_mean",
    "SDEG_max",
    "NEEQ_mean",
    "DMICRTMAXVAL_max"
]

NAN = float("nan")
DAMAGE_THRESHOLD = 0.1
SEVERE_THRESHOLD = 0.9


def finite_float(value, field_name):
    x = float(value)
    if math.isnan(x) or math.isinf(x):
        raise ValueError("Non-finite %s value: %r" % (field_name, value))
    return x


def open_gzip_text(path, mode):
    return gzip.open(path, mode, newline="", compresslevel=1)


def damage_class(sdeg):
    if sdeg < DAMAGE_THRESHOLD:
        return 0
    if sdeg < SEVERE_THRESHOLD:
        return 1
    return 2


def write_summary(path, lines):
    with open(path, "w") as stream:
        stream.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Export causal PF-CZM graph features and one-step targets."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    input_dir = args.input or os.path.join(
        root,
        "results", "PF_CZM_04C1_K11", "graph_analysis",
        JOB, "dynamic_features"
    )
    output_dir = args.output or os.path.join(
        root,
        "results", "PF_CZM_04C1_K11", "graph_analysis",
        JOB, "dynamic_features_causal"
    )

    node_input = os.path.join(input_dir, "coh_dynamic_node_features.csv.gz")
    edge_input = os.path.join(input_dir, "coh_dynamic_spatial_edge_features.csv.gz")
    temporal_input = os.path.join(input_dir, "coh_temporal_self_links.csv.gz")

    for path in [node_input, edge_input, temporal_input]:
        if not os.path.isfile(path):
            raise RuntimeError("Required input file not found: " + path)

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    # ---------------------------------------------------------------
    # Pass 1: discover frame/time sequence and validate node table.
    # ---------------------------------------------------------------
    frame_times = {}
    frame_counts = defaultdict(int)
    element_labels = set()
    node_rows_seen = 0

    with open_gzip_text(node_input, "rt") as stream:
        reader = csv.DictReader(stream)
        required = set([
            "frame_index", "time", "element_label",
            "SDEG_mean", "SDEG_max", "NEEQ_mean", "DMICRTMAXVAL_max"
        ])
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(
                "Node input missing required columns: %s"
                % ", ".join(sorted(missing))
            )

        for row in reader:
            frame_index = int(row["frame_index"])
            time_value = finite_float(row["time"], "time")
            label = int(row["element_label"])

            if frame_index in frame_times:
                if abs(frame_times[frame_index] - time_value) > 1.0e-12:
                    raise RuntimeError(
                        "Inconsistent times within frame %d." % frame_index
                    )
            else:
                frame_times[frame_index] = time_value

            frame_counts[frame_index] += 1
            element_labels.add(label)
            node_rows_seen += 1

    frame_indices = sorted(frame_times.keys())
    times = [frame_times[x] for x in frame_indices]
    nframes = len(frame_indices)

    if nframes != EXPECTED_FRAMES:
        raise RuntimeError(
            "Expected %d frames; found %d." % (EXPECTED_FRAMES, nframes)
        )
    if len(element_labels) != EXPECTED_NODES:
        raise RuntimeError(
            "Expected %d elements; found %d."
            % (EXPECTED_NODES, len(element_labels))
        )
    if node_rows_seen != EXPECTED_NODE_ROWS:
        raise RuntimeError(
            "Expected %d node rows; found %d."
            % (EXPECTED_NODE_ROWS, node_rows_seen)
        )

    for frame_index in frame_indices:
        if frame_counts[frame_index] != EXPECTED_NODES:
            raise RuntimeError(
                "Frame %d has %d elements; expected %d."
                % (frame_index, frame_counts[frame_index], EXPECTED_NODES)
            )

    for i in range(1, nframes):
        if not times[i] > times[i - 1]:
            raise RuntimeError("Frame times must be strictly increasing.")

    frame_position = dict(
        (frame_index, position)
        for position, frame_index in enumerate(frame_indices)
    )
    labels = sorted(element_labels)

    # ---------------------------------------------------------------
    # Pass 2: load only the time series needed to calculate backward rates.
    # ---------------------------------------------------------------
    series = {}
    for label in labels:
        series[label] = {}
        for field_name in SERIES_FIELDS:
            series[label][field_name] = array("d", [NAN]) * nframes

    with open_gzip_text(node_input, "rt") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            label = int(row["element_label"])
            pos = frame_position[int(row["frame_index"])]
            for field_name in SERIES_FIELDS:
                value = finite_float(row[field_name], field_name)
                if not math.isnan(series[label][field_name][pos]):
                    raise RuntimeError(
                        "Duplicate node row: element=%d frame=%d"
                        % (label, frame_indices[pos])
                    )
                series[label][field_name][pos] = value

    for label in labels:
        for field_name in SERIES_FIELDS:
            values = series[label][field_name]
            for pos, value in enumerate(values):
                if math.isnan(value) or math.isinf(value):
                    raise RuntimeError(
                        "Missing/non-finite %s for element %d at frame %d."
                        % (field_name, label, frame_indices[pos])
                    )

    # Backward derivatives use current and past values only.
    # At the first frame, the rate is set to zero and marked invalid.
    rates = {}
    for label in labels:
        rates[label] = {}
        for source_name, rate_name in [
            ("SDEG_mean", "dSDEG_mean_dt"),
            ("SDEG_max", "dSDEG_max_dt"),
            ("NEEQ_mean", "dNEEQ_mean_dt")
        ]:
            rate_values = array("d", [0.0]) * nframes
            for pos in range(1, nframes):
                dt = times[pos] - times[pos - 1]
                rate_values[pos] = (
                    series[label][source_name][pos]
                    - series[label][source_name][pos - 1]
                ) / dt
            rates[label][rate_name] = rate_values

    # ---------------------------------------------------------------
    # Output 1: causal node features.
    # Drop the non-causal central derivatives and DMICRTMAXVAL derivative.
    # ---------------------------------------------------------------
    causal_node_path = os.path.join(
        output_dir, "coh_dynamic_node_features_causal.csv.gz"
    )
    node_rows_written = 0

    with open_gzip_text(node_input, "rt") as input_stream, \
         open_gzip_text(causal_node_path, "wt") as output_stream:

        reader = csv.DictReader(input_stream)
        original_fields = list(reader.fieldnames)
        removed = set([
            "dSDEG_mean_dt",
            "dSDEG_max_dt",
            "dNEEQ_mean_dt",
            "dDMICRTMAXVAL_max_dt"
        ])
        output_fields = [x for x in original_fields if x not in removed]
        output_fields.extend([
            "dSDEG_mean_dt",
            "dSDEG_max_dt",
            "dNEEQ_mean_dt",
            "history_derivative_valid"
        ])

        writer = csv.DictWriter(output_stream, fieldnames=output_fields)
        writer.writeheader()

        for row in reader:
            label = int(row["element_label"])
            pos = frame_position[int(row["frame_index"])]

            row.pop("dSDEG_mean_dt", None)
            row.pop("dSDEG_max_dt", None)
            row.pop("dNEEQ_mean_dt", None)
            row.pop("dDMICRTMAXVAL_max_dt", None)

            row["dSDEG_mean_dt"] = "%.16g" % rates[label]["dSDEG_mean_dt"][pos]
            row["dSDEG_max_dt"] = "%.16g" % rates[label]["dSDEG_max_dt"][pos]
            row["dNEEQ_mean_dt"] = "%.16g" % rates[label]["dNEEQ_mean_dt"][pos]
            row["history_derivative_valid"] = 0 if pos == 0 else 1

            writer.writerow(row)
            node_rows_written += 1

    if node_rows_written != EXPECTED_NODE_ROWS:
        raise RuntimeError(
            "Causal node rows %d != expected %d."
            % (node_rows_written, EXPECTED_NODE_ROWS)
        )

    # ---------------------------------------------------------------
    # Output 2: causal spatial-edge features.
    # Replace central-difference endpoint rates with backward rates.
    # ---------------------------------------------------------------
    causal_edge_path = os.path.join(
        output_dir, "coh_dynamic_spatial_edge_features_causal.csv.gz"
    )
    edge_rows_written = 0

    with open_gzip_text(edge_input, "rt") as input_stream, \
         open_gzip_text(causal_edge_path, "wt") as output_stream:

        reader = csv.DictReader(input_stream)
        output_fields = list(reader.fieldnames)
        if "history_derivative_valid" not in output_fields:
            output_fields.append("history_derivative_valid")

        writer = csv.DictWriter(output_stream, fieldnames=output_fields)
        writer.writeheader()

        for row in reader:
            pos = frame_position[int(row["frame_index"])]
            source = int(row["source_element"])
            target = int(row["target_element"])

            source_rate = rates[source]["dSDEG_max_dt"][pos]
            target_rate = rates[target]["dSDEG_max_dt"][pos]

            row["source_dSDEG_max_dt"] = "%.16g" % source_rate
            row["target_dSDEG_max_dt"] = "%.16g" % target_rate
            row["abs_SDEG_rate_jump"] = "%.16g" % abs(
                source_rate - target_rate
            )
            row["history_derivative_valid"] = 0 if pos == 0 else 1

            writer.writerow(row)
            edge_rows_written += 1

    if edge_rows_written != EXPECTED_EDGE_ROWS:
        raise RuntimeError(
            "Causal spatial-edge rows %d != expected %d."
            % (edge_rows_written, EXPECTED_EDGE_ROWS)
        )

    # ---------------------------------------------------------------
    # Output 3: one-step-ahead targets, kept separate from model inputs.
    # ---------------------------------------------------------------
    target_path = os.path.join(
        output_dir, "coh_one_step_prediction_targets.csv.gz"
    )
    target_rows_written = 0

    target_fields = [
        "input_frame_index",
        "target_frame_index",
        "input_time",
        "target_time",
        "delta_time",
        "element_label",
        "target_SDEG_mean",
        "target_SDEG_max",
        "target_NEEQ_mean",
        "target_DMICRTMAXVAL_max",
        "target_damage_class",
        "target_crosses_SDEG_0_1",
        "target_crosses_SDEG_0_9"
    ]

    with open_gzip_text(temporal_input, "rt") as input_stream, \
         open_gzip_text(target_path, "wt") as output_stream:

        reader = csv.DictReader(input_stream)
        required = set([
            "element_label", "from_frame_index", "to_frame_index",
            "from_time", "to_time", "delta_time",
            "SDEG_max_start", "SDEG_max_end",
            "SDEG_mean_end", "NEEQ_mean_end", "DMICRTMAXVAL_end"
        ])
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(
                "Temporal input missing target columns: %s"
                % ", ".join(sorted(missing))
            )

        writer = csv.DictWriter(output_stream, fieldnames=target_fields)
        writer.writeheader()

        for row in reader:
            source_sdeg = finite_float(row["SDEG_max_start"], "SDEG_max_start")
            target_sdeg = finite_float(row["SDEG_max_end"], "SDEG_max_end")
            target_mean = finite_float(row["SDEG_mean_end"], "SDEG_mean_end")
            target_neeq = finite_float(row["NEEQ_mean_end"], "NEEQ_mean_end")
            target_criterion = finite_float(
                row["DMICRTMAXVAL_end"], "DMICRTMAXVAL_end"
            )

            writer.writerow({
                "input_frame_index": int(row["from_frame_index"]),
                "target_frame_index": int(row["to_frame_index"]),
                "input_time": row["from_time"],
                "target_time": row["to_time"],
                "delta_time": row["delta_time"],
                "element_label": int(row["element_label"]),
                "target_SDEG_mean": "%.16g" % target_mean,
                "target_SDEG_max": "%.16g" % target_sdeg,
                "target_NEEQ_mean": "%.16g" % target_neeq,
                "target_DMICRTMAXVAL_max": "%.16g" % target_criterion,
                "target_damage_class": damage_class(target_sdeg),
                "target_crosses_SDEG_0_1": int(
                    source_sdeg < DAMAGE_THRESHOLD
                    and target_sdeg >= DAMAGE_THRESHOLD
                ),
                "target_crosses_SDEG_0_9": int(
                    source_sdeg < SEVERE_THRESHOLD
                    and target_sdeg >= SEVERE_THRESHOLD
                )
            })
            target_rows_written += 1

    if target_rows_written != EXPECTED_TARGET_ROWS:
        raise RuntimeError(
            "Prediction target rows %d != expected %d."
            % (target_rows_written, EXPECTED_TARGET_ROWS)
        )

    # ---------------------------------------------------------------
    # Output 4: report.
    # ---------------------------------------------------------------
    dt_values = [
        times[i] - times[i - 1] for i in range(1, len(times))
    ]

    summary_path = os.path.join(
        output_dir, "PF04C_BASE_HR_04C8R_causal_summary.txt"
    )
    lines = [
        "PF-CZM-04C8R CAUSAL FEATURE EXPORT",
        "Input folder: " + input_dir,
        "Output folder: " + output_dir,
        "Elements: %d" % len(labels),
        "Complete frames: %d" % nframes,
        "Input node rows: %d" % node_rows_seen,
        "Causal node rows written: %d" % node_rows_written,
        "Causal spatial-edge rows written: %d" % edge_rows_written,
        "One-step target rows written: %d" % target_rows_written,
        "Time range: %.12g to %.12g s" % (times[0], times[-1]),
        "Time-step range: %.12g to %.12g s" % (min(dt_values), max(dt_values)),
        "",
        "CAUSALITY RULES:",
        "- Backward differences use only the current and preceding frames.",
        "- At the first frame, derivatives are set to zero and history_derivative_valid=0.",
        "- At later frames, history_derivative_valid=1.",
        "- DMICRTMAXVAL_max is retained as a state variable.",
        "- Its derivative is omitted because it is a maximum-history criterion, not an instantaneous physical rate.",
        "- Current-frame node/edge features are separate from next-frame prediction targets.",
        "- The original 04C8 outputs are not modified.",
        "",
        "OUTPUT FILES:",
        "  coh_dynamic_node_features_causal.csv.gz",
        "  coh_dynamic_spatial_edge_features_causal.csv.gz",
        "  coh_one_step_prediction_targets.csv.gz",
        "  PF04C_BASE_HR_04C8R_causal_summary.txt",
        "",
        "LIMITATION:",
        "These files represent one FE simulation case. They are suitable for pipeline",
        "development and within-case diagnostics, not an independent generalization claim.",
        "Do not randomly split rows or frames into train/test sets and report that as",
        "independent validation. Additional independent FE cases are required."
    ]
    write_summary(summary_path, lines)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
