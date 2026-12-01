# PF_CZM_04C8_DYNAMIC_GRAPH_FEATURES.py
#
# PF-CZM-04C8: construct time-dependent node features, spatial-edge features,
# and temporal self-links from the validated PF-CZM-04C6 extraction and 04C7 graph.
#
# IMPORTANT:
# - This script does NOT open or modify the Abaqus ODB.
# - It does NOT rerun the finite-element simulation.
# - It does NOT create learned edge weights. It exports raw, physically interpretable
#   features so we can compare static and learnable damage-aware graph models.
# - MMIXDME is deliberately excluded because -1 is a pre-initiation sentinel.
#
# Run command and all folder instructions are provided in the ChatGPT conversation.
# No README or command-instruction file is included in this package.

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
EXPECTED_SPATIAL_EDGES = 1004
EXPECTED_FRAMES = 541
EXPECTED_NODE_ROWS = EXPECTED_NODES * EXPECTED_FRAMES
EXPECTED_SPATIAL_EDGE_ROWS = EXPECTED_SPATIAL_EDGES * EXPECTED_FRAMES
EXPECTED_TEMPORAL_EDGE_ROWS = EXPECTED_NODES * (EXPECTED_FRAMES - 1)

SCALAR_FIELDS = [
    "SDEG_mean",
    "SDEG_max",
    "NEEQ_mean",
    "NEEQ_max",
    "DMICRTMAXVAL_max"
]
VECTOR_FIELDS = ["S", "LE"]
NCOMP = 6
NAN = float("nan")
DAMAGE_THRESHOLD = 0.1
SEVERE_THRESHOLD = 0.9


def parse_vector(text, expected=NCOMP):
    parts = [x.strip() for x in str(text).split(";") if x.strip() != ""]
    if len(parts) != expected:
        raise ValueError(
            "Expected %d vector components, found %d in %r"
            % (expected, len(parts), text)
        )
    values = [float(x) for x in parts]
    for value in values:
        if math.isnan(value) or math.isinf(value):
            raise ValueError("Non-finite vector component in %r" % text)
    return values


def parse_finite_float(text, field_name):
    value = float(text)
    if math.isnan(value) or math.isinf(value):
        raise ValueError("Non-finite value in field %s: %r" % (field_name, text))
    return value


def open_csv(path, compressed=False):
    if compressed:
        return gzip.open(path, "wt", newline="", compresslevel=1)
    return open(path, "w", newline="")


def derivative(values, times, index):
    """First derivative using actual, possibly nonuniform, frame times."""
    n = len(times)
    if n <= 1:
        return 0.0
    if index == 0:
        return (values[1] - values[0]) / (times[1] - times[0])
    if index == n - 1:
        return (values[n - 1] - values[n - 2]) / (times[n - 1] - times[n - 2])
    return (values[index + 1] - values[index - 1]) / (
        times[index + 1] - times[index - 1]
    )


def l2(values):
    return math.sqrt(sum(x * x for x in values))


def damage_class(value):
    if value < DAMAGE_THRESHOLD:
        return 0
    if value < SEVERE_THRESHOLD:
        return 1
    return 2


def write_rows(path, fieldnames, rows, compressed=False):
    with open_csv(path, compressed) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Build PF-CZM time-dependent graph features from 04C6/04C7 CSV files."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--input", default=None)
    parser.add_argument("--graph", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = os.path.abspath(args.root)

    input_dir = args.input or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "extracted", JOB
    )
    graph_dir = args.graph or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "graph_analysis", JOB
    )
    output_dir = args.output or os.path.join(
        graph_dir, "dynamic_features"
    )

    feature_path = os.path.join(input_dir, "coh_element_frame_features.csv.gz")
    node_path = os.path.join(graph_dir, "coh_graph_nodes.csv")
    edge_path = os.path.join(graph_dir, "coh_graph_edges.csv")

    for path in [feature_path, node_path, edge_path]:
        if not os.path.isfile(path):
            raise RuntimeError("Required input file not found: " + path)

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    # ---------------------------------------------------------------
    # 1. Read the static graph nodes.
    # ---------------------------------------------------------------
    nodes = {}
    with open(node_path, "r", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            label = int(row["element_label"])
            if label in nodes:
                raise RuntimeError("Duplicate graph node for element %d" % label)
            nodes[label] = {
                "graph_node_id": int(row["graph_node_id"]),
                "centroid_x": float(row["centroid_x"]),
                "centroid_z": float(row["centroid_z"]),
                "grid_column": int(row["grid_column"]),
                "grid_row": int(row["grid_row"]),
                "degree": int(row["degree"])
            }

    if len(nodes) != EXPECTED_NODES:
        raise RuntimeError(
            "Expected %d graph nodes, found %d." % (EXPECTED_NODES, len(nodes))
        )

    labels = sorted(nodes.keys())

    # ---------------------------------------------------------------
    # 2. Read and validate static spatial edges.
    # ---------------------------------------------------------------
    edges = []
    adjacency = dict((label, []) for label in labels)

    with open(edge_path, "r", newline="") as stream:
        reader = csv.DictReader(stream)
        seen_edges = set()
        for row in reader:
            source = int(row["source_element"])
            target = int(row["target_element"])
            shared = int(row["shared_node_count"])
            distance = float(row["centroid_distance"])

            if source not in nodes or target not in nodes:
                raise RuntimeError("Graph edge references an unknown element.")
            if source == target:
                raise RuntimeError("Self-edge found in static spatial graph.")
            if shared != 4:
                raise RuntimeError(
                    "Expected face-sharing edges with 4 common nodes; found %d."
                    % shared
                )
            key = tuple(sorted((source, target)))
            if key in seen_edges:
                raise RuntimeError("Duplicate undirected edge: %s" % str(key))
            seen_edges.add(key)

            edge = {
                "source_element": source,
                "target_element": target,
                "shared_node_count": shared,
                "dx": float(row["dx"]),
                "dz": float(row["dz"]),
                "centroid_distance": distance,
                "edge_direction": row["edge_direction"]
            }
            edges.append(edge)
            adjacency[source].append((target, distance))
            adjacency[target].append((source, distance))

    if len(edges) != EXPECTED_SPATIAL_EDGES:
        raise RuntimeError(
            "Expected %d spatial edges, found %d."
            % (EXPECTED_SPATIAL_EDGES, len(edges))
        )

    # Validate degree sequence against the mesh-derived graph.
    for label in labels:
        if len(adjacency[label]) != nodes[label]["degree"]:
            raise RuntimeError(
                "Degree mismatch for element %d: graph CSV=%d, edge list=%d"
                % (label, nodes[label]["degree"], len(adjacency[label]))
            )

    # ---------------------------------------------------------------
    # 3. First pass through element-frame data: identify complete frames.
    # ---------------------------------------------------------------
    frame_times = {}
    frame_counts = defaultdict(int)
    with gzip.open(feature_path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        required_columns = set(
            ["frame_index", "time", "element_label"] + SCALAR_FIELDS
            + ["S_mean_components", "LE_mean_components"]
        )
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise RuntimeError(
                "Element feature CSV is missing columns: %s"
                % ", ".join(sorted(missing_columns))
            )

        total_rows = 0
        for row in reader:
            frame_index = int(row["frame_index"])
            time_value = parse_finite_float(row["time"], "time")
            label = int(row["element_label"])
            if label not in nodes:
                raise RuntimeError(
                    "Feature row references unknown element %d." % label
                )
            if frame_index in frame_times:
                if abs(frame_times[frame_index] - time_value) > 1.0e-12:
                    raise RuntimeError(
                        "Inconsistent time values within frame %d." % frame_index
                    )
            else:
                frame_times[frame_index] = time_value
            frame_counts[frame_index] += 1
            total_rows += 1

    ordered_frame_indices = sorted(frame_times.keys())
    times = [frame_times[i] for i in ordered_frame_indices]
    nframes = len(ordered_frame_indices)

    if nframes != EXPECTED_FRAMES:
        raise RuntimeError(
            "Expected %d complete cohesive frames, found %d."
            % (EXPECTED_FRAMES, nframes)
        )
    if total_rows != EXPECTED_NODE_ROWS:
        raise RuntimeError(
            "Expected %d element-frame rows, found %d."
            % (EXPECTED_NODE_ROWS, total_rows)
        )
    for frame_index in ordered_frame_indices:
        if frame_counts[frame_index] != EXPECTED_NODES:
            raise RuntimeError(
                "Frame %d has %d rows; expected %d."
                % (frame_index, frame_counts[frame_index], EXPECTED_NODES)
            )
    for i in range(1, nframes):
        if not times[i] > times[i - 1]:
            raise RuntimeError("Frame times are not strictly increasing.")

    frame_position = dict(
        (frame_index, i) for i, frame_index in enumerate(ordered_frame_indices)
    )

    # ---------------------------------------------------------------
    # 4. Allocate compact per-element time series.
    # ---------------------------------------------------------------
    series = {}
    for label in labels:
        fields = {}
        for name in SCALAR_FIELDS:
            fields[name] = array("d", [NAN]) * nframes
        for name in VECTOR_FIELDS:
            for component in range(NCOMP):
                fields["%s_%d" % (name, component)] = array("d", [NAN]) * nframes
        series[label] = fields

    # ---------------------------------------------------------------
    # 5. Second pass: populate the time series and validate all rows.
    # ---------------------------------------------------------------
    with gzip.open(feature_path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            label = int(row["element_label"])
            frame_index = int(row["frame_index"])
            pos = frame_position[frame_index]
            fields = series[label]

            if not math.isnan(fields["SDEG_max"][pos]):
                raise RuntimeError(
                    "Duplicate element-frame feature row: element=%d frame=%d"
                    % (label, frame_index)
                )

            for name in SCALAR_FIELDS:
                fields[name][pos] = parse_finite_float(row[name], name)

            stress = parse_vector(row["S_mean_components"])
            strain = parse_vector(row["LE_mean_components"])
            for j in range(NCOMP):
                fields["S_%d" % j][pos] = stress[j]
                fields["LE_%d" % j][pos] = strain[j]

    for label in labels:
        for name, values in series[label].items():
            for pos, value in enumerate(values):
                if math.isnan(value) or math.isinf(value):
                    raise RuntimeError(
                        "Missing/non-finite value: element=%d field=%s frame=%d"
                        % (label, name, ordered_frame_indices[pos])
                    )

    # ---------------------------------------------------------------
    # 6. Compute time derivatives using the actual ODB frame times.
    # ---------------------------------------------------------------
    derivatives = {}
    derivative_names = [
        "dSDEG_mean_dt",
        "dSDEG_max_dt",
        "dNEEQ_mean_dt",
        "dDMICRTMAXVAL_max_dt"
    ]
    derivative_source = {
        "dSDEG_mean_dt": "SDEG_mean",
        "dSDEG_max_dt": "SDEG_max",
        "dNEEQ_mean_dt": "NEEQ_mean",
        "dDMICRTMAXVAL_max_dt": "DMICRTMAXVAL_max"
    }

    for label in labels:
        derivatives[label] = {}
        for derivative_name in derivative_names:
            source_name = derivative_source[derivative_name]
            source_values = series[label][source_name]
            out = array("d", [0.0]) * nframes
            for pos in range(nframes):
                out[pos] = derivative(source_values, times, pos)
            derivatives[label][derivative_name] = out

    # ---------------------------------------------------------------
    # 7. Prepare outputs.
    # ---------------------------------------------------------------
    node_output = os.path.join(output_dir, "coh_dynamic_node_features.csv.gz")
    spatial_output = os.path.join(
        output_dir, "coh_dynamic_spatial_edge_features.csv.gz"
    )
    temporal_output = os.path.join(
        output_dir, "coh_temporal_self_links.csv.gz"
    )
    frame_output = os.path.join(
        output_dir, "coh_dynamic_graph_frame_summary.csv"
    )
    summary_output = os.path.join(
        output_dir, "PF04C_BASE_HR_04C8_summary.txt"
    )

    node_columns = [
        "frame_index", "time", "element_label", "graph_node_id",
        "centroid_x", "centroid_z", "grid_column", "grid_row", "degree",
        "SDEG_mean", "SDEG_max", "NEEQ_mean", "NEEQ_max",
        "DMICRTMAXVAL_max",
        "dSDEG_mean_dt", "dSDEG_max_dt", "dNEEQ_mean_dt",
        "dDMICRTMAXVAL_max_dt",
        "neighbor_mean_SDEG_max", "neighbor_max_SDEG_max",
        "mean_abs_neighbor_SDEG_jump", "max_neighbor_SDEG_gradient",
        "damage_class", "newly_crossed_SDEG_0_1",
        "newly_crossed_SDEG_0_9", "front_candidate"
    ]

    spatial_columns = [
        "frame_index", "time", "source_element", "target_element",
        "edge_direction", "dx", "dz", "centroid_distance",
        "source_SDEG_max", "target_SDEG_max",
        "mean_endpoint_SDEG_max", "abs_SDEG_jump", "abs_SDEG_gradient",
        "source_dSDEG_max_dt", "target_dSDEG_max_dt",
        "abs_SDEG_rate_jump",
        "source_NEEQ_mean", "target_NEEQ_mean",
        "abs_NEEQ_jump", "abs_NEEQ_gradient",
        "source_DMICRTMAXVAL_max", "target_DMICRTMAXVAL_max",
        "abs_DMICRTMAXVAL_jump",
        "stress_jump_l2", "strain_jump_l2",
        "delta_S11", "delta_S22", "delta_S33",
        "delta_S12", "delta_S13", "delta_S23",
        "delta_LE11", "delta_LE22", "delta_LE33",
        "delta_LE12", "delta_LE13", "delta_LE23",
        "source_damage_class", "target_damage_class",
        "damage_front_edge_flag"
    ]

    temporal_columns = [
        "element_label", "graph_node_id",
        "from_frame_index", "to_frame_index",
        "from_time", "to_time", "delta_time",
        "SDEG_max_start", "SDEG_max_end", "delta_SDEG_max",
        "SDEG_mean_start", "SDEG_mean_end", "delta_SDEG_mean",
        "NEEQ_mean_start", "NEEQ_mean_end", "delta_NEEQ_mean",
        "DMICRTMAXVAL_start", "DMICRTMAXVAL_end",
        "delta_DMICRTMAXVAL",
        "dSDEG_max_dt", "dSDEG_mean_dt", "dNEEQ_mean_dt"
    ]

    frame_columns = [
        "frame_index", "time",
        "interface_mean_SDEG", "interface_max_SDEG",
        "elements_SDEG_gt_0", "elements_SDEG_ge_0_1",
        "elements_SDEG_ge_0_9",
        "spatial_edges_crossing_SDEG_0_1",
        "mean_abs_edge_SDEG_jump",
        "max_abs_edge_SDEG_gradient",
        "mean_abs_edge_NEEQ_gradient"
    ]

    # ---------------------------------------------------------------
    # 8. Stream node, spatial-edge, temporal-link and frame summaries.
    # ---------------------------------------------------------------
    total_node_rows = 0
    total_spatial_rows = 0
    total_temporal_rows = 0
    frame_summary_rows = []

    with open_csv(node_output, True) as node_stream, \
         open_csv(spatial_output, True) as spatial_stream, \
         open_csv(temporal_output, True) as temporal_stream:

        node_writer = csv.DictWriter(node_stream, fieldnames=node_columns)
        spatial_writer = csv.DictWriter(spatial_stream, fieldnames=spatial_columns)
        temporal_writer = csv.DictWriter(temporal_stream, fieldnames=temporal_columns)

        node_writer.writeheader()
        spatial_writer.writeheader()
        temporal_writer.writeheader()

        for pos, frame_index in enumerate(ordered_frame_indices):
            time_value = times[pos]
            current_sdeg = {}
            current_class = {}
            current_node_rows = {}

            # Node state and local graph-neighbour features.
            for label in labels:
                fields = series[label]
                sdeg_mean = fields["SDEG_mean"][pos]
                sdeg_max = fields["SDEG_max"][pos]
                neeq_mean = fields["NEEQ_mean"][pos]
                neeq_max = fields["NEEQ_max"][pos]
                dmicrt = fields["DMICRTMAXVAL_max"][pos]

                current_sdeg[label] = sdeg_max
                current_class[label] = damage_class(sdeg_max)

            for label in labels:
                fields = series[label]
                neighbor_labels = [x[0] for x in adjacency[label]]
                neighbor_distances = dict(adjacency[label])
                neighbor_sdeg = [current_sdeg[x] for x in neighbor_labels]
                neighbor_mean = sum(neighbor_sdeg) / float(len(neighbor_sdeg))
                neighbor_max = max(neighbor_sdeg)

                jumps = [
                    abs(current_sdeg[label] - current_sdeg[n])
                    for n in neighbor_labels
                ]
                gradients = [
                    abs(current_sdeg[label] - current_sdeg[n])
                    / neighbor_distances[n]
                    for n in neighbor_labels
                ]

                sdeg_now = fields["SDEG_max"][pos]
                previous_sdeg = fields["SDEG_max"][pos - 1] if pos > 0 else sdeg_now
                previous_class = damage_class(previous_sdeg)

                new_01 = int(
                    pos > 0
                    and previous_sdeg < DAMAGE_THRESHOLD
                    and sdeg_now >= DAMAGE_THRESHOLD
                )
                new_09 = int(
                    pos > 0
                    and previous_sdeg < SEVERE_THRESHOLD
                    and sdeg_now >= SEVERE_THRESHOLD
                )
                class_now = current_class[label]
                front_candidate = int(
                    (DAMAGE_THRESHOLD <= sdeg_now < SEVERE_THRESHOLD)
                    or any(
                        current_class[label] != current_class[n]
                        for n in neighbor_labels
                    )
                )

                row = {
                    "frame_index": frame_index,
                    "time": "%.12g" % time_value,
                    "element_label": label,
                    "graph_node_id": nodes[label]["graph_node_id"],
                    "centroid_x": nodes[label]["centroid_x"],
                    "centroid_z": nodes[label]["centroid_z"],
                    "grid_column": nodes[label]["grid_column"],
                    "grid_row": nodes[label]["grid_row"],
                    "degree": nodes[label]["degree"],
                    "SDEG_mean": fields["SDEG_mean"][pos],
                    "SDEG_max": sdeg_now,
                    "NEEQ_mean": fields["NEEQ_mean"][pos],
                    "NEEQ_max": fields["NEEQ_max"][pos],
                    "DMICRTMAXVAL_max": fields["DMICRTMAXVAL_max"][pos],
                    "dSDEG_mean_dt": derivatives[label]["dSDEG_mean_dt"][pos],
                    "dSDEG_max_dt": derivatives[label]["dSDEG_max_dt"][pos],
                    "dNEEQ_mean_dt": derivatives[label]["dNEEQ_mean_dt"][pos],
                    "dDMICRTMAXVAL_max_dt": derivatives[label]["dDMICRTMAXVAL_max_dt"][pos],
                    "neighbor_mean_SDEG_max": neighbor_mean,
                    "neighbor_max_SDEG_max": neighbor_max,
                    "mean_abs_neighbor_SDEG_jump": sum(jumps) / float(len(jumps)),
                    "max_neighbor_SDEG_gradient": max(gradients),
                    "damage_class": class_now,
                    "newly_crossed_SDEG_0_1": new_01,
                    "newly_crossed_SDEG_0_9": new_09,
                    "front_candidate": front_candidate
                }
                node_writer.writerow(row)
                current_node_rows[label] = row
                total_node_rows += 1

            # Spatial edges: raw endpoint and mechanical contrast features.
            frame_sdeg_jumps = []
            frame_sdeg_gradients = []
            frame_neeq_gradients = []
            front_edge_count = 0

            for edge in edges:
                source = edge["source_element"]
                target = edge["target_element"]
                distance = edge["centroid_distance"]

                fs = series[source]
                ft = series[target]

                source_sdeg = fs["SDEG_max"][pos]
                target_sdeg = ft["SDEG_max"][pos]
                sdeg_jump = abs(source_sdeg - target_sdeg)
                sdeg_gradient = sdeg_jump / distance

                source_neeq = fs["NEEQ_mean"][pos]
                target_neeq = ft["NEEQ_mean"][pos]
                neeq_jump = abs(source_neeq - target_neeq)
                neeq_gradient = neeq_jump / distance

                delta_s = [
                    fs["S_%d" % j][pos] - ft["S_%d" % j][pos]
                    for j in range(NCOMP)
                ]
                delta_le = [
                    fs["LE_%d" % j][pos] - ft["LE_%d" % j][pos]
                    for j in range(NCOMP)
                ]

                src_class = current_class[source]
                tgt_class = current_class[target]
                front_edge = int(
                    (source_sdeg >= DAMAGE_THRESHOLD)
                    != (target_sdeg >= DAMAGE_THRESHOLD)
                )
                front_edge_count += front_edge

                row = {
                    "frame_index": frame_index,
                    "time": "%.12g" % time_value,
                    "source_element": source,
                    "target_element": target,
                    "edge_direction": edge["edge_direction"],
                    "dx": edge["dx"],
                    "dz": edge["dz"],
                    "centroid_distance": distance,
                    "source_SDEG_max": source_sdeg,
                    "target_SDEG_max": target_sdeg,
                    "mean_endpoint_SDEG_max": 0.5 * (source_sdeg + target_sdeg),
                    "abs_SDEG_jump": sdeg_jump,
                    "abs_SDEG_gradient": sdeg_gradient,
                    "source_dSDEG_max_dt": derivatives[source]["dSDEG_max_dt"][pos],
                    "target_dSDEG_max_dt": derivatives[target]["dSDEG_max_dt"][pos],
                    "abs_SDEG_rate_jump": abs(
                        derivatives[source]["dSDEG_max_dt"][pos]
                        - derivatives[target]["dSDEG_max_dt"][pos]
                    ),
                    "source_NEEQ_mean": source_neeq,
                    "target_NEEQ_mean": target_neeq,
                    "abs_NEEQ_jump": neeq_jump,
                    "abs_NEEQ_gradient": neeq_gradient,
                    "source_DMICRTMAXVAL_max": fs["DMICRTMAXVAL_max"][pos],
                    "target_DMICRTMAXVAL_max": ft["DMICRTMAXVAL_max"][pos],
                    "abs_DMICRTMAXVAL_jump": abs(
                        fs["DMICRTMAXVAL_max"][pos]
                        - ft["DMICRTMAXVAL_max"][pos]
                    ),
                    "stress_jump_l2": l2(delta_s),
                    "strain_jump_l2": l2(delta_le),
                    "delta_S11": delta_s[0],
                    "delta_S22": delta_s[1],
                    "delta_S33": delta_s[2],
                    "delta_S12": delta_s[3],
                    "delta_S13": delta_s[4],
                    "delta_S23": delta_s[5],
                    "delta_LE11": delta_le[0],
                    "delta_LE22": delta_le[1],
                    "delta_LE33": delta_le[2],
                    "delta_LE12": delta_le[3],
                    "delta_LE13": delta_le[4],
                    "delta_LE23": delta_le[5],
                    "source_damage_class": src_class,
                    "target_damage_class": tgt_class,
                    "damage_front_edge_flag": front_edge
                }
                spatial_writer.writerow(row)
                total_spatial_rows += 1

                frame_sdeg_jumps.append(sdeg_jump)
                frame_sdeg_gradients.append(sdeg_gradient)
                frame_neeq_gradients.append(neeq_gradient)

            # Temporal self-links: same cohesive element between adjacent frames.
            if pos < nframes - 1:
                next_frame_index = ordered_frame_indices[pos + 1]
                next_time = times[pos + 1]
                delta_time = next_time - time_value

                for label in labels:
                    fields = series[label]
                    row = {
                        "element_label": label,
                        "graph_node_id": nodes[label]["graph_node_id"],
                        "from_frame_index": frame_index,
                        "to_frame_index": next_frame_index,
                        "from_time": "%.12g" % time_value,
                        "to_time": "%.12g" % next_time,
                        "delta_time": delta_time,
                        "SDEG_max_start": fields["SDEG_max"][pos],
                        "SDEG_max_end": fields["SDEG_max"][pos + 1],
                        "delta_SDEG_max": fields["SDEG_max"][pos + 1] - fields["SDEG_max"][pos],
                        "SDEG_mean_start": fields["SDEG_mean"][pos],
                        "SDEG_mean_end": fields["SDEG_mean"][pos + 1],
                        "delta_SDEG_mean": fields["SDEG_mean"][pos + 1] - fields["SDEG_mean"][pos],
                        "NEEQ_mean_start": fields["NEEQ_mean"][pos],
                        "NEEQ_mean_end": fields["NEEQ_mean"][pos + 1],
                        "delta_NEEQ_mean": fields["NEEQ_mean"][pos + 1] - fields["NEEQ_mean"][pos],
                        "DMICRTMAXVAL_start": fields["DMICRTMAXVAL_max"][pos],
                        "DMICRTMAXVAL_end": fields["DMICRTMAXVAL_max"][pos + 1],
                        "delta_DMICRTMAXVAL": fields["DMICRTMAXVAL_max"][pos + 1] - fields["DMICRTMAXVAL_max"][pos],
                        "dSDEG_max_dt": derivatives[label]["dSDEG_max_dt"][pos],
                        "dSDEG_mean_dt": derivatives[label]["dSDEG_mean_dt"][pos],
                        "dNEEQ_mean_dt": derivatives[label]["dNEEQ_mean_dt"][pos]
                    }
                    temporal_writer.writerow(row)
                    total_temporal_rows += 1

            # Frame-level graph diagnostics.
            sdeg_values = [series[label]["SDEG_max"][pos] for label in labels]
            frame_summary_rows.append({
                "frame_index": frame_index,
                "time": "%.12g" % time_value,
                "interface_mean_SDEG": sum(
                    series[label]["SDEG_mean"][pos] for label in labels
                ) / float(len(labels)),
                "interface_max_SDEG": max(sdeg_values),
                "elements_SDEG_gt_0": sum(1 for x in sdeg_values if x > 0.0),
                "elements_SDEG_ge_0_1": sum(
                    1 for x in sdeg_values if x >= DAMAGE_THRESHOLD
                ),
                "elements_SDEG_ge_0_9": sum(
                    1 for x in sdeg_values if x >= SEVERE_THRESHOLD
                ),
                "spatial_edges_crossing_SDEG_0_1": front_edge_count,
                "mean_abs_edge_SDEG_jump": sum(frame_sdeg_jumps) / float(len(frame_sdeg_jumps)),
                "max_abs_edge_SDEG_gradient": max(frame_sdeg_gradients),
                "mean_abs_edge_NEEQ_gradient": sum(frame_neeq_gradients) / float(len(frame_neeq_gradients))
            })

    write_rows(frame_output, frame_columns, frame_summary_rows, compressed=False)

    if total_node_rows != EXPECTED_NODE_ROWS:
        raise RuntimeError(
            "Node output row count %d != expected %d."
            % (total_node_rows, EXPECTED_NODE_ROWS)
        )
    if total_spatial_rows != EXPECTED_SPATIAL_EDGE_ROWS:
        raise RuntimeError(
            "Spatial edge output row count %d != expected %d."
            % (total_spatial_rows, EXPECTED_SPATIAL_EDGE_ROWS)
        )
    if total_temporal_rows != EXPECTED_TEMPORAL_EDGE_ROWS:
        raise RuntimeError(
            "Temporal edge output row count %d != expected %d."
            % (total_temporal_rows, EXPECTED_TEMPORAL_EDGE_ROWS)
        )

    summary_lines = [
        "PF-CZM-04C8 DYNAMIC GRAPH FEATURE CONSTRUCTION",
        "Input element-frame rows: %d" % total_rows,
        "Static graph nodes: %d" % len(nodes),
        "Static spatial edges: %d" % len(edges),
        "Complete cohesive frames: %d" % nframes,
        "Dynamic node-feature rows: %d" % total_node_rows,
        "Dynamic spatial-edge rows: %d" % total_spatial_rows,
        "Temporal self-link rows: %d" % total_temporal_rows,
        "First time: %.12g s" % times[0],
        "Last time: %.12g s" % times[-1],
        "Minimum time increment: %.12g s" % min(
            times[i + 1] - times[i] for i in range(nframes - 1)
        ),
        "Maximum time increment: %.12g s" % max(
            times[i + 1] - times[i] for i in range(nframes - 1)
        ),
        "Damage class: 0 means SDEG<0.1; 1 means 0.1<=SDEG<0.9; 2 means SDEG>=0.9.",
        "Newly-crossed flags identify first crossing of the selected SDEG threshold.",
        "Front candidate is a diagnostic flag: intermediate SDEG or a threshold-state change to a neighbour.",
        "Spatial edge features include damage contrast/gradient, rates, NEEQ contrast, stress jump and strain jump.",
        "Temporal self-links connect the same cohesive element between consecutive complete frames.",
        "MMIXDME is excluded because -1 is a pre-initiation sentinel; do not average sentinel values.",
        "No learned edge weights or adaptive gates are imposed in this stage.",
        "No normalization, smoothing, interpolation, or modification of the FE data is performed.",
        "",
        "OUTPUTS:",
        "  " + node_output,
        "  " + spatial_output,
        "  " + temporal_output,
        "  " + frame_output,
        "",
        "RESEARCH NOTE:",
        "This stage constructs candidate spatiotemporal graph inputs. It does not demonstrate",
        "that a graph-adaptive coupling model is novel or superior. That requires training,",
        "independent simulation cases, ablations, and comparisons against static-graph and",
        "Broyden/interface-coupling baselines."
    ]

    with open(summary_output, "w") as stream:
        stream.write("\n".join(summary_lines) + "\n")

    print("\n".join(summary_lines))
    print("")
    print("OUTPUT FOLDER: " + output_dir)
    print("SUMMARY: " + summary_output)


if __name__ == "__main__":
    main()
