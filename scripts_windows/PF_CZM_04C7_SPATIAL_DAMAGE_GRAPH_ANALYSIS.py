# PF_CZM_04C7_SPATIAL_DAMAGE_GRAPH_ANALYSIS.py
# Post-processes the PF-CZM-04C6 extracted CSV dataset.
# No ODB access and no third-party packages are required.
#
# RUN FROM:
#   C:\Users\rrb225_lehigh\Pictures\ODBS
#
# COMMAND:
#   abaqus python scripts\PF_CZM_04C7_SPATIAL_DAMAGE_GRAPH_ANALYSIS.py --root .
#
# INPUT FOLDER:
#   results\PF_CZM_04C1_K11\extracted\PF04C_BASE_HR\
#
# OUTPUT FOLDER:
#   results\PF_CZM_04C1_K11\graph_analysis\PF04C_BASE_HR\
#
# READ-ONLY: all input CSV files are read-only; new files are written separately.

from __future__ import print_function
import argparse
import csv
import gzip
import html
import math
import os
from collections import Counter, defaultdict
from itertools import groupby

JOB = "PF04C_BASE_HR"
EXPECTED_ELEMENTS = 576
EXPECTED_FRAMES = 541
EXPECTED_EDGES = 1004
SELECTED_FRAMES = [282, 298, 323, 542]
DAMAGE_THRESHOLDS = [0.0, 0.1, 0.5, 0.9]


def fnum(value):
    return float(value)


def read_csv_rows(path):
    with open(path, "r", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_gzip_csv(path, columns, rows):
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def safe_float(value):
    try:
        x = float(value)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except Exception:
        return None


def connected_components(active_labels, adjacency):
    active = set(active_labels)
    unseen = set(active)
    components = []
    while unseen:
        seed = unseen.pop()
        stack = [seed]
        comp = [seed]
        while stack:
            current = stack.pop()
            for neighbour in adjacency.get(current, ()):
                if neighbour in unseen and neighbour in active:
                    unseen.remove(neighbour)
                    stack.append(neighbour)
                    comp.append(neighbour)
        components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def colour(value, vmin, vmax):
    # A compact viridis-like sequential palette for standalone SVG output.
    stops = [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37))
    ]
    if value is None:
        return "#ffffff"
    if vmax <= vmin:
        q = 0.0
    else:
        q = (float(value) - vmin) / float(vmax - vmin)
    q = max(0.0, min(1.0, q))
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if q <= p1:
            a = (q - p0) / float(p1 - p0)
            rgb = tuple(int(round(c0[j] + a * (c1[j] - c0[j]))) for j in range(3))
            return "#%02x%02x%02x" % rgb
    return "#fde725"


def write_heatmap_svg(path, title, field_label, values_by_element,
                      x_by_element, z_by_element, xs, zs, vmin, vmax):
    width = 1200
    height = 500
    left = 115
    top = 75
    plot_w = 960
    plot_h = 320
    cell_w = plot_w / float(len(xs))
    cell_h = plot_h / float(len(zs))

    x_index = {round(x, 7): i for i, x in enumerate(xs)}
    z_index = {round(z, 7): i for i, z in enumerate(zs)}

    lines = []
    lines.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height))
    lines.append('<rect x="0" y="0" width="%d" height="%d" fill="white"/>' % (width, height))
    lines.append('<text x="%d" y="35" font-family="Arial" font-size="22" text-anchor="middle">%s</text>' % (width//2, html.escape(title)))

    for label, value in values_by_element.items():
        x = x_by_element[label]
        z = z_by_element[label]
        ix = x_index[round(x, 7)]
        iz = z_index[round(z, 7)]
        xx = left + ix * cell_w
        yy = top + (len(zs) - 1 - iz) * cell_h
        fill = colour(value, vmin, vmax)
        lines.append('<rect x="%.3f" y="%.3f" width="%.3f" height="%.3f" fill="%s" stroke="#ffffff" stroke-width="0.25"/>' % (xx, yy, cell_w, cell_h, fill))

    # Plot boundary.
    lines.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#222222" stroke-width="1"/>' % (left, top, plot_w, plot_h))

    # X-axis ticks in physical coordinates.
    xmin = min(xs) - (xs[1] - xs[0]) / 2.0
    xmax = max(xs) + (xs[1] - xs[0]) / 2.0
    zmin = min(zs) - (zs[1] - zs[0]) / 2.0
    zmax = max(zs) + (zs[1] - zs[0]) / 2.0
    for tick in range(0, 25, 4):
        xx = left + (tick - xmin) / (xmax - xmin) * plot_w
        lines.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#333333"/>' % (xx, top + plot_h, xx, top + plot_h + 6))
        lines.append('<text x="%.2f" y="%d" font-family="Arial" font-size="13" text-anchor="middle">%d</text>' % (xx, top + plot_h + 23, tick))
    for tick in range(0, 9, 2):
        yy = top + plot_h - (tick - zmin) / (zmax - zmin) * plot_h
        lines.append('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#333333"/>' % (left - 6, yy, left, yy))
        lines.append('<text x="%d" y="%.2f" font-family="Arial" font-size="13" text-anchor="end" dominant-baseline="middle">%d</text>' % (left - 10, yy, tick))

    lines.append('<text x="%d" y="%d" font-family="Arial" font-size="16" text-anchor="middle">X coordinate</text>' % (left + plot_w//2, 465))
    lines.append('<text x="28" y="%d" font-family="Arial" font-size="16" text-anchor="middle" transform="rotate(-90 28 %d)">Z coordinate</text>' % (top + plot_h//2, top + plot_h//2))

    # Colour bar.
    bar_x = left + plot_w + 35
    bar_y = top
    bar_w = 24
    bar_h = plot_h
    lines.append('<defs><linearGradient id="scale" x1="0" y1="1" x2="0" y2="0">' +
                 '<stop offset="0%" stop-color="#440154"/>' +
                 '<stop offset="25%" stop-color="#3b528b"/>' +
                 '<stop offset="50%" stop-color="#21918c"/>' +
                 '<stop offset="75%" stop-color="#5ec962"/>' +
                 '<stop offset="100%" stop-color="#fde725"/>' +
                 '</linearGradient></defs>')
    lines.append('<rect x="%d" y="%d" width="%d" height="%d" fill="url(#scale)" stroke="#333333"/>' % (bar_x, bar_y, bar_w, bar_h))
    for fraction in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = bar_y + bar_h * (1.0 - fraction)
        value = vmin + fraction * (vmax - vmin)
        lines.append('<text x="%d" y="%.2f" font-family="Arial" font-size="12" dominant-baseline="middle">%.4g</text>' % (bar_x + bar_w + 8, yy, value))
    lines.append('<text x="%d" y="%d" font-family="Arial" font-size="14" text-anchor="middle" transform="rotate(-90 %d %d)">%s</text>' % (bar_x + 72, top + bar_h//2, bar_x + 72, top + bar_h//2, html.escape(field_label)))
    lines.append('</svg>')

    with open(path, "w") as stream:
        stream.write("\n".join(lines))


def write_line_svg(path, title, x_values, series, y_label, y_min=0.0, y_max=1.0):
    width = 1100
    height = 560
    left = 95
    top = 70
    plot_w = 900
    plot_h = 380
    lines = []
    lines.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height))
    lines.append('<rect x="0" y="0" width="%d" height="%d" fill="white"/>' % (width, height))
    lines.append('<text x="%d" y="35" font-family="Arial" font-size="22" text-anchor="middle">%s</text>' % (width//2, html.escape(title)))
    lines.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#222222"/>' % (left, top, plot_w, plot_h))

    for j in range(6):
        frac = j / 5.0
        yy = top + plot_h * (1-frac)
        val = y_min + frac*(y_max-y_min)
        lines.append('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#dddddd"/>' % (left, yy, left+plot_w, yy))
        lines.append('<text x="%d" y="%.2f" font-family="Arial" font-size="12" text-anchor="end" dominant-baseline="middle">%.3g</text>' % (left-10, yy, val))

    xmin = min(x_values)
    xmax = max(x_values)
    if xmax == xmin:
        xmax = xmin + 1.0
    for tick in range(0, 55, 5):
        xx = left + (tick - xmin) / (xmax-xmin) * plot_w
        if xx >= left and xx <= left + plot_w:
            lines.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#333333"/>' % (xx, top+plot_h, xx, top+plot_h+5))
            lines.append('<text x="%.2f" y="%d" font-family="Arial" font-size="12" text-anchor="middle">%d</text>' % (xx, top+plot_h+22, tick))

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    legend_y = top - 24
    for sidx, item in enumerate(series):
        name, values = item
        pts = []
        for x, y in zip(x_values, values):
            xx = left + (x-xmin)/(xmax-xmin)*plot_w
            yy = top + (1.0-(y-y_min)/(y_max-y_min))*plot_h
            pts.append("%.2f,%.2f" % (xx, yy))
        lines.append('<polyline fill="none" stroke="%s" stroke-width="2.2" points="%s"/>' % (palette[sidx % len(palette)], " ".join(pts)))
        lx = left + 20 + sidx*230
        lines.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="3"/>' % (lx, legend_y, lx+28, legend_y, palette[sidx % len(palette)]))
        lines.append('<text x="%d" y="%d" font-family="Arial" font-size="13">%s</text>' % (lx+36, legend_y+4, html.escape(name)))

    lines.append('<text x="%d" y="%d" font-family="Arial" font-size="16" text-anchor="middle">Time (ms)</text>' % (left+plot_w//2, height-35))
    lines.append('<text x="25" y="%d" font-family="Arial" font-size="16" text-anchor="middle" transform="rotate(-90 25 %d)">%s</text>' % (top+plot_h//2, top+plot_h//2, html.escape(y_label)))
    lines.append('</svg>')
    with open(path, "w") as stream:
        stream.write("\n".join(lines))


def write_graph_svg(path, mesh_rows, edge_rows):
    width = 1200
    height = 480
    left = 80
    top = 60
    plot_w = 1040
    plot_h = 320
    xmin, xmax = 0.0, 24.0
    zmin, zmax = 0.0, 8.0

    def xy(x, z):
        return (left + (x-xmin)/(xmax-xmin)*plot_w,
                top + plot_h - (z-zmin)/(zmax-zmin)*plot_h)

    coords = {}
    for row in mesh_rows:
        coords[int(row["element_label"])] = (
            float(row["centroid_x"]), float(row["centroid_z"])
        )

    lines = []
    lines.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height))
    lines.append('<rect x="0" y="0" width="%d" height="%d" fill="white"/>' % (width, height))
    lines.append('<text x="%d" y="32" font-family="Arial" font-size="22" text-anchor="middle">Cohesive-element adjacency graph</text>' % (width//2))
    for edge in edge_rows:
        a = int(edge["source_element"])
        b = int(edge["target_element"])
        x1, y1 = xy(coords[a][0], coords[a][1])
        x2, y2 = xy(coords[b][0], coords[b][1])
        lines.append('<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="#8a8a8a" stroke-width="0.65"/>' % (x1, y1, x2, y2))
    for label, (x, z) in coords.items():
        xx, yy = xy(x, z)
        lines.append('<circle cx="%.2f" cy="%.2f" r="2.2" fill="#1f77b4"/>' % (xx, yy))
    lines.append('<text x="%d" y="%d" font-family="Arial" font-size="15" text-anchor="middle">X coordinate</text>' % (left+plot_w//2, 440))
    lines.append('<text x="25" y="%d" font-family="Arial" font-size="15" text-anchor="middle" transform="rotate(-90 25 %d)">Z coordinate</text>' % (top+plot_h//2, top+plot_h//2))
    lines.append('<text x="%d" y="465" font-family="Arial" font-size="14" text-anchor="middle">576 graph nodes | %d face-sharing edges | edge = 4 shared cohesive nodes</text>' % (width//2, len(edge_rows)))
    lines.append('</svg>')
    with open(path, "w") as stream:
        stream.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    data_dir = args.data_dir or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "extracted", JOB
    )
    out_dir = args.out_dir or os.path.join(
        root, "results", "PF_CZM_04C1_K11", "graph_analysis", JOB
    )
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    plots_dir = os.path.join(out_dir, "plots")
    if not os.path.isdir(plots_dir):
        os.makedirs(plots_dir)

    mesh_path = os.path.join(data_dir, "coh_mesh_elements.csv")
    feature_path = os.path.join(data_dir, "coh_element_frame_features.csv.gz")
    ip_path = os.path.join(data_dir, "coh_ip_history.csv.gz")
    status_path = os.path.join(data_dir, "coh_status_history.csv.gz")

    for path in [mesh_path, feature_path, ip_path, status_path]:
        if not os.path.isfile(path):
            raise RuntimeError("Required input file not found: " + path)

    mesh_rows = read_csv_rows(mesh_path)
    if len(mesh_rows) != EXPECTED_ELEMENTS:
        raise RuntimeError("Expected %d mesh elements, found %d." % (EXPECTED_ELEMENTS, len(mesh_rows)))

    # Build face-sharing adjacency from the actual COH3D8 connectivity.
    node_to_elements = defaultdict(list)
    x_by_element = {}
    z_by_element = {}
    for row in mesh_rows:
        label = int(row["element_label"])
        x_by_element[label] = float(row["centroid_x"])
        z_by_element[label] = float(row["centroid_z"])
        for i in range(1, 9):
            node_to_elements[int(row["node_%d" % i])].append(label)

    shared_counts = Counter()
    for node_label, labels in node_to_elements.items():
        labels = sorted(set(labels))
        for i in range(len(labels)):
            for j in range(i+1, len(labels)):
                shared_counts[(labels[i], labels[j])] += 1

    edge_rows = []
    adjacency = defaultdict(set)
    for (a, b), shared in sorted(shared_counts.items()):
        if shared == 4:
            dx = x_by_element[b] - x_by_element[a]
            dz = z_by_element[b] - z_by_element[a]
            distance = math.sqrt(dx*dx + dz*dz)
            edge_rows.append({
                "source_element": a,
                "target_element": b,
                "shared_node_count": shared,
                "dx": "%.12g" % dx,
                "dz": "%.12g" % dz,
                "centroid_distance": "%.12g" % distance,
                "edge_direction": "X" if abs(dx) > abs(dz) else "Z"
            })
            adjacency[a].add(b)
            adjacency[b].add(a)

    if len(edge_rows) != EXPECTED_EDGES:
        raise RuntimeError(
            "Expected %d face-sharing edges, found %d. Do not proceed without reviewing mesh topology."
            % (EXPECTED_EDGES, len(edge_rows))
        )

    degrees = {label: len(adjacency[label]) for label in x_by_element}
    degree_counts = Counter(degrees.values())
    xs = sorted(set(round(x, 7) for x in x_by_element.values()))
    zs = sorted(set(round(z, 7) for z in z_by_element.values()))
    if len(xs) != 144 or len(zs) != 4:
        raise RuntimeError("Expected a 144 x 4 centroid grid; found %d x %d." % (len(xs), len(zs)))

    x_index = {x: i for i, x in enumerate(xs)}
    z_index = {z: i for i, z in enumerate(zs)}
    graph_nodes = []
    for row in mesh_rows:
        label = int(row["element_label"])
        x = round(float(row["centroid_x"]), 7)
        z = round(float(row["centroid_z"]), 7)
        graph_nodes.append({
            "graph_node_id": label,
            "element_label": label,
            "centroid_x": "%.12g" % x,
            "centroid_z": "%.12g" % z,
            "grid_column": x_index[x],
            "grid_row": z_index[z],
            "degree": degrees[label]
        })

    write_csv(
        os.path.join(out_dir, "coh_graph_nodes.csv"),
        ["graph_node_id", "element_label", "centroid_x", "centroid_z", "grid_column", "grid_row", "degree"],
        graph_nodes
    )
    write_csv(
        os.path.join(out_dir, "coh_graph_edges.csv"),
        ["source_element", "target_element", "shared_node_count", "dx", "dz", "centroid_distance", "edge_direction"],
        edge_rows
    )

    # Process element-frame features in frame order to limit memory use.
    frame_summary_rows = []
    component_summary_rows = []
    selected_maps = {}
    element_events = {}
    frame_count = 0

    with gzip.open(feature_path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        for frame_key, group in groupby(reader, key=lambda r: int(r["frame_index"])):
            rows = list(group)
            frame_index = int(frame_key)
            if len(rows) != EXPECTED_ELEMENTS:
                raise RuntimeError("Frame %d has %d feature rows; expected %d." % (frame_index, len(rows), EXPECTED_ELEMENTS))

            labels = set()
            times = set()
            sdeg_mean = []
            sdeg_max = []
            dmicrt_max = []
            neeq_max = []
            active_by_threshold = {thr: set() for thr in DAMAGE_THRESHOLDS}
            values_for_map = {}
            criterion_map = {}
            neeq_map = {}

            for row in rows:
                label = int(row["element_label"])
                labels.add(label)
                t = float(row["time"])
                times.add(t)

                smean = float(row["SDEG_mean"])
                smax = float(row["SDEG_max"])
                dmax = float(row["DMICRTMAXVAL_max"])
                nmax = float(row["NEEQ_max"])

                sdeg_mean.append(smean)
                sdeg_max.append(smax)
                dmicrt_max.append(dmax)
                neeq_max.append(nmax)

                values_for_map[label] = smax
                criterion_map[label] = dmax
                neeq_map[label] = nmax

                if label not in element_events:
                    element_events[label] = {
                        "first_SDEG_gt_0_time": "",
                        "first_SDEG_ge_0_1_time": "",
                        "first_SDEG_ge_0_5_time": "",
                        "first_SDEG_ge_0_9_time": "",
                        "first_DMICRTMAXVAL_ge_1_time": "",
                        "final_SDEG_mean": "",
                        "final_SDEG_max": ""
                    }

                ev = element_events[label]
                if smax > 0 and ev["first_SDEG_gt_0_time"] == "":
                    ev["first_SDEG_gt_0_time"] = "%.12g" % t
                if smax >= 0.1 and ev["first_SDEG_ge_0_1_time"] == "":
                    ev["first_SDEG_ge_0_1_time"] = "%.12g" % t
                if smax >= 0.5 and ev["first_SDEG_ge_0_5_time"] == "":
                    ev["first_SDEG_ge_0_5_time"] = "%.12g" % t
                if smax >= 0.9 and ev["first_SDEG_ge_0_9_time"] == "":
                    ev["first_SDEG_ge_0_9_time"] = "%.12g" % t
                if dmax >= 1.0 and ev["first_DMICRTMAXVAL_ge_1_time"] == "":
                    ev["first_DMICRTMAXVAL_ge_1_time"] = "%.12g" % t
                if frame_index == 542:
                    ev["final_SDEG_mean"] = "%.12g" % smean
                    ev["final_SDEG_max"] = "%.12g" % smax

                for thr in DAMAGE_THRESHOLDS:
                    if smax > thr if thr == 0.0 else smax >= thr:
                        active_by_threshold[thr].add(label)

            if len(labels) != EXPECTED_ELEMENTS or len(times) != 1:
                raise RuntimeError("Frame %d has duplicate/missing element labels or inconsistent times." % frame_index)

            time_value = list(times)[0]
            mean_sdeg = sum(sdeg_mean) / float(len(sdeg_mean))
            max_sdeg = max(sdeg_max)
            row_summary = {
                "frame_index": frame_index,
                "time": "%.12g" % time_value,
                "time_ms": "%.12g" % (time_value * 1000.0),
                "interface_mean_SDEG": "%.12g" % mean_sdeg,
                "interface_max_SDEG": "%.12g" % max_sdeg,
                "elements_SDEG_gt_0": len(active_by_threshold[0.0]),
                "elements_SDEG_ge_0_1": len(active_by_threshold[0.1]),
                "elements_SDEG_ge_0_5": len(active_by_threshold[0.5]),
                "elements_SDEG_ge_0_9": len(active_by_threshold[0.9]),
                "DMICRTMAXVAL_global_max": "%.12g" % max(dmicrt_max),
                "elements_DMICRTMAXVAL_ge_1": sum(1 for x in dmicrt_max if x >= 1.0),
                "NEEQ_global_max": "%.12g" % max(neeq_max)
            }
            frame_summary_rows.append(row_summary)

            comp_row = {"frame_index": frame_index, "time": "%.12g" % time_value}
            for thr in [0.1, 0.9]:
                comps = connected_components(active_by_threshold[thr], adjacency)
                suffix = str(thr).replace(".", "_")
                comp_row["n_components_SDEG_ge_" + suffix] = len(comps)
                comp_row["largest_component_SDEG_ge_" + suffix] = len(comps[0]) if comps else 0
                comp_row["active_elements_SDEG_ge_" + suffix] = len(active_by_threshold[thr])
            component_summary_rows.append(comp_row)

            if frame_index in SELECTED_FRAMES:
                selected_maps[frame_index] = {
                    "time": time_value,
                    "SDEG_max": values_for_map,
                    "DMICRTMAXVAL_max": criterion_map,
                    "NEEQ_max": neeq_map
                }
            frame_count += 1

    if frame_count != EXPECTED_FRAMES:
        raise RuntimeError("Expected %d frames, processed %d." % (EXPECTED_FRAMES, frame_count))

    frame_columns = list(frame_summary_rows[0].keys())
    write_csv(os.path.join(out_dir, "coh_damage_summary_by_frame.csv"), frame_columns, frame_summary_rows)

    component_columns = list(component_summary_rows[0].keys())
    write_csv(os.path.join(out_dir, "coh_damage_components_by_frame.csv"), component_columns, component_summary_rows)

    event_rows = []
    for label in sorted(element_events):
        row = {"element_label": label}
        row.update(element_events[label])
        row["centroid_x"] = "%.12g" % x_by_element[label]
        row["centroid_z"] = "%.12g" % z_by_element[label]
        event_rows.append(row)
    event_columns = [
        "element_label", "centroid_x", "centroid_z",
        "first_DMICRTMAXVAL_ge_1_time", "first_SDEG_gt_0_time",
        "first_SDEG_ge_0_1_time", "first_SDEG_ge_0_5_time",
        "first_SDEG_ge_0_9_time", "final_SDEG_mean", "final_SDEG_max"
    ]
    write_csv(os.path.join(out_dir, "coh_element_damage_events.csv"), event_columns, event_rows)

    # Extract connected damage intervals by z row at selected frames, threshold SDEG_max >= 0.1.
    interval_rows = []
    for frame_index in SELECTED_FRAMES:
        if frame_index not in selected_maps:
            continue
        values = selected_maps[frame_index]["SDEG_max"]
        for z in zs:
            row_elements = sorted(
                [label for label in values if round(z_by_element[label], 7) == z],
                key=lambda label: x_by_element[label]
            )
            intervals = []
            current = []
            for label in row_elements:
                if values[label] >= 0.1:
                    current.append(label)
                else:
                    if current:
                        intervals.append(current)
                        current = []
            if current:
                intervals.append(current)
            for interval_id, labels_in_interval in enumerate(intervals, 1):
                interval_rows.append({
                    "frame_index": frame_index,
                    "time": "%.12g" % selected_maps[frame_index]["time"],
                    "centroid_z": z,
                    "threshold": 0.1,
                    "interval_id": interval_id,
                    "element_count": len(labels_in_interval),
                    "x_min": "%.12g" % min(x_by_element[l] for l in labels_in_interval),
                    "x_max": "%.12g" % max(x_by_element[l] for l in labels_in_interval)
                })
    interval_columns = ["frame_index", "time", "centroid_z", "threshold", "interval_id", "element_count", "x_min", "x_max"]
    write_csv(os.path.join(out_dir, "coh_damage_intervals_selected.csv"), interval_columns, interval_rows)

    # Read STATUS and check the extracted values; STATUS=1 means active in Abaqus.
    status_values = Counter()
    status_rows = 0
    status_duplicate_rows = 0
    with gzip.open(status_path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            status_rows += 1
            status_values[row["STATUS"]] += 1
            status_duplicate_rows += int(row["duplicate_records_removed"])

    # Read IP history once. MMIXDME=-1 is a pre-initiation sentinel and is
    # excluded from valid mode-mix statistics. Retain a final-frame spatial map.
    mmix_by_element = defaultdict(list)
    mmix_stats = defaultdict(lambda: {
        "count": 0, "sum": 0.0, "min": None, "max": None
    })
    with gzip.open(ip_path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            frame_index = int(row["frame_index"])
            value = float(row["MMIXDME"])
            if value < 0.0:
                continue
            stat = mmix_stats[frame_index]
            stat["count"] += 1
            stat["sum"] += value
            stat["min"] = value if stat["min"] is None else min(stat["min"], value)
            stat["max"] = value if stat["max"] is None else max(stat["max"], value)
            if frame_index == 542:
                mmix_by_element[int(row["element_label"])].append(value)

    mmix_summary_rows = []
    for frame_index in sorted(mmix_stats):
        stat = mmix_stats[frame_index]
        mmix_summary_rows.append({
            "frame_index": frame_index,
            "valid_MMIXDME_integration_points": stat["count"],
            "MMIXDME_valid_mean": "%.12g" % (stat["sum"] / float(stat["count"])),
            "MMIXDME_valid_min": "%.12g" % stat["min"],
            "MMIXDME_valid_max": "%.12g" % stat["max"]
        })
    write_csv(
        os.path.join(out_dir, "coh_MMIXDME_valid_summary_by_frame.csv"),
        ["frame_index", "valid_MMIXDME_integration_points",
         "MMIXDME_valid_mean", "MMIXDME_valid_min", "MMIXDME_valid_max"],
        mmix_summary_rows
    )

    mmix_map = {}
    for label in x_by_element:
        values = mmix_by_element.get(label, [])
        mmix_map[label] = sum(values)/float(len(values)) if values else None

    # SVG spatial maps.
    x_values = x_by_element
    z_values = z_by_element
    map_specs = [
        (282, "SDEG_max", "SDEG onset at 28.1 ms", 0.0, 0.02, "sdeg_onset_28_1ms.svg"),
        (298, "SDEG_max", "SDEG damage field at 29.7 ms", 0.0, 1.0, "sdeg_29_7ms.svg"),
        (323, "SDEG_max", "SDEG damage field at 32.2 ms", 0.0, 1.0, "sdeg_32_2ms.svg"),
        (542, "SDEG_max", "SDEG damage field at 54.0 ms", 0.0, 1.0, "sdeg_final_54ms.svg"),
        (282, "DMICRTMAXVAL_max", "DMICRTMAXVAL at first damage onset", 0.0, 1.0, "dmicrtmax_onset.svg"),
        (542, "NEEQ_max", "Maximum equivalent nominal strain at 54.0 ms", 0.0, max(float(r["NEEQ_global_max"]) for r in frame_summary_rows), "neeq_final.svg")
    ]
    for frame_index, field_name, title, vmin, vmax, filename in map_specs:
        if frame_index not in selected_maps:
            raise RuntimeError("Selected frame %d was not extracted." % frame_index)
        write_heatmap_svg(
            os.path.join(plots_dir, filename), title, field_name,
            selected_maps[frame_index][field_name],
            x_values, z_values, xs, zs, vmin, vmax
        )

    write_heatmap_svg(
        os.path.join(plots_dir, "mmixdme_final_valid_only.svg"),
        "MMIXDME at 54.0 ms (pre-initiation -1 values masked)",
        "MMIXDME valid values", mmix_map, x_values, z_values, xs, zs, 0.0, 1.0
    )

    times_ms = [float(row["time_ms"]) for row in frame_summary_rows]
    mean_values = [float(row["interface_mean_SDEG"]) for row in frame_summary_rows]
    max_values = [float(row["interface_max_SDEG"]) for row in frame_summary_rows]
    write_line_svg(
        os.path.join(plots_dir, "global_sdeg_evolution.svg"),
        "Global cohesive damage evolution", times_ms,
        [("Interface mean SDEG", mean_values), ("Maximum SDEG", max_values)],
        "SDEG", 0.0, 1.0
    )

    count_values = [float(row["elements_SDEG_gt_0"]) for row in frame_summary_rows]
    count_values_09 = [float(row["elements_SDEG_ge_0_9"]) for row in frame_summary_rows]
    write_line_svg(
        os.path.join(plots_dir, "damaged_element_count.svg"),
        "Spatial extent of cohesive damage", times_ms,
        [("Elements with SDEG > 0", count_values), ("Elements with max SDEG >= 0.9", count_values_09)],
        "Number of cohesive elements", 0.0, float(EXPECTED_ELEMENTS)
    )

    write_graph_svg(
        os.path.join(plots_dir, "cohesive_adjacency_graph.svg"),
        mesh_rows, edge_rows
    )

    summary = []
    summary.append("PF-CZM-04C7 SPATIAL DAMAGE AND GRAPH ANALYSIS")
    summary.append("Input data folder: " + data_dir)
    summary.append("Output folder: " + out_dir)
    summary.append("Mesh graph nodes: %d" % len(graph_nodes))
    summary.append("Face-sharing graph edges: %d" % len(edge_rows))
    summary.append("Degree distribution: %s" % str(dict(degree_counts)))
    summary.append("Centroid grid: %d x %d" % (len(xs), len(zs)))
    summary.append("Element feature rows processed: %d" % (frame_count * EXPECTED_ELEMENTS))
    summary.append("Complete frames processed: %d" % frame_count)
    summary.append("STATUS rows: %d" % status_rows)
    summary.append("STATUS value distribution: %s" % str(dict(status_values)))
    summary.append("STATUS duplicate raw records removed after equality check: %d" % status_duplicate_rows)
    summary.append("")
    summary.append("DAMAGE MILESTONES:")
    for row in frame_summary_rows:
        if int(row["elements_SDEG_gt_0"]) > 0:
            summary.append(
                "First nonzero SDEG: t=%s s; frame=%s; elements=%s"
                % (row["time"], row["frame_index"], row["elements_SDEG_gt_0"])
            )
            break
    for threshold in ["elements_SDEG_ge_0_1", "elements_SDEG_ge_0_5", "elements_SDEG_ge_0_9"]:
        hit = next((r for r in frame_summary_rows if int(r[threshold]) > 0), None)
        summary.append("First frame with %s > 0: %s" % (threshold, str(hit)))
    final = frame_summary_rows[-1]
    summary.append("Final time: %s s" % final["time"])
    summary.append("Final interface mean SDEG: %s" % final["interface_mean_SDEG"])
    summary.append("Final maximum SDEG: %s" % final["interface_max_SDEG"])
    summary.append("Final elements with SDEG>0: %s/%d" % (final["elements_SDEG_gt_0"], EXPECTED_ELEMENTS))
    summary.append("Final elements with SDEG>=0.9: %s/%d" % (final["elements_SDEG_ge_0_9"], EXPECTED_ELEMENTS))
    summary.append("Final STATUS values: %s" % str(dict(status_values)))
    summary.append("Final-frame valid MMIXDME integration points: %d" % mmix_stats.get(542, {}).get("count", 0))
    summary.append("")
    summary.append("INTERPRETATION NOTES:")
    summary.append("- Graph nodes are cohesive elements; graph edges join elements sharing exactly four COH3D8 nodes.")
    summary.append("- The graph is static mesh topology. Damage-dependent edge weights/gating are not introduced in this step.")
    summary.append("- SDEG is stiffness degradation; thresholded element counts are not exact delaminated area.")
    summary.append("- DMICRTTYPE=23 denotes QUADSCRT, the quadratic nominal stress initiation criterion.")
    summary.append("- MMIXDME=-1 before damage initiation; only nonnegative values are plotted in the final map.")
    summary.append("- Confirm the DAMAGE EVOLUTION mode-mix basis in the exact production INP before assigning a quantitative physical interpretation to MMIXDME.")
    summary.append("- STATUS=1 denotes an active cohesive element; STATUS alone does not describe partial damage.")
    summary.append("")
    summary.append("OUTPUTS:")
    summary.append("  coh_graph_nodes.csv")
    summary.append("  coh_graph_edges.csv")
    summary.append("  coh_damage_summary_by_frame.csv")
    summary.append("  coh_damage_components_by_frame.csv")
    summary.append("  coh_element_damage_events.csv")
    summary.append("  coh_damage_intervals_selected.csv")
    summary.append("  coh_MMIXDME_valid_summary_by_frame.csv")
    summary.append("  plots/*.svg")
    with open(os.path.join(out_dir, "PF04C_BASE_HR_04C7_summary.txt"), "w") as stream:
        stream.write("\n".join(summary) + "\n")

    print("\n".join(summary))
    print("")
    print("04C7 analysis completed.")
    print("Output folder: " + out_dir)
    print("Plots folder: " + plots_dir)


if __name__ == "__main__":
    main()
