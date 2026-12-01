"""Audit K11 and rank exterior FE expansion candidates on a patch graph."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SOLIDS = {"C3D8", "C3D8I", "C3D8R"}
FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
Q_FILENAME = "R5GB2B_K11_LOCAL_cohesive_end.csv"


def read_inputs(b2c):
    plan = json.loads((b2c / "R5GB2C_K11_plan.json").read_text())
    labels = plan["node_labels"]
    with np.load(b2c / "summaries/R5GB2C_K11_paired_column.npz") as data:
        times = data["time_s"]
        residual = data["r_B2B_N"].reshape(len(times), len(labels), 3)
    if not np.allclose(times, plan["frame_times_s"], rtol=0, atol=1e-9):
        raise ValueError("B2B residual frames do not match the B2C plan.")
    first = plan["analysis_first_frame"]
    if not 0 <= first < len(times) or not np.isfinite(residual).all():
        raise ValueError("Invalid analysis window or residual values.")
    node_squared = np.sum(residual[first:] ** 2, axis=2)
    rms_squared = np.mean(node_squared, axis=0)
    if rms_squared.sum() <= 0:
        raise ValueError("No measurable force mismatch in the analysis window.")
    return plan, times[first:], dict(zip(labels, rms_squared.tolist())), node_squared


def cut_audit(plan, values):
    energy = defaultdict(float)
    for node, cut in zip(plan["node_labels"], plan["cut_by_node"]):
        energy[cut] += values[node]
    total = sum(energy.values())
    return {cut: 100 * value / total for cut, value in sorted(energy.items())}


def read_q(path, plan):
    payload = path.read_bytes()
    expected = plan["baseline_csv_sha256"][Q_FILENAME]
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Q CSV does not match the B2B baseline hash in the B2C plan.")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        q = {int(row["element_label"]): float(row["Q_max_ip"])
             for row in csv.DictReader(stream)}
    if set(q) != set(plan["local_cohesive_elements"]):
        raise ValueError("B2B cohesive element labels do not match the plan.")
    if any(not np.isfinite(value) or value < 0 for value in q.values()):
        raise ValueError("Invalid values in the B2B cohesive Q CSV.")
    return q


def build_patches(side, mesh, spacing):
    nodes = {int(k): np.asarray(xyz) for k, xyz in mesh["nodes"].items()}
    faces = defaultdict(list)
    tiles = {}
    centroids = {}
    cohesive = {}
    for label, kind, conn in mesh["elements"]:
        if len(conn) != 8:
            raise ValueError("Expected eight nodes for element {}.".format(label))
        if kind == "COH3D8":
            cohesive[label] = conn
            continue
        if kind not in SOLIDS:
            raise ValueError("Unsupported element type: " + kind)
        xyz = np.mean([nodes[n] for n in conn], axis=0)
        centroids[label] = xyz
        tiles[label] = tuple(np.floor(xyz[:2] / spacing + 1e-9).astype(int))
        for indices in FACES:
            faces[tuple(sorted(conn[i] for i in indices))].append(label)

    neighbors = defaultdict(set)
    for face, owners in faces.items():
        if len(owners) > 2:
            raise ValueError("Non-manifold solid face: " + str(face))
        if len(owners) == 2:
            a, b = owners
            neighbors[a].add(b)
            neighbors[b].add(a)

    cohesive_support = {}
    for label, conn in cohesive.items():
        supporting = {e for indices in FACES
                      for e in faces.get(tuple(sorted(conn[i] for i in indices)), ())}
        cohesive_support[label] = supporting
        if len(supporting) > 1:
            for element in supporting:
                neighbors[element].update(supporting - {element})

    patches = {}
    owner = {}
    for seed in sorted(tiles):
        if seed in owner:
            continue
        patch = "{}_{}".format(side, seed)
        owner[seed] = patch
        queue = [seed]
        for element in queue:
            for neighbor in sorted(neighbors[element]):
                if neighbor not in owner and tiles[neighbor] == tiles[seed]:
                    owner[neighbor] = patch
                    queue.append(neighbor)
        patches[patch] = dict(
            side=side, solid_elements=queue, cohesive_elements_shared=[],
            center_mm=np.mean([centroids[e] for e in queue], axis=0).tolist()
        )
    edges = {tuple(sorted((owner[a], owner[b]))) for a in neighbors for b in neighbors[a]
             if owner[a] != owner[b]}
    boundary = {face: owner[labels[0]] for face, labels in faces.items() if len(labels) == 1}
    for label, supporting in sorted(cohesive_support.items()):
        for patch in {owner[element] for element in supporting}:
            patches[patch]["cohesive_elements_shared"].append(label)
    return nodes, patches, edges, boundary, owner, cohesive_support


def build_graph(mesh, plan, values, q, spacing, neighbor_weight):
    local = build_patches("LOCAL", mesh["LOCAL"], spacing)
    exterior = build_patches("EXTERIOR", mesh["EXTERIOR"], spacing)
    local_nodes, local_patches, edges, lb, owners, cohesive = local
    exterior_nodes, exterior_patches, exterior_edges, eb, _, _ = exterior
    patches = {**local_patches, **exterior_patches}
    edges |= exterior_edges
    cut = dict(zip(plan["node_labels"], plan["cut_by_node"]))
    for node in cut:
        if not np.allclose(local_nodes[node], exterior_nodes[node], rtol=0, atol=1e-5):
            raise ValueError("Local/exterior coordinate mismatch at cut node {}".format(node))

    frozen = set(plan["frozen_contact_overlap_node_labels"])
    node_patches = defaultdict(set)
    piece_cuts = defaultdict(set)
    supporting_local = defaultdict(set)
    for face in sorted(lb.keys() & eb.keys()):
        if not all(node in cut for node in face):
            continue
        left, right = lb[face], eb[face]
        edges.add(tuple(sorted((left, right))))
        supporting_local[right].add(left)
        for node in face:
            node_patches[node].add(right)
            piece_cuts[right].add(cut[node])

    missing = set(cut) - node_patches.keys() - frozen

    local_q = {}
    for label, value in q.items():
        if label not in cohesive:
            raise ValueError("Missing local cohesive element {}".format(label))
        matched = {owners[element] for element in cohesive[label]}
        if not matched:
            raise ValueError("Cohesive element {} has no shared solid face.".format(label))
        for patch in matched:
            local_q[patch] = max(value, local_q.get(patch, 0.0))

    patch_forces = defaultdict(float)
    for node, incident in node_patches.items():
        if node not in frozen:
            for patch in incident:
                patch_forces[patch] += values[node] / len(incident)

    if not patch_forces or max(patch_forces.values()) <= 0:
        raise ValueError("No active exterior cut patches have measurable mismatch.")
    force_scale = np.sqrt(max(patch_forces.values()))
    candidates = {}
    for patch in sorted(patch_forces):
        rms = np.sqrt(patch_forces[patch])
        q_values = [local_q[p] for p in supporting_local[patch] if p in local_q]
        q_nearby = max(q_values, default=None)
        score = rms / force_scale + (q_nearby or 0)
        candidates[patch] = dict(
            patch=patch, n_solid=len(patches[patch]["solid_elements"]),
            cut="/".join(sorted(piece_cuts[patch])),
            force_rss_rms_N=float(rms), adjacent_local_Q_end=q_nearby,
            local_score=float(score), graph_score=float(score),
        )

    for a, b in edges:
        if a in candidates and b in candidates:
            for patch, other in ((a, b), (b, a)):
                row = candidates[patch]
                row["graph_score"] = max(
                    row["graph_score"],
                    row["local_score"] + neighbor_weight * candidates[other]["local_score"]
                )
    return patches, sorted(edges), candidates, local_q, sorted(missing)


def rank_candidates(candidates, score):
    return sorted(candidates, key=lambda key: (-candidates[key][score], key))


def matched_budget(local_order, graph_order, candidates, budget):
    def packs(order, field):
        choices = {0: (0.0, ())}
        for key in order:
            cost = candidates[key]["n_solid"]
            for used, (value, picked) in list(choices.items()):
                total = used + cost
                score = value + candidates[key][field]
                best = choices.get(total)
                if total <= budget and (best is None or score > best[0]):
                    choices[total] = (score, picked + (key,))
        return choices

    local = packs(local_order, "local_score")
    graph = packs(graph_order, "graph_score")
    used = max(local.keys() & graph.keys())
    if used == 0:
        raise ValueError("The requested budget cannot fit even the smallest candidate.")
    return dict(added_solid_elements=used, local_only=local[used][1], graph=graph[used][1])


def save_figure(plt, figure, plots, name):
    figure.savefig(plots / name, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_cut_audit(plt, plots, plan, times, node_squared, audit):
    cuts = np.asarray(plan["cut_by_node"])
    names = sorted(audit, key=audit.get, reverse=True)
    colors = ["#007779", "#51729f", "#ae6a39"]
    fig, (ax, bar) = plt.subplots(
        1, 2, figsize=(10, 4.1), width_ratios=(2, 1), layout="constrained"
    )
    for name, color in zip(names, colors):
        cut_mask = cuts == name
        nodal_rms = np.sqrt(node_squared[:, cut_mask].mean(axis=1))
        ax.plot(1000 * times, nodal_rms, label=name, color=color, lw=2)
    ax.set(title="Mismatch during the analysis window",
           xlabel="Time (ms)", ylabel="Nodal force mismatch RMS (N)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(frameon=False)
    shares = [audit[name] for name in names]
    bars = bar.barh(names, shares, color=colors[:len(names)], height=0.55)
    bar.bar_label(bars, labels=["{:.2f}%".format(v) for v in shares], padding=4)
    bar.set(xlim=(0, 119), title="Share of squared mismatch",
            xlabel="Share across all frames (%)", xticks=[0, 25, 50, 75, 100])
    bar.invert_yaxis()
    bar.set_axisbelow(True)
    bar.grid(axis="x", alpha=0.23)
    fig.suptitle("{} · B2B interface force audit".format(plan["case"]),
                 fontsize=13, fontweight="bold")
    save_figure(plt, fig, plots, "01_cut_force_mismatch.png")


def plot_patch_map(plt, plots, patches, edges, candidates, summary):
    from matplotlib.collections import LineCollection

    coords = {key: patch["center_mm"][:2] for key, patch in patches.items()}
    local = np.array([coords[key] for key in patches if patches[key]["side"] == "LOCAL"])
    exterior = np.array([coords[key] for key in patches if patches[key]["side"] == "EXTERIOR"])
    xy = np.array([coords[key] for key in candidates])
    fig, ax = plt.subplots(figsize=(9.8, 4.7), layout="constrained")
    adjacent_edges = [(a, b) for a, b in edges if a in candidates or b in candidates]
    ax.add_collection(LineCollection(
        [(coords[a], coords[b]) for a, b in adjacent_edges],
        colors="#94a3b8", linewidths=0.8, alpha=0.55, zorder=1
    ))
    ax.scatter(*exterior.T, s=15, color="#cbd5e1", label="Exterior patch", zorder=2)
    ax.scatter(*local.T, s=20, color="#527b94", label="Current FE patch", zorder=2)
    points = ax.scatter(*xy.T, c=[row["graph_score"] for row in candidates.values()],
                        s=42, cmap="viridis", edgecolors="white", linewidths=0.5, zorder=3)
    selection = summary["budget_selection"]
    if selection is None:
        selection = dict(local_only=[summary["top_local_patch"]],
                         graph=[summary["top_graph_patch"]])
        label = "top patch"
    else:
        label = "selection"
    for method, marker, color, size in (
            ("local_only", "s", "#9b420e", 90), ("graph", "o", "#3c1a80", 120)):
        selected = np.array([coords[key] for key in selection[method]])
        ax.scatter(*selected.T, marker=marker, s=size, facecolors="none",
                   edgecolors=color, linewidths=1.5, zorder=4,
                   label="{} {}".format(method.replace("_", " ").capitalize(), label))
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", title="Exterior candidates along the FE boundary")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25),
              ncol=2, frameon=False)
    fig.colorbar(points, ax=ax, label="Graph score", shrink=0.82)
    save_figure(plt, fig, plots, "02_patch_graph_map.png")


def plot_patch_ranks(plt, plots, candidates):
    n = min(6, len(candidates))
    rows = [row for row in candidates.values()
            if min(row["local_rank"], row["graph_rank"]) <= n]
    rows.sort(key=lambda row: (row["graph_rank"], row["local_rank"]))
    fig, ax = plt.subplots(figsize=(8.2, max(3.0, 0.36 * len(rows) + 2.0)),
                           layout="constrained")
    for i, row in enumerate(rows):
        ax.plot([row["local_rank"], row["graph_rank"]], [i, i],
                color="#9ca3af", lw=1.4, zorder=1)
    y = np.arange(len(rows))
    ax.scatter([r["graph_rank"] for r in rows], y, s=52, color="#6945a1",
               label="With neighbors", zorder=2)
    ax.scatter([r["local_rank"] for r in rows], y, s=83, marker="s",
               facecolors="none", edgecolors="#9b420e", linewidths=1.45,
               label="Local only", zorder=3)
    ax.set_yticks(y, ["{} · {}".format(r["patch"], r["cut"]) for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel="Rank (1 = first choice)", title="How neighboring patches change the ranking")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="x", alpha=0.22)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save_figure(plt, fig, plots, "03_patch_rank_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b2c", type=Path, required=True)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--b2b-q", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tile-mm", type=float, default=3.0)
    parser.add_argument("--neighbor-weight", type=float, default=0.25)
    parser.add_argument("--budget-elements", type=int)
    args = parser.parse_args()
    plan, times, values, node_squared = read_inputs(args.b2c)
    audit = cut_audit(plan, values)
    print("B2B squared force mismatch shares across {} frames".format(len(times)))
    for cut, percentage in audit.items():
        print("  {}: {:.2f}%".format(cut, percentage))

    rank_patches = args.mesh is not None or args.b2b_q is not None
    if rank_patches and not all((args.mesh, args.b2b_q, args.out)):
        parser.error("--mesh, --b2b-q and --out are required together for graph ranking.")
    if args.budget_elements is not None and not rank_patches:
        parser.error("--budget-elements requires graph ranking.")
    if args.out is not None:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        plots = args.out / "plots"
        plots.mkdir(parents=True, exist_ok=True)
        plot_cut_audit(plt, plots, plan, times, node_squared, audit)
    if not rank_patches:
        return
    if (not np.isfinite(args.tile_mm) or args.tile_mm <= 0
            or not 0 <= args.neighbor_weight <= 1
            or (args.budget_elements is not None and args.budget_elements <= 0)):
        parser.error("Use a positive tile size and budget, and a neighbor weight in [0, 1].")
    mesh = json.loads(args.mesh.read_text())
    if mesh["case"] != plan["case"]:
        raise ValueError("Mesh case does not match the B2C plan.")
    q = read_q(args.b2b_q, plan)
    patches, edges, candidates, local_q, unmatched = build_graph(
        mesh, plan, values, q, args.tile_mm, args.neighbor_weight
    )
    local_order = rank_candidates(candidates, "local_score")
    graph_order = rank_candidates(candidates, "graph_score")
    selection = None
    if args.budget_elements:
        selection = matched_budget(local_order, graph_order, candidates, args.budget_elements)
    for rank_name, order in (("local_rank", local_order), ("graph_rank", graph_order)):
        for i, patch in enumerate(order, start=1):
            candidates[patch][rank_name] = i
    frozen = plan["frozen_contact_overlap_node_labels"]
    summary = dict(
        case=plan["case"], analysis_first_s=float(times[0]), analysis_last_s=float(times[-1]),
        analysis_frames=len(times), squared_force_share_pct=audit,
        frozen_squared_force_share_pct=100 * sum(values[n] for n in frozen) / sum(values.values()),
        unmatched_active_node_labels=unmatched,
        unmatched_active_squared_force_share_pct=100 * sum(values[n] for n in unmatched) / sum(values.values()),
        peak_local_Q_end=max(q.values()), tile_mm=args.tile_mm,
        neighbor_weight=args.neighbor_weight, patches=len(patches),
        graph_edges=len(edges), exterior_candidates=len(candidates),
        top_local_patch=local_order[0], top_graph_patch=graph_order[0],
        budget_elements_requested=args.budget_elements, budget_selection=selection
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "R5HA_K11_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "R5HA_K11_graph.json").write_text(json.dumps(
        dict(patches=patches, edges=edges, local_Q_end=local_q), separators=(",", ":")
    ) + "\n")
    with (args.out / "R5HA_K11_patch_ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[graph_order[0]]))
        writer.writeheader()
        writer.writerows(candidates[key] for key in graph_order)
    if unmatched:
        print("{} active nodes did not map to shared faces ({:.2f}% of total squared mismatch)."
              .format(len(unmatched), summary["unmatched_active_squared_force_share_pct"]))
    plot_patch_map(plt, plots, patches, edges, candidates, summary)
    plot_patch_ranks(plt, plots, candidates)
    print("Top local-only patch: " + local_order[0])
    print("Top graph patch: " + graph_order[0])
    print(args.out)


if __name__ == "__main__":
    main()
