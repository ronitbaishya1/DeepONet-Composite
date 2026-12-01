"""Build or audit the paired K11 right-cut mode experiment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


B2B = "H5C9I_D10P_R5G_B2B"
B2C = "H5C9I_D10P_R5G_B2C"
BASE = "R5GB2B_K11"
TAG = "R5GB2C_K11"
SLOTS = (("PLUS", 1), ("MINUS", -1))
SIDES = ("LOCAL", "EXTERIOR")
CONTACT_OVERLAP = {55, 200, 345, 490, 635}
PROBE_RMS_MM = 2.0e-5
CHANNELS = ("U1_mm", "U2_mm", "U3_mm", "RF1_N", "RF2_N", "RF3_N")
STRESSES = ("S33_MPa", "S13_MPa", "S23_MPa", "Q_max_ip")


def checksum(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def read_trace(path, times, labels):
    with path.open(newline="") as stream:
        records = sorted(csv.DictReader(stream),
                         key=lambda row: (int(row["frame"]), int(row["node_label"])))
    expected = [(i, n) for i in range(len(times)) for n in labels]
    if [(int(r["frame"]), int(r["node_label"])) for r in records] != expected:
        raise ValueError(f"Missing, duplicate, or extra frame/node records in {path}")
    t = np.array([float(r["time_s"]) for r in records]).reshape(len(times), len(labels))
    if not np.allclose(t, times[:, None], atol=2.e-7, rtol=0):
        raise ValueError(f"Incorrect time grid in {path}")
    values = np.array([[float(r[k]) for k in CHANNELS] for r in records])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite solver output in {path}")
    return (values[:, :3].reshape(len(times), -1),
            values[:, 3:].reshape(len(times), -1))


def pair(results, tag, plan):
    times = np.asarray(plan["frame_times_s"])
    labels = plan["node_labels"]
    return tuple(read_trace(results / "csv" / f"{tag}_{side}_cut_RF_U.csv",
                            times, labels) for side in SIDES)


def residual(state):
    return state[0][1] + state[1][1]


def cumulative_work(force, u):
    increment = np.einsum("ti,ti->t", (force[1:] + force[:-1]) / 2, np.diff(u, axis=0))
    return np.r_[0., np.cumsum(increment)]


def read_stress(results, tag, labels):
    path = results / "csv" / f"{tag}_LOCAL_cohesive_end.csv"
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["element_label"]))
    if [int(r["element_label"]) for r in rows] != labels:
        raise ValueError(f"Incorrect cohesive element labels in {path}")
    values = np.array([[float(r[k]) for k in STRESSES] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite cohesive stresses in {path}")
    return values


def mode_from_residual(plan, r):
    """Orthogonal projection onto right-cut DOFs orthogonal to both old modes."""
    phi = np.asarray(plan["basis_rows"]).T
    labels = np.asarray(plan["node_labels"])
    ramp = np.asarray(plan["ramp"])
    window = slice(plan["analysis_first_frame"], None)
    right_nodes = np.asarray(plan["cut_by_node"]) == "X_RIGHT"
    if not CONTACT_OVERLAP.issubset(set(labels[right_nodes])):
        raise ValueError("Unexpected K11 right-cut/contact-overlap labels")
    active = np.repeat(right_nodes & ~np.isin(labels, sorted(CONTACT_OVERLAP)), 3)
    restricted = phi[active]
    target = ramp[window] @ r[window][:, active]
    projected = target - restricted @ np.linalg.lstsq(restricted, target, rcond=None)[0]
    magnitude = np.linalg.norm(projected)
    if magnitude <= 1.e-12:
        raise ValueError("No usable right-cut residual direction")
    v = np.zeros(3 * len(labels))
    v[active] = projected / magnitude
    augmented = np.column_stack((phi, v))
    if not np.allclose(augmented.T @ augmented, np.eye(3), atol=1.e-10, rtol=0):
        raise ValueError("The third mode is not orthonormal to the previous modes")
    return v


def amplitudes(deck, prefix, plan, increment=None):
    """Read all shared tabular amplitudes and optionally update their ordinates."""
    pattern = re.compile(
        rf"(?m)^(\*AMPLITUDE, NAME={prefix}_N(\d+)_U([123])[^\n]*\n)([^*]+)"
    )
    index = {node: i for i, node in enumerate(plan["node_labels"])}
    times = np.asarray(plan["frame_times_s"])
    curves = np.full((len(times), 3 * len(index)), np.nan)
    seen = set()

    def read_or_change(match):
        dof = 3 * index[int(match[2])] + int(match[3]) - 1
        if dof in seen or "SMOOTH=0.05" not in match[1]:
            raise ValueError(f"Unexpected amplitude header for DOF {dof}")
        table = np.array([float(v) for v in re.split(r"[,\n]", match[4])
                          if v.strip()]).reshape(-1, 2)
        if table.shape != (len(times), 2) or not np.allclose(table[:, 0], times, atol=2.e-12, rtol=0):
            raise ValueError(f"Incorrect deck time grid for DOF {dof}")
        seen.add(dof)
        curves[:, dof] = table[:, 1]
        if increment is None or not np.any(increment[:, dof]):
            return match[0]
        new_values = [f"{t:.12g}, {v:.14g}"
                      for t, v in zip(table[:, 0], table[:, 1] + increment[:, dof])]
        return match[1] + "".join(", ".join(new_values[i:i+4]) + "\n"
                                  for i in range(0, len(new_values), 4))

    changed = pattern.sub(read_or_change, deck)
    if len(seen) != curves.shape[1] or not np.isfinite(curves).all():
        raise ValueError(f"Expected {curves.shape[1]} valid {prefix} amplitudes")
    if pattern.sub(r"\1TABLE\n", deck) != pattern.sub(r"\1TABLE\n", changed):
        raise ValueError("Unexpected change outside prescribed displacement tables")
    return changed, curves


def build(b2b_models, b2b_results, output):
    old_plan = b2b_models / f"{BASE}_plan.json"
    p = load_json(old_plan)
    if p != load_json(b2b_results / old_plan.name) or p["stage"] != B2B or p["case"] != "K11":
        raise ValueError("B2B results and model manifest must refer to the same K11 run")
    baseline = pair(b2b_results, BASE, p)
    r = residual(baseline)
    mode = mode_from_residual(p, r)
    n = len(p["node_labels"])
    q = PROBE_RMS_MM * np.sqrt(n)
    displacement = q * np.asarray(p["ramp"])[:, None] * mode
    output.mkdir(parents=True, exist_ok=True)

    p = {
        **{k: p[k] for k in ("case", "required_solver_domains", "frame_times_s",
                             "node_labels", "local_cohesive_elements", "basis_rows",
                             "ramp", "analysis_first_frame", "cut_by_node")},
        "stage": B2C,
        "baseline_tag": BASE,
        "baseline_q_end_mm": p["q_end_mm"],
        "baseline_csv_sha256": {
            name: checksum(b2b_results / "csv" / name)
            for name in [f"{BASE}_{side}_cut_RF_U.csv" for side in SIDES]
                         + [f"{BASE}_LOCAL_cohesive_end.csv"]
        },
        "frozen_contact_overlap_node_labels": sorted(CONTACT_OVERLAP),
        "mode3": mode.tolist(),
        "probe_q_mm": float(q),
        "probe_rms_end_mm": PROBE_RMS_MM,
        "probe_max_dof_end_mm": float(np.max(abs(displacement[-1]))),
        "jobs": [],
    }
    directions = {}
    for tag, sign in SLOTS:
        pair_histories = []
        for side in SIDES:
            source = b2b_models / f"{BASE}_{side}.inp"
            srcjob = next(item for item in load_json(old_plan)["jobs"] if item["role"] == side)
            if checksum(source) != srcjob["input_sha256"]:
                raise ValueError(f"B2B source deck hash differs from the plan: {source}")
            deck = source.read_text(encoding="ascii")
            prefix = "R5GA" if side == "LOCAL" else "R5GB1"
            changed, original = amplitudes(deck, prefix, p, sign * displacement)
            _, updated = amplitudes(changed, prefix, p)
            if not np.allclose(updated, original + sign * displacement, atol=2.e-13, rtol=0):
                raise ValueError("The prescribed change differs from the intended mode")
            if np.any(updated[0]) or not np.array_equal(updated[:, mode == 0.], original[:, mode == 0.]):
                raise ValueError("The initial state or a frozen displacement changed")
            pair_histories.append(updated)
            job = f"{TAG}_{tag}_{side}"
            target = output / f"{job}.inp"
            target.write_bytes(changed.encode("ascii"))
            p["jobs"].append({"job": job, "role": side, "step": srcjob["step"],
                              "sign": sign, "input_sha256": checksum(target)})
        if not np.array_equal(*pair_histories):
            raise ValueError(f"The two {tag} domains do not have identical commands")
        directions[tag] = pair_histories[0]
    if not np.allclose(directions["PLUS"] - directions["MINUS"], 2 * displacement,
                       atol=4.e-13, rtol=0):
        raise ValueError("Plus/minus decks are not symmetric")
    dump(output / f"{TAG}_plan.json", p)
    print(f"Built four verified probe decks in {output}")


def reduction(before, after):
    return float(100 * (1 - np.linalg.norm(after) / np.linalg.norm(before)))


def audit(b2b_results, probe_results):
    plan = load_json(probe_results / f"{TAG}_plan.json")
    if plan["stage"] != B2C or plan["case"] != "K11":
        raise ValueError("Expected the K11 B2C probe manifest")
    for name, expected in plan["baseline_csv_sha256"].items():
        path = b2b_results / "csv" / name
        if checksum(path) != expected:
            raise ValueError(f"B2B baseline export differs from the source of the probe: {path}")
    t = np.asarray(plan["frame_times_s"])
    ramp = np.asarray(plan["ramp"])
    phi = np.asarray(plan["basis_rows"]).T
    v = np.asarray(plan["mode3"])
    a = plan["probe_q_mm"]
    n = len(plan["node_labels"])
    cut = np.asarray(plan["cut_by_node"])
    right = np.repeat(cut == "X_RIGHT", 3)
    window = slice(plan["analysis_first_frame"], None)
    cohesive = plan["local_cohesive_elements"]

    states = {"B2B": pair(b2b_results, BASE, plan)}
    states.update({tag: pair(probe_results, f"{TAG}_{tag}", plan) for tag, _ in SLOTS})
    res = {tag: residual(pair_state) for tag, pair_state in states.items()}
    base = res["B2B"]
    if not np.allclose(v, mode_from_residual(plan, base), atol=1.e-12, rtol=0):
        raise ValueError("The mode cannot be reproduced from the archived B2B residual")
    s0 = read_stress(b2b_results, BASE, cohesive)
    curves = {"time_s": t}
    metrics = {}
    for tag, ((ul, fl), (ue, fe)) in states.items():
        r = res[tag]
        r2 = np.linalg.norm(r @ phi, axis=1)
        r3 = r @ v
        rw = cumulative_work(fl, ul) + cumulative_work(fe, ue)
        fy = r.reshape(len(t), n, 3)[:, cut == "X_RIGHT", 1].sum(axis=1)
        gap = np.linalg.norm(ul - ue, axis=1) / np.sqrt(n)
        full = np.linalg.norm(r, axis=1) / np.sqrt(n)
        right_rms = np.linalg.norm(r[:, right], axis=1) / np.sqrt(right.sum() // 3)
        old_off = r - (r @ phi) @ phi.T
        outside3 = np.linalg.norm(old_off - r3[:, None] * v, axis=1) / np.sqrt(n)
        curves.update({f"{tag}_nodal_rms_N": full, f"{tag}_right_rms_N": right_rms,
                       f"{tag}_mode3_N": r3, f"{tag}_original_2mode_norm_N": r2,
                       f"{tag}_off_3mode_rms_N": outside3,
                       f"{tag}_right_net_Fy_N": fy, f"{tag}_net_work_Nmm": rw,
                       f"{tag}_u_gap_rms_mm": gap})
        s = s0 if tag == "B2B" else read_stress(probe_results, f"{TAG}_{tag}", cohesive)
        metrics[tag] = {
            "window_nodal_reduction_pct_vs_B2B": reduction(base[window], r[window]),
            "window_right_reduction_pct_vs_B2B": reduction(base[window][:, right], r[window][:, right]),
            "window_original_2mode_reduction_pct_vs_B2B": reduction(base[window] @ phi, r[window] @ phi),
            "final_nodal_rms_N": float(full[-1]),
            "final_right_rms_N": float(right_rms[-1]),
            "final_right_net_Fy_N": float(fy[-1]),
            "final_original_2mode_norm_N": float(r2[-1]),
            "final_mode3_residual_N": float(r3[-1]),
            "final_off_3mode_rms_N": float(outside3[-1]),
            "final_net_work_Nmm": float(rw[-1]),
            "final_displacement_gap_rms_mm": float(gap[-1]),
            "final_Q_max": float(np.max(s[:, 3])),
            "final_Q_peak_element": cohesive[int(np.argmax(s[:, 3]))],
            "S33_mean_abs_change_MPa_vs_B2B": float(np.mean(abs(s[:, 0] - s0[:, 0]))),
            "S13_mean_abs_change_MPa_vs_B2B": float(np.mean(abs(s[:, 1] - s0[:, 1]))),
        }

    odd = (res["PLUS"] - res["MINUS"]) / 2
    even = (res["PLUS"] + res["MINUS"]) / 2 - base
    derivative = odd / a
    odd_norm = np.linalg.norm(odd[window])
    tracking = {}
    for i, side in enumerate(SIDES):
        achieved = (states["PLUS"][i][0] - states["MINUS"][i][0]) / 2
        command = a * ramp[:, None] * v
        tracking[f"{side}_window_odd_U_error_rel_pct"] = float(
            100 * np.linalg.norm((achieved-command)[window]) / np.linalg.norm(command[window]))
    j = derivative[window].ravel()
    d = float(j @ j)
    alpha = float(-j @ base[window].ravel() / d) if d > 1.e-18 else 0.
    alpha = float(np.clip(alpha, -a, a))
    off2 = base - (base @ phi) @ phi.T
    curves["central_mode3_response_N_per_mm"] = derivative @ v
    curves["central_full_response_norm_N_per_mm"] = np.linalg.norm(derivative, axis=1)
    best = min(metrics, key=lambda tag: -metrics[tag]["window_nodal_reduction_pct_vs_B2B"])
    summary = {
        "scope": "K11 B2B state with a third displacement mode probed in paired Abaqus solves.",
        "analysis_frame_count": len(t[window]),
        "B2B_final_right_squared_residual_share_pct": float(
            100 * np.linalg.norm(base[-1, right])**2 / np.linalg.norm(base[-1])**2),
        "B2B_final_off_original_basis_norm_pct": float(
            100 * np.linalg.norm(off2[-1]) / np.linalg.norm(base[-1])),
        "mode3_share_of_off_original_basis_norm_over_window_pct": float(
            100 * np.linalg.norm(base[window] @ v) / np.linalg.norm(off2[window])),
        "probe_rms_end_mm": plan["probe_rms_end_mm"],
        "probe_max_dof_end_mm": plan["probe_max_dof_end_mm"],
        "probe_even_to_odd_force_ratio": float(np.linalg.norm(even[window])/odd_norm) if odd_norm else None,
        "probe_odd_relative_to_baseline_force_pct": float(
            100 * odd_norm / np.linalg.norm(base[window])),
        "command_tracking": tracking,
        "best_measured_state_by_full_nodal_window": best,
        "forecast_only_clipped_increment_q3_mm": alpha,
        "forecast_only_window_nodal_reduction_pct": reduction(
            base[window], base[window] + alpha * derivative[window]),
        "metrics": metrics,
    }
    for folder in ("csv", "plots", "summaries"):
        (probe_results / folder).mkdir(exist_ok=True)
    dump(probe_results / "summaries" / f"{TAG}_summary.json", summary)
    with (probe_results / "csv" / f"{TAG}_balance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(curves)
        writer.writerows(zip(*curves.values()))
    np.savez_compressed(probe_results / "summaries" / f"{TAG}_paired_column.npz",
                        time_s=t, mode3=v, r_B2B_N=base,
                        total_response_N_per_mm=derivative, even_response_N=even)
    plot(probe_results, curves)
    print(json.dumps(summary, indent=2))


def plot(results, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = 1000 * curves["time_s"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    items = (("nodal_rms_N", "Full nodal residual RMS (N)"),
             ("right_rms_N", "Right-cut residual RMS (N)"),
             ("mode3_N", "Mode 3 force residual (N)"),
             ("net_work_Nmm", "Net cut work (N·mm)"))
    for ax, (key, label) in zip(axes.flat, items):
        for tag in ("B2B", "PLUS", "MINUS"):
            ax.plot(t, curves[f"{tag}_{key}"], label=tag)
        ax.set(xlabel="Step time (ms)", ylabel=label)
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(results / "plots" / f"{TAG}_balance.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    build_cli = stages.add_parser("build", help="Regenerate the four shipped input decks")
    build_cli.add_argument("--b2b-models", type=Path, required=True)
    build_cli.add_argument("--b2b-results", type=Path, required=True)
    build_cli.add_argument("--out-models", type=Path, required=True)
    audit_cli = stages.add_parser("audit", help="Audit the exported probes and B2B baseline")
    audit_cli.add_argument("--project", type=Path, default=Path("."))
    audit_cli.add_argument("--b2b-results", type=Path)
    audit_cli.add_argument("--probe-results", type=Path)
    args = parser.parse_args()
    if args.stage == "build":
        build(args.b2b_models, args.b2b_results, args.out_models)
    else:
        audit(args.b2b_results or args.project / "results" / B2B,
              args.probe_results or args.project / "results" / B2C)


if __name__ == "__main__":
    main()
