"""Compare the K11 fixed, local-only and graph Abaqus replay partitions."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VARIANTS = ("FIXED", "LOCAL_ONLY", "GRAPH")
NAMES = {"FIXED": "Fixed partition", "LOCAL_ONLY": "Local only", "GRAPH": "Graph"}
COLORS = {"FIXED": "#64748b", "LOCAL_ONLY": "#ab551d", "GRAPH": "#087e80"}


def get(bundle, name):
    return json.loads(bundle.read(name + ".json"))


def series(rows, labels):
    values = np.asarray([[row[str(n)] for n in labels] for row in rows])
    if values.shape != (len(rows), len(labels), 3) or not np.isfinite(values).all():
        raise ValueError("Invalid cut field array.")
    return values


def rms(field):
    return np.sqrt(np.mean(np.sum(field**2, axis=2), axis=1))


def compute(bundle):
    manifest = get(bundle, "R5HB_K11_manifest")
    times = np.asarray(manifest["times_s"])
    q_ref = manifest["reference_q"]
    q_ref_peak = max(q_ref, key=q_ref.get)
    coords = {key: np.asarray(xz) for key, xz in manifest["cohesive_xy"].items()}
    summaries, traces, maps = {}, {}, {}
    for name in VARIANTS:
        part = manifest["variants"][name]
        cut = part["cut"]
        runs = {run["role"]: job for job, run in manifest["runs"].items()
                if run["variant"] == name}
        left, right = [get(bundle, runs[role]) for role in ("LOCAL", "EXTERIOR")]
        for run in (left, right):
            if not np.allclose(run["times_s"], times, atol=2e-7, rtol=0):
                raise ValueError("Mismatched frame times in " + name)
        f = series(left["rf"], cut) + series(right["rf"], cut)
        u_left, u_right = series(left["u"], cut), series(right["u"], cut)
        u_ref = series(part["reference_u"], cut)
        active = [i for i, n in enumerate(cut) if n not in part["baseline_frozen_nodes"]]
        q_left, q_right = left["final_q"], right["final_q"]
        q = {**q_left, **q_right}
        if set(q_left) & q_right.keys() or set(q) != set(q_ref):
            raise ValueError("Broken cohesive partition in " + name)
        peak = max(q, key=q.get)
        traces[name] = dict(
            force_rms_N=rms(f),
            force_rms_excluding_original_frozen_N=rms(f[:, active]),
            net_force_mismatch_N=np.linalg.norm(f.sum(axis=1), axis=1),
            displacement_gap_rms_mm=rms(u_left - u_right),
            max_side_trace_rms_mm=np.maximum(rms(u_left-u_ref), rms(u_right-u_ref))
        )
        maps[name] = q
        late = times >= .0065 - 2e-7
        summaries[name] = dict(
            solid_elements_added=part["added_solid_count"], cut_nodes=len(cut),
            shared_solid_faces=part["shared_faces"], cut_area_mm2=part["face_area_mm2"],
            local_cohesive_count=len(q_left), wall_seconds_local=left["wall_seconds"],
            wall_seconds_exterior=right["wall_seconds"], peak_Q=q[peak],
            peak_Q_element=int(peak), peak_Q_error=q[peak]-q_ref[q_ref_peak],
            peak_Q_location_distance_mm=float(np.linalg.norm(coords[peak]-coords[q_ref_peak])),
            Q_rmse=float(np.sqrt(np.mean([(q[k]-q_ref[k])**2 for k in q_ref]))),
            window_force_rms_N=float(np.sqrt(np.mean(traces[name]["force_rms_N"][late]**2))),
            final_force_rms_N=float(traces[name]["force_rms_N"][-1]),
            final_displacement_gap_rms_mm=float(traces[name]["displacement_gap_rms_mm"][-1]),
            patch_ids=part["patch_ids"]
        )
    return times, q_ref, q_ref_peak, coords, traces, maps, summaries


def style(ax, title, ylabel):
    ax.set(title=title, xlabel="Time (ms)", ylabel=ylabel)
    ax.grid(axis="y", alpha=.23)
    ax.legend(frameon=False)


def curves(times, traces, kind, out, filenames):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (key, title, units) in zip(axes, kind):
        for variant in VARIANTS:
            ax.plot(1e3*times, traces[variant][key], label=NAMES[variant],
                    color=COLORS[variant], lw=1.8)
        style(ax, title, units)
    fig.savefig(out / filenames, dpi=190, facecolor="white")
    plt.close(fig)


def q_maps(reference, peak, xy, predictions, out):
    labels = sorted(reference, key=int)
    coordinates = np.asarray([xy[k] for k in labels])
    whole = {"Full FE": reference, **{NAMES[k]: val for k,val in predictions.items()}}
    vmax = max(max(q.values()) for q in whole.values())
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.1), layout="constrained")
    for ax, (name, q) in zip(axes.flat, whole.items()):
        im = ax.scatter(*coordinates.T, c=[q[k] for k in labels],
                        s=14, cmap="viridis", vmin=0, vmax=vmax)
        spot = max(q, key=q.get)
        ax.scatter(*xy[spot], marker="o", facecolors="none", edgecolors="#faab35",
                   linewidths=1.8, s=56, label="Panel peak")
        ax.scatter(*xy[peak], marker="+", color="white", linewidths=1.2, s=46,
                   label="Full FE peak")
        ax.set(title="{} · max Q {:.3f}".format(name, q[spot]),
               xlabel="X along beam (mm)", ylabel="Z across width (mm)")
        ax.set_aspect("equal", adjustable="box")
    axes.flat[-1].legend(loc="upper right", fontsize=8, frameon=True)
    fig.colorbar(im, ax=axes, label="Cohesive initiation index Q", shrink=.84)
    fig.savefig(out / "03_final_Q_hotspots.png", dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    with ZipFile(a.bundle) as z:
        t, q_ref, ref_peak, xy, traces, q, summary = compute(z)
    a.out.mkdir(parents=True, exist_ok=True)
    plots = a.out / "plots"
    plots.mkdir(exist_ok=True)
    result = dict(full_FE_peak_Q=q_ref[ref_peak], full_FE_peak_element=int(ref_peak),
                  full_FE_peak_xz_mm=xy[ref_peak].tolist(), variants=summary)
    (a.out / "R5HB_K11_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    columns = list(traces["FIXED"])
    with (a.out / "R5HB_K11_history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "time_s", *columns])
        writer.writerows((name, float(time), *(traces[name][k][i] for k in columns))
                         for name in VARIANTS for i, time in enumerate(t))
    curves(t, traces, (
        ("force_rms_N", "Per-node force mismatch", "Nodal RMS (N)"),
        ("net_force_mismatch_N", "Net force mismatch", "Resultant magnitude (N)")
    ), plots, "01_force_balance.png")
    curves(t, traces, (
        ("displacement_gap_rms_mm", "Displacement gap across cut", "Nodal RMS (mm)"),
        ("max_side_trace_rms_mm", "Tracking the imposed reference motion", "Larger side RMS (mm)")
    ), plots, "02_displacement_tracking.png")
    q_maps(q_ref, ref_peak, xy, q, plots)
    for name, row in summary.items():
        print("{}: cut nodes {}, final force RMS {:.4g} N, peak Q {:.4f} at {}, Q RMSE {:.4g}"
              .format(name, row["cut_nodes"], row["final_force_rms_N"],
                      row["peak_Q"], row["peak_Q_element"], row["Q_rmse"]))
    print(a.out)


if __name__ == "__main__":
    main()
