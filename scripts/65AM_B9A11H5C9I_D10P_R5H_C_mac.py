"""Audit signed displacement probes and export DeepONet coupling evaluation targets."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROLES = ("LOCAL", "EXTERIOR")


def load(z, filename):
    return json.loads(z.read(filename + ".json"))


def array(rows, nodes):
    x = np.asarray([[row[str(n)] for n in nodes] for row in rows], dtype=float)
    if x.shape != (len(rows), len(nodes), 3) or not np.isfinite(x).all():
        raise ValueError("Invalid cut field shape or nonfinite values.")
    return x


def vector_rms(field):
    return np.sqrt(np.mean(np.sum(field**2, axis=-1), axis=-1))


def relative(delta, scale):
    norm = np.linalg.norm(scale)
    return float(np.linalg.norm(delta) / norm) if norm > 0 else None


def pull_fields(bundle, part, key, nodes):
    return {role: array(load(bundle, "R5HC_{}_{}".format(part, role))[key], nodes)
            for role in ROLES}


def analyze(bundle, out, prediction=None):
    plan = load(bundle, "R5HC_K11_plan")
    nodes = plan["cut"]
    t = np.asarray(plan["times_s"])
    late = t >= .0065 - 2e-7
    active = np.asarray([n not in plan["frozen"] for n in nodes])
    base_rf = {side: array(plan["baseline"][side]["rf"], nodes) for side in ROLES}
    base = base_rf["LOCAL"] + base_rf["EXTERIOR"]
    u = array(plan["reference_command_u"], nodes)
    direction = array([plan["direction"]], nodes)[0]
    x = np.clip((t-.0065)/(t[-1]-.0065), 0, 1)
    template = (x**3*(10.-15.*x+6.*x*x))[:, None, None] * direction[None, :, :]
    steps = plan["step_rms_mm"]
    method = plan["variant"]
    baseline_rms = float(np.sqrt(np.mean(vector_rms(base[late])**2)))
    slopes, curves, scores = {}, {"Baseline": vector_rms(base)}, {}
    targets = dict(node_labels=np.asarray(nodes), time_s=t, active_mask=active,
                   xyz_mm=np.asarray([plan["cut_xyz_mm"][str(n)] for n in nodes]),
                   baseline_command_u_mm=u, direction_rms_one=direction,
                   ramp_shape=x**3*(10.-15.*x+6.*x*x))
    for side in ROLES:
        targets["baseline_" + side.lower() + "_rf_N"] = base_rf[side]
    for size in ("S", "L"):
        amp = steps[size]
        plus_rf = pull_fields(bundle, size+"P", "rf", nodes)
        minus_rf = pull_fields(bundle, size+"M", "rf", nodes)
        plus_u = pull_fields(bundle, size+"P", "u", nodes)
        minus_u = pull_fields(bundle, size+"M", "u", nodes)
        total_plus = plus_rf["LOCAL"] + plus_rf["EXTERIOR"]
        total_minus = minus_rf["LOCAL"] + minus_rf["EXTERIOR"]
        odd = (total_plus-total_minus)/2
        even = (total_plus+total_minus)/2-base
        slopes[size] = odd/amp
        shifts = {}
        for sign, f in (("+", total_plus), ("-", total_minus)):
            name = "{} {}".format("Small" if size=="S" else "Large", sign)
            curves[name] = vector_rms(f)
            measured = float(np.sqrt(np.mean(curves[name][late]**2)))
            shifts[sign] = dict(window_rms_N=measured,
                                change_vs_baseline_pct=100*(measured/baseline_rms-1))
        track = {}
        targets["step_{}_mm".format(size)] = amp
        targets["command_{}_plus_u_mm".format(size)] = u + amp*template
        targets["command_{}_minus_u_mm".format(size)] = u - amp*template
        for side in ROLES:
            du = (plus_u[side]-minus_u[side])/2
            track[side] = relative((du-amp*template)[late][:,active],
                                   (amp*template)[late][:,active])
            prefix = "{}_{}".format(size, side.lower())
            targets[prefix+"_plus_rf_N"] = plus_rf[side]
            targets[prefix+"_minus_rf_N"] = minus_rf[side]
            targets[prefix+"_central_slope_N_per_mm"] = (plus_rf[side]-minus_rf[side])/(2*amp)
        scores[size] = dict(step_mm=amp, measured=shifts,
                            midpoint_defect_over_odd=relative(even[late], odd[late]),
                            odd_signal_over_base=relative(odd[late], base[late]),
                            incremental_u_tracking_rel=track)

    h = steps["L"]
    linear_error = {}
    for sign, factor in (("+",1),("-", -1)):
        label = "Large " + sign
        f = sum(pull_fields(bundle, "L"+("P" if factor==1 else "M"), "rf", nodes).values())
        predicted = base + factor*h*slopes["S"]
        curves["Forecast " + sign] = vector_rms(predicted)
        linear_error[sign] = relative((f-predicted)[late], (f-base)[late])
    result = dict(variant=method, baseline_window_force_RMS_N=baseline_rms,
                  small_vs_large_slope_rel=relative((slopes["S"]-slopes["L"])[late],
                                                    slopes["S"][late]),
                  small_step_predicting_large_relative_error=linear_error, probes=scores)
    out.mkdir(parents=True, exist_ok=True)
    (out/"R5HC_K11_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(out/"R5HC_K11_deeponet_cut_targets.npz", **targets)
    plots(t, curves, slopes, direction, targets["xyz_mm"], method, out)
    print(json.dumps(result, indent=2, allow_nan=False))
    if prediction is not None:
        audit_model(prediction, targets, late, out)


def audit_model(path, target, late, out):
    """Compare a checkpoint's predicted exterior result with Abaqus at the same inputs."""
    keys = ["baseline_exterior_rf_N"] + [
        "{}_exterior_{}_rf_N".format(size, sign)
        for size in ("S", "L") for sign in ("plus", "minus")
    ]
    with np.load(path, allow_pickle=False) as data:
        for key in ("node_labels", "time_s"):
            if key not in data or not np.array_equal(data[key], target[key]):
                raise ValueError("Model output does not match cut labels or times: " + key)
        fields = {}
        for key in keys:
            if key not in data:
                raise ValueError("Missing model output " + key)
            value = np.asarray(data[key], dtype=float)
            if value.shape != target[key].shape or not np.isfinite(value).all():
                raise ValueError("Wrong model output shape or nonfinite values for " + key)
            fields[key] = value
    key = "baseline_exterior_rf_N"
    predicted_balance = target["baseline_local_rf_N"] + fields[key]
    model = dict(
        baseline_exterior_rf_relative_error=relative(
            (fields[key]-target[key])[late], target[key][late]),
        hybrid_baseline_force_window_rms_N=float(
            np.sqrt(np.mean(vector_rms(predicted_balance[late])**2))),
        directional_slope_relative_error={}
    )
    for size in ("S", "L"):
        delta = fields[size+"_exterior_plus_rf_N"] - fields[size+"_exterior_minus_rf_N"]
        slope = delta/(2*target["step_{}_mm".format(size)])
        verified = target[size+"_exterior_central_slope_N_per_mm"]
        model["directional_slope_relative_error"][size] = relative(
            (slope-verified)[late], verified[late])
    (out/"R5HC_K11_deeponet_audit.json").write_text(json.dumps(model, indent=2, allow_nan=False)+"\n")
    print(json.dumps(model, indent=2, allow_nan=False))


def plots(t, curves, slopes, direction, xyz, method, out):
    def save(fig, filename):
        fig.savefig(out/filename, dpi=185, facecolor="white")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, size in zip(axes, ("Small", "Large")):
        ax.plot(t*1e3,curves["Baseline"],color="#516279",label="R5H-B baseline")
        for sign, color in (("+","#087e80"),("-","#ad5525")):
            ax.plot(t*1e3,curves[size+" "+sign],color=color,label=size+" "+sign)
            if size=="Large":
                ax.plot(t*1e3,curves["Forecast "+sign],ls="--",color=color,
                        label="From small step "+sign)
        ax.legend(frameon=False,fontsize=8)
        ax.set(xlabel="Time (ms)",ylabel="Nodal force mismatch RMS (N)",title=size+" probes")
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("{} cut · measured and predicted force balance".format(method))
    save(fig, "01_probe_force_balance.png")

    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    for key, label, color in (("S","Small","#087e80"),("L","Large","#ad5525")):
        ax.plot(t*1e3, vector_rms(slopes[key]), label=label, color=color)
    ax.set(xlabel="Time (ms)",ylabel="RMS force sensitivity (N/mm)",
           title="Are the small and large probe slopes consistent?")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.2)
    save(fig,"02_sensitivity_by_step_size.png")

    fig, ax = plt.subplots(figsize=(7,4.5), layout="constrained")
    nmag = np.linalg.norm(direction,axis=1)
    ix = np.argsort(nmag)
    points=ax.scatter(xyz[ix,0],xyz[ix,1],c=nmag[ix],s=22,cmap="viridis")
    ax.set(xlabel="X (mm)",ylabel="Y (mm)",title="Cut displacement probe · projection onto XY")
    ax.set_aspect("equal",adjustable="box")
    fig.colorbar(points,ax=ax,label="Relative probe magnitude")
    save(fig,"03_probe_location.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--prediction", type=Path, help="Optional matching exterior reaction predictions (NPZ).")
    args=parser.parse_args()
    with ZipFile(args.bundle) as bundle:
        analyze(bundle, args.out, args.prediction)
