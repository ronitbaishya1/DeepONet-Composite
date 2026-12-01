"""Compare a one-direction DeepONet with secants on held-out K11 probe amplitudes."""
import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

COLORS = {
    "Abaqus": "#242f42",
    "Zero increment": "#8390a0",
    "Linear secant": "#19877b",
    "Quadratic": "#c37528",
    "DeepONet": "#674e9a",
}
SIGNS = ("plus", "minus")


def vector_rms(x, axis=None):
    return np.sqrt(np.mean(np.sum(x**2, axis=-1), axis=axis))


def get_data(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def interface_features(data):
    t = data["time_s"]
    xyz = data["xyz_mm"]
    nt, nn = len(t), len(xyz)
    # Distinguish coincident cut nodes using their order within each coordinate group.
    # This is deterministic for the fixed Abaqus mesh; keep node ordering at inference.
    _, membership = np.unique(xyz, axis=0, return_inverse=True)
    visited = np.zeros(max(membership) + 1, dtype=int)
    coincident = np.empty(nn)
    for k, group in enumerate(membership):
        coincident[k] = visited[group]
        visited[group] += 1
    time = np.broadcast_to((t / t[-1])[:, None, None], (nt, nn, 1))
    geometry = np.broadcast_to(xyz[None], (nt, nn, 3))
    per_node = np.column_stack((coincident, data["active_mask"], data["direction_rms_one"]))
    per_node = np.broadcast_to(per_node[None], (nt, nn, per_node.shape[1]))
    baseline_u = data["baseline_command_u_mm"]
    return np.concatenate((time, geometry, per_node, baseline_u), axis=-1)


def branch(command, base, template, large_step):
    """Project a prescribed trajectory onto the measured displacement direction."""
    delta = command - base
    coefficient = np.vdot(template, delta) / np.vdot(template, template)
    remainder = np.linalg.norm(delta - coefficient * template)
    relative = float(remainder / np.linalg.norm(delta)) if np.linalg.norm(delta) else 0.
    if relative > 1e-6:
        raise ValueError("Command history lies outside the one-direction probe family.")
    a = float(coefficient / large_step)
    return a, np.array([a, a*a])


def validate(data):
    nodes, t = data["node_labels"], data["time_s"]
    if len(np.unique(nodes)) != len(nodes) or t.ndim != 1 or np.any(np.diff(t) <= 0):
        raise ValueError("Expected unique cut labels and strictly increasing times.")
    expected = (len(t), len(nodes), 3)
    histories = ["baseline_command_u_mm"] + [
        "baseline_{}_rf_N".format(side) for side in ("local", "exterior")
    ]
    for size in ("S", "L"):
        for sign in SIGNS:
            histories.extend(("command_{}_{}_u_mm".format(size, sign),
                              "{}_exterior_{}_rf_N".format(size, sign),
                              "{}_local_{}_rf_N".format(size, sign)))
    for key in histories:
        if data[key].shape != expected or not np.isfinite(data[key]).all():
            raise ValueError("Wrong shape or nonfinite values in " + key)
    if not 0 < float(data["step_S_mm"]) < float(data["step_L_mm"]):
        raise ValueError("The held-out amplitude must be smaller than the fitting amplitude.")


def fit_trunk(data, features, template, epochs):
    command0 = data["baseline_command_u_mm"]
    exterior0 = data["baseline_exterior_rf_N"]
    large_step = float(data["step_L_mm"])
    weights, deltas = [], []
    for sign in SIGNS:
        _, weight = branch(data["command_L_{}_u_mm".format(sign)], command0,
                           template, large_step)
        weights.append(weight)
        deltas.append(data["L_exterior_{}_rf_N".format(sign)] - exterior0)
    # The two large probes identify an odd and an even force coefficient at each query.
    # The small reactions are not read by this fit.
    coefficients = np.linalg.solve(np.asarray(weights), np.asarray(deltas).reshape(2, -1))
    coefficients = coefficients.reshape(2, *exterior0.shape).transpose(1, 2, 0, 3)
    x = features.reshape(-1, features.shape[-1])
    y = coefficients.reshape(-1, 6)
    x_scaler = StandardScaler().fit(x)
    y_scale = np.maximum(np.sqrt(np.mean(y*y, axis=0)), 1e-10)
    trunk = MLPRegressor(hidden_layer_sizes=(48, 48), activation="tanh", solver="adam",
                         alpha=1e-4, batch_size=512, max_iter=epochs,
                         learning_rate_init=0.002, random_state=11, tol=1e-6,
                         n_iter_no_change=30)
    x_scaled = x_scaler.transform(x)
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        trunk.fit(x_scaled, y / y_scale)
        fit = trunk.predict(x_scaled)
    learned = (fit * y_scale).reshape(coefficients.shape)
    learned[data["ramp_shape"] == 0] = 0.
    return coefficients, learned, trunk, x_scaler, y_scale


def evaluation(data, template, exact, neural):
    t = data["time_s"]
    late = t >= 0.0065 - 2e-7
    command0 = data["baseline_command_u_mm"]
    base = data["baseline_exterior_rf_N"]
    window0 = float(vector_rms((base + data["baseline_local_rf_N"])[late]))
    results, traces = {}, {}
    for sign in SIGNS:
        a, weight = branch(data["command_S_{}_u_mm".format(sign)], command0, template,
                           float(data["step_L_mm"]))
        truth = data["S_exterior_{}_rf_N".format(sign)]
        local = data["S_local_{}_rf_N".format(sign)]
        true_delta = truth - base
        true_balance = vector_rms(truth + local, axis=1)
        pred = {
            "Zero increment": np.zeros_like(base),
            "Linear secant": a * exact[:, :, 0, :],
            "Quadratic": np.einsum("tndc,d->tnc", exact, weight),
            "DeepONet": np.einsum("tndc,d->tnc", neural, weight),
        }
        scores = {}
        balance = {"Abaqus": true_balance}
        delta_rms = {"Abaqus": vector_rms(true_delta, axis=1)}
        for method, inc in pred.items():
            prediction = base + inc
            balance[method] = vector_rms(prediction + local, axis=1)
            delta_rms[method] = vector_rms(inc, axis=1)
            error = inc - true_delta
            change_norm = np.linalg.norm(true_delta[late])
            if change_norm == 0:
                raise ValueError("The held-out exterior reaction change is zero.")
            magnitude = float(vector_rms((prediction + local)[late]))
            scores[method] = {
                "exterior_change_relative_error_pct": float(
                    100*np.linalg.norm(error[late])/change_norm),
                "exterior_absolute_relative_error_pct": float(
                    100*np.linalg.norm(error[late])/np.linalg.norm(truth[late])),
                "hybrid_window_force_RMS_N_with_measured_local_RF": magnitude,
                "hybrid_window_change_vs_R5HB_pct": 100*(magnitude/window0 - 1),
            }
        results[sign] = {
            "normalized_amplitude": a,
            "Abaqus_window_force_RMS_N": float(vector_rms((truth + local)[late])),
            "Abaqus_window_change_vs_R5HB_pct": float(
                100*(vector_rms((truth + local)[late])/window0-1)),
            "models": scores,
        }
        traces[sign] = (balance, delta_rms)
    return results, traces, window0


def figures(t, results, traces, out):
    for which, ylabel, filename in (
        (0, "Nodal residual RMS (N)", "01_heldout_interface_balance.png"),
        (1, "Exterior reaction-change RMS (N)", "02_heldout_exterior_change.png"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, sign in zip(axes, SIGNS):
            for method, series in traces[sign][which].items():
                ax.plot(t*1000, series, color=COLORS[method],
                        ls="-" if method == "Abaqus" else "--",
                        lw=2 if method == "Abaqus" else 1.35, label=method)
            ax.set(xlabel="Time (ms)", ylabel=ylabel, title="Held-out small " + sign)
            ax.grid(axis="y", alpha=.22)
        axes[0].legend(frameon=False, fontsize=8)
        fig.savefig(out/filename, dpi=185)
        plt.close(fig)

    methods = ("Linear secant", "Quadratic", "DeepONet")
    fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
    for index, method in enumerate(methods):
        x = np.arange(2) + (index-1)*0.24
        heights = [results[s]["models"][method]["exterior_change_relative_error_pct"]
                   for s in SIGNS]
        bars = ax.bar(x, heights, 0.23, color=COLORS[method], label=method)
        ax.bar_label(bars, labels=["{:.1f}%".format(v) for v in heights], padding=3)
    ax.set(xticks=[0, 1], xticklabels=["Small +", "Small −"],
           ylabel="Relative error in exterior force change (%)")
    ax.margins(y=.16)
    ax.yaxis.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3)
    fig.savefig(out/"03_force_change_error.png", dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=180)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    data = get_data(args.targets)
    validate(data)
    features = interface_features(data)
    template = data["ramp_shape"][:, None, None] * data["direction_rms_one"][None]
    exact, neural, trunk, x_scaler, y_scale = fit_trunk(data, features, template, args.epochs)
    results, traces, window0 = evaluation(data, template, exact, neural)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plots = out/"plots"
    plots.mkdir(exist_ok=True)
    summary = {
        "case": "K11", "cut": "FIXED", "train_amplitudes": ["baseline", "large +", "large −"],
        "test_amplitudes": ["small +", "small −"], "trunk_epochs": trunk.n_iter_,
        "trunk_hit_iteration_limit": bool(trunk.n_iter_ == args.epochs),
        "baseline_window_RMS_N": window0, "heldout_results": results,
    }
    (out/"R5HD_K11_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    with (out/"R5HD_K11_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "probe", "model", *results["plus"]["models"]["DeepONet"]])
        writer.writeheader()
        for sign, result in results.items():
            for method, row in result["models"].items():
                writer.writerow(dict(probe=sign, model=method, **row))
    np.savez_compressed(out/"R5HD_K11_trunk_weights.npz", x_center=x_scaler.mean_,
                        x_scale=x_scaler.scale_, y_scale=y_scale,
                        **{"W"+str(i): v for i,v in enumerate(trunk.coefs_)},
                        **{"b"+str(i): v for i,v in enumerate(trunk.intercepts_)})
    figures(data["time_s"], results, traces, plots)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
