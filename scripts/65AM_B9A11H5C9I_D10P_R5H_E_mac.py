"""Evaluate a held-out two-direction K11 move against paired Abaqus results."""
import argparse
import importlib
import json
import warnings
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

previous = importlib.import_module("65AM_B9A11H5C9I_D10P_R5H_D_mac")
vector_rms = previous.vector_rms
COLORS = {"Abaqus": "#252f40", "Linear": "#178577", "Quadratic": "#b76824",
          "DeepONet": "#6d50a3", "Measured sum": "#858d99"}


def tensor(rows, nodes):
    data = np.asarray([[r[str(n)] for n in nodes] for r in rows], dtype=float)
    if data.shape != (len(rows), len(nodes), 3) or not np.isfinite(data).all():
        raise ValueError("Invalid R5H-E nodal array.")
    return data


def read_probe(bundle, label, nodes, count):
    data = {}
    for side in ("LOCAL", "EXTERIOR"):
        probe = json.loads(bundle.read("R5HE_{}_{}.json".format(label, side)))
        data[side] = {k: tensor(probe[k], nodes) for k in ("u", "rf")}
        if any(v.shape[0] != count for v in data[side].values()):
            raise ValueError("K11 probe frame count mismatch.")
    return data


def relative(delta, ref):
    norm = np.linalg.norm(ref)
    return float(np.linalg.norm(delta)/norm) if norm else None


def train(data, b, exterior0, plus, minus, epochs):
    a_plus = data["L_exterior_plus_rf_N"] - exterior0
    a_minus = data["L_exterior_minus_rf_N"] - exterior0
    b_plus, b_minus = plus-exterior0, minus-exterior0
    # Branch coordinates are coefficients a and b divided by their pure-probe amplitudes.
    exact = np.stack(((a_plus-a_minus)/2, (a_plus+a_minus)/2,
                      (b_plus-b_minus)/2, (b_plus+b_minus)/2), axis=2)
    template = np.broadcast_to(b[None], exterior0.shape)
    features = np.concatenate((previous.interface_features(data), template), axis=-1)
    x = features.reshape(-1, features.shape[-1])
    y = exact.reshape(-1, 12)
    x_scaler = StandardScaler().fit(x)
    y_scale = np.maximum(np.sqrt(np.mean(y*y, axis=0)), 1e-10)
    estimator = MLPRegressor(hidden_layer_sizes=(48,48), activation="tanh", solver="adam",
                             alpha=1e-4, batch_size=512, max_iter=epochs,
                             learning_rate_init=0.002, random_state=11, tol=1e-6,
                             n_iter_no_change=30)
    xs = x_scaler.transform(x)
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        estimator.fit(xs, y/y_scale)
        learned = (estimator.predict(xs)*y_scale).reshape(exact.shape)
    learned[data["ramp_shape"] == 0] = 0.
    return exact, learned, estimator.n_iter_


def plot_all(plotdir, t, xyz, right, a, b, true_delta, candidates, force_curves):
    fig, axes = plt.subplots(1, 2, figsize=(10,4.2), layout="constrained")
    for ax, val, cmap, title, units in (
            (axes[0], np.linalg.norm(a, axis=1), "viridis", "Direction A", "Relative magnitude"),
            (axes[1], b[:,1], "coolwarm", "Direction B · vertical only", "Signed vertical weight")):
        selected = val[right]
        limits = {} if title=="Direction A" else dict(vmin=-np.max(abs(selected)), vmax=np.max(abs(selected)))
        im = ax.scatter(xyz[right,2], xyz[right,1], c=selected, cmap=cmap, s=30, **limits)
        ax.set(title=title, xlabel="Z across width (mm)", ylabel="Y through depth (mm)")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(im, ax=ax, label=units, shrink=.8)
    fig.suptitle("Displacement directions on X_RIGHT")
    fig.savefig(plotdir/"01_two_probe_directions.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
    for name, value in force_curves.items():
        axes[0].plot(t*1000, value, color=COLORS[name], lw=1.8,
                     ls="-" if name=="Abaqus" else "--", label=name)
    for name, value in {"Abaqus": true_delta, **candidates}.items():
        axes[1].plot(t*1000, vector_rms(value, axis=1), color=COLORS[name], lw=1.8,
                     ls="-" if name=="Abaqus" else "--", label=name)
    for ax, ttl, ylabel in zip(axes,
        ("Mixed trial · interface balance", "Mixed trial · exterior force change"),
        ("Nodal force mismatch RMS (N)", "Reaction-change RMS (N)")):
        ax.set(title=ttl, xlabel="Time (ms)", ylabel=ylabel)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(plotdir/"02_mixed_force_comparison.png", dpi=180)
    plt.close(fig)

    cross = true_delta-candidates["Measured sum"]
    rms_by_node = np.sqrt(np.mean(np.sum(cross[t >= .0065-2e-7]**2, axis=2), axis=0))
    order = np.argsort(rms_by_node)
    fig, ax = plt.subplots(figsize=(7.8,4.5),layout="constrained")
    im = ax.scatter(xyz[order,0], xyz[order,1], c=rms_by_node[order], s=28, cmap="magma")
    ax.set(title="Where the mixed reaction differs from the pure-probe sum",
           xlabel="X (mm)",ylabel="Y (mm)")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(im, ax=ax,label="Window nodal difference RMS (N)")
    fig.savefig(plotdir/"03_mixed_superposition_difference.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=180)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    data = previous.get_data(args.targets)
    previous.validate(data)
    t, xyz, labels = data["time_s"], data["xyz_mm"], data["node_labels"]
    active = data["active_mask"].astype(bool)
    window = t >= .0065-2e-7
    f0 = data["baseline_exterior_rf_N"]
    r0 = f0 + data["baseline_local_rf_N"]
    with ZipFile(args.bundle) as z:
        p = json.loads(z.read("R5HE_K11_plan.json"))
        nodes = p["cut"]
        if (p["case"] != "K11" or p["variant"] != "FIXED"
                or not np.array_equal(labels, nodes) or not np.array_equal(t, p["times_s"])
                or not np.array_equal(tensor(p["reference_command_u"], nodes),
                                      data["baseline_command_u_mm"])
                or set(labels[~active]) != set(p["frozen"])
                or not np.array_equal(xyz, [p["cut_xyz_mm"][str(n)] for n in nodes])):
            raise ValueError("R5H-C targets and R5H-E use different K11 commands or cut data.")
        a, b = data["direction_rms_one"], tensor([p["b_direction"]], nodes)[0]
        if abs(np.vdot(a,b)) > 1e-8 or not np.isclose(vector_rms(b),1.) or np.any(b[~active]):
            raise ValueError("Invalid independent direction or nonzero frozen node displacement.")
        pure_plus = read_probe(z, "BP", nodes, len(t))
        pure_minus = read_probe(z, "BM", nodes, len(t))
        bstep = float(p["probe_coefficients_mm"]["BP"][1])
        small_a, large_a = float(data["step_S_mm"]), float(data["step_L_mm"])
        if (bstep <= 0 or p["probe_coefficients_mm"]["BP"] != [0.,bstep]
                or p["probe_coefficients_mm"]["BM"] != [0.,-bstep]
                or p["probe_coefficients_mm"]["MIX"] != [-small_a,bstep]
                or float(p["first_direction_large_step_mm"]) != large_a):
            raise ValueError("Unexpected probe coefficients.")
        exact, learned, iters = train(data, b, f0, pure_plus["EXTERIOR"]["rf"],
                                      pure_minus["EXTERIOR"]["rf"], args.epochs)
        mixed = read_probe(z, "MIX", nodes, len(t))

    a_coeff = -small_a / large_a
    b_coeff = 1.
    weight = np.asarray([a_coeff,a_coeff*a_coeff,b_coeff,b_coeff*b_coeff])
    truth_exterior = mixed["EXTERIOR"]["rf"]
    local_rf = mixed["LOCAL"]["rf"]
    true_delta = truth_exterior-f0
    measured_additive = ((data["S_exterior_minus_rf_N"]-f0) +
                         (pure_plus["EXTERIOR"]["rf"]-f0))
    predictions = {
        "Linear": a_coeff*exact[:,:,0,:]+b_coeff*exact[:,:,2,:],
        "Quadratic": np.einsum("tnmc,m->tnc", exact, weight),
        "DeepONet": np.einsum("tnmc,m->tnc", learned, weight),
        "Measured sum": measured_additive,
    }
    curves = {"Abaqus": vector_rms(truth_exterior+local_rf, axis=1)}
    score = {}
    baseline_rms = float(vector_rms(r0[window]))
    for method, inc in predictions.items():
        residual = f0+inc+local_rf
        curves[method] = vector_rms(residual,axis=1)
        rel = relative((inc-true_delta)[window],true_delta[window])
        val = float(vector_rms(residual[window]))
        score[method] = dict(exterior_reaction_change_relative_error=rel,
                             interface_RMS_N_with_measured_local_RF=val,
                             interface_change_vs_baseline_pct=100*(val/baseline_rms-1))
    track = {}
    command_b = bstep * data["ramp_shape"][:,None,None] * b[None]
    for side in ("LOCAL", "EXTERIOR"):
        actual = (pure_plus[side]["u"]-pure_minus[side]["u"])/2
        track[side] = relative((actual-command_b)[window][:,active],
                               command_b[window][:,active])
    mac = args.out
    plots = mac/"plots"
    plots.mkdir(parents=True, exist_ok=True)
    summary = dict(case="K11", variant="FIXED", mixed_holdout_amplitude_mm=[-small_a, bstep],
                   mode_cosine=float(np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b)),
                   right_cut_active_nodes=len(p["active_right"]),
                   baseline_window_force_RMS_N=baseline_rms,
                   measured_mixed_force_window_RMS_N=float(vector_rms((truth_exterior+local_rf)[window])),
                   pure_B_incremental_U_tracking_rel=track,
                   trunk_iterations=iters, trunk_hit_iteration_limit=bool(iters==args.epochs),
                   models=score)
    (mac/"R5HE_K11_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(mac/"R5HE_K11_mixed_predictions.npz", node_labels=labels, time_s=t,
                        direction_a=a, direction_b=b, baseline_exterior_rf_N=f0,
                        true_mixed_exterior_rf_N=truth_exterior,
                        mixed_local_rf_N=local_rf,
                        **{name.lower().replace(" ","_")+"_mixed_exterior_rf_N":f0+delta
                           for name,delta in predictions.items()})
    plot_all(plots, t, xyz, np.isclose(xyz[:,0],9.) & active, a, b, true_delta,
             predictions, curves)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
