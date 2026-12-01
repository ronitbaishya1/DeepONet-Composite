# Standalone Abaqus/Explicit exporter for PF-CZM Step 04C1.
# It does NOT import PF_CZM_04A_export.py.
# Run from the ODBS folder:
# abaqus python scripts\PF_CZM_04C1_export.py --root .

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


def vec(value):
    raw = value.dataDouble if str(value.precision) == "DOUBLE_PRECISION" else value.data
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite ODB value at element %s" % getattr(value, "elementLabel", "?"))
    return arr


def get_cohesive_instance(odb, expected_connectivity):
    matches = []
    for inst in odb.rootAssembly.instances.values():
        connectivity = {
            int(el.label): [int(n) for n in el.connectivity]
            for el in inst.elements if el.type == "COH3D8"
        }
        if connectivity == expected_connectivity:
            matches.append(inst)
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one matching COH3D8 instance; found %d" % len(matches)
        )
    return matches[0]


def extract_ip_field(frame, inst, field_name, expected_elements, components=None):
    """Return {(elementLabel, integrationPoint): scalar or selected vector}."""
    if field_name not in frame.fieldOutputs:
        return {}, {"field_present": False, "component_labels": []}

    from abaqusConstants import INTEGRATION_POINT

    field = frame.fieldOutputs[field_name]
    subset = field.getSubset(region=inst).getSubset(elementType="COH3D8")
    component_labels = [str(x).upper() for x in field.componentLabels]

    component_indices = None
    if components is not None:
        requested = [x.upper() for x in components]
        if all(x in component_labels for x in requested):
            component_indices = [component_labels.index(x) for x in requested]
        else:
            raise ValueError(
                "%s component labels %s do not contain requested %s"
                % (field_name, component_labels, requested)
            )

    data = {}
    for value in subset.values:
        element = int(value.elementLabel)
        if element not in expected_elements:
            continue
        if value.position != INTEGRATION_POINT:
            raise ValueError(
                "%s is not at integration points; position=%s"
                % (field_name, str(value.position))
            )
        key = (element, int(value.integrationPoint))
        if key in data:
            raise ValueError("Duplicate %s integration point %s" % (field_name, key))
        arr = vec(value)
        if components is None:
            if len(arr) != 1:
                raise ValueError("Expected scalar %s; got %d components" % (field_name, len(arr)))
            data[key] = float(arr[0])
        else:
            if component_indices is None or max(component_indices) >= len(arr):
                raise ValueError("Cannot map components for %s at %s" % (field_name, key))
            data[key] = arr[component_indices]

    return data, {
        "field_present": True,
        "component_labels": component_labels,
        "subset_values": len(subset.values),
    }


def pack_ip_field(data, expected_keys, field_name, frame_index, allow_missing):
    missing = [key for key in expected_keys if key not in data]
    extras = [key for key in data if key not in set(expected_keys)]
    if extras:
        raise ValueError(
            "%s frame %d contains unexpected integration points: %s"
            % (field_name, frame_index, extras[:8])
        )
    if missing and not allow_missing:
        raise ValueError(
            "%s frame %d is missing %d integration points; first=%s"
            % (field_name, frame_index, len(missing), missing[:8])
        )

    first_value = next(iter(data.values()), None)
    if first_value is None:
        width = 3 if field_name in ("S", "LE") else 1
    else:
        width = len(first_value) if isinstance(first_value, np.ndarray) else 1

    values = np.full((len(expected_keys), width), np.nan, dtype=float)
    valid = np.zeros(len(expected_keys), dtype=bool)
    for j, key in enumerate(expected_keys):
        if key in data:
            val = data[key]
            values[j, :] = np.asarray(val, dtype=float).reshape(-1)
            valid[j] = True

    if width == 1:
        values = values[:, 0]
    return values, valid, len(missing)


def read_status(frame, inst, expected_elements, sorted_labels):
    """STATUS is whole-element output; collapse duplicate records conservatively."""
    if "STATUS" not in frame.fieldOutputs:
        raise ValueError("STATUS field is absent at frame time %.9g" % float(frame.frameValue))

    field = frame.fieldOutputs["STATUS"]
    subset = field.getSubset(region=inst).getSubset(elementType="COH3D8")
    values_by_element = {}
    positions = Counter()

    for value in subset.values:
        element = int(value.elementLabel)
        if element not in expected_elements:
            continue
        arr = vec(value)
        if len(arr) != 1:
            raise ValueError("STATUS should be scalar for element %d" % element)
        values_by_element.setdefault(element, []).append(float(arr[0]))
        positions[str(value.position)] += 1

    missing = expected_elements - set(values_by_element)
    if missing:
        raise ValueError(
            "STATUS frame %.9g is missing elements %s"
            % (float(frame.frameValue), sorted(missing)[:12])
        )

    # If Abaqus writes more than one whole-element record, use the minimum.
    # This is conservative for detecting any inactive/deleted record.
    row = np.asarray(
        [min(values_by_element[label]) for label in sorted_labels], dtype=float
    )
    counts = [len(values_by_element[label]) for label in sorted_labels]
    return row, min(counts), max(counts), dict(positions)


def read_history(step, required, node_label=None):
    found = []
    for name, region in step.historyRegions.items():
        if node_label is not None:
            if not re.search(r"\." + str(node_label) + r"$", str(name)):
                continue
        if all(key in region.historyOutputs for key in required):
            found.append((name, region))

    if len(found) != 1:
        raise ValueError(
            "Expected one history region for %s; found %s"
            % (required, [item[0] for item in found])
        )

    name, region = found[0]
    result = {}
    for key in required:
        arr = np.asarray(region.historyOutputs[key].data, dtype=float)
        if (
            arr.ndim != 2 or arr.shape[1] != 2
            or not np.isfinite(arr).all()
            or np.any(np.diff(arr[:, 0]) <= 0)
        ):
            raise ValueError("Invalid history output %s in %s" % (key, name))
        result[key] = arr
    return result, str(name)


def parse_node_from_inp(text, set_name):
    lines = text.splitlines()
    node_label = None
    for i, line in enumerate(lines):
        upper = line.strip().upper()
        if upper.startswith("*NSET") and ("NSET=" + set_name.upper()) in upper:
            for raw in lines[i + 1:]:
                item = raw.strip()
                if not item:
                    continue
                if item.startswith("*"):
                    break
                node_label = int(item.split(",")[0].strip())
                break
            break

    if node_label is None:
        raise ValueError("Could not find node set " + set_name)

    coordinates = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("*NODE"):
            for raw in lines[i + 1:]:
                item = raw.strip()
                if not item:
                    continue
                if item.startswith("*"):
                    break
                parts = [x.strip() for x in item.split(",")]
                if len(parts) >= 4:
                    try:
                        if int(parts[0]) == node_label:
                            coordinates = [float(parts[1]), float(parts[2]), float(parts[3])]
                    except ValueError:
                        pass

    if coordinates is None:
        raise ValueError("Could not find coordinates for RP node %d" % node_label)
    return node_label, np.asarray(coordinates, dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    outroot = root / "results" / "PF_CZM_04C1_K11"
    modeldir = outroot / "models"
    solver = outroot / "solver"
    job = "PF04C_BASE_HR"

    plan_path = modeldir / "plan.json"
    model_path = modeldir / (job + ".inp")
    odb_path = solver / (job + ".odb")
    sta_path = solver / (job + ".sta")

    plan = json.loads(plan_path.read_text())
    spec = plan["jobs"][job]
    mesh = plan["mesh"][str(spec["nz"])]

    actual_hash = hashlib.sha256(
        model_path.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if actual_hash != spec["sha256"]:
        raise ValueError("Input deck hash does not match plan.json")

    if not odb_path.is_file():
        raise ValueError("ODB not found: " + str(odb_path))
    if (solver / (job + ".lck")).exists():
        raise ValueError("ODB is locked. Close Abaqus/Viewer before exporting.")

    status_text = sta_path.read_text(errors="replace") if sta_path.exists() else ""
    if not re.search(
        r"THE ANALYSIS HAS COMPLETED SUCCESSFULLY|ANALYSIS HAS COMPLETED SUCCESSFULLY",
        status_text, re.I
    ):
        raise ValueError("The .sta file does not confirm successful completion.")

    rp_label, rp_xyz = parse_node_from_inp(
        model_path.read_text(errors="replace"), "RP_LOAD"
    )
    if rp_label != int(spec["rp_load"]):
        raise ValueError("RP_LOAD label differs from plan.json")

    from odbAccess import openOdb
    odb = openOdb(path=str(odb_path), readOnly=True)
    try:
        expected_connectivity = {
            int(label): list(map(int, conn))
            for label, conn in mesh["coh_connectivity"].items()
        }
        expected_elements = set(expected_connectivity)
        inst = get_cohesive_instance(odb, expected_connectivity)

        coordinates = {
            int(node.label): np.asarray(node.coordinates, dtype=float)
            for node in inst.nodes
        }
        for label, xyz in mesh["coh_nodes"].items():
            label = int(label)
            if label not in coordinates:
                raise ValueError("Cohesive node %d is missing from ODB" % label)
            if np.max(np.abs(coordinates[label] - np.asarray(xyz, dtype=float))) > 1e-5:
                raise ValueError("Cohesive mesh coordinate mismatch at node %d" % label)

        if rp_label not in coordinates:
            raise ValueError("RP_LOAD node is not in the verified ODB instance")
        if np.max(np.abs(coordinates[rp_label] - rp_xyz)) > 1e-6:
            raise ValueError("RP_LOAD coordinates do not match the input deck")

        step = odb.steps[spec["step"]]
        frames = step.frames
        times = np.asarray([float(frame.frameValue) for frame in frames], dtype=float)

        if (
            len(times) < 500 or abs(times[0]) > 1e-9
            or np.any(np.diff(times) <= 0)
            or abs(times[-1] - float(spec["duration_s"])) > 2e-7
        ):
            raise ValueError(
                "Unexpected frame history: %d frames, time range %.9g to %.9g s"
                % (len(times), times[0], times[-1])
            )

        # Establish the expected integration-point keys from the first complete S frame.
        first_s, first_info = extract_ip_field(
            frames[0], inst, "S", expected_elements, ["S33", "S13", "S23"]
        )
        expected_keys = sorted(first_s)
        if len(expected_keys) != 4 * len(expected_elements):
            raise ValueError(
                "Expected 4 stress integration points per cohesive element; found %d keys"
                % len(expected_keys)
            )
        counts = Counter(key[0] for key in expected_keys)
        if set(counts) != expected_elements or any(counts[label] != 4 for label in expected_elements):
            raise ValueError("First-frame stress output does not have four IPs per element")

        sorted_labels = sorted(expected_elements)
        h, history_name = read_history(step, ("U2", "RF2"), rp_label)
        energy, energy_name = read_history(
            step, ("ALLIE", "ALLKE", "ALLAE", "ALLWK", "ETOTAL", "ALLDMD")
        )

        nframes = len(frames)
        nip = len(expected_keys)
        stress = np.full((nframes, nip, 3), np.nan, dtype=float)
        strain = np.full((nframes, nip, 3), np.nan, dtype=float)
        stress_valid = np.zeros((nframes, nip), dtype=bool)
        strain_valid = np.zeros((nframes, nip), dtype=bool)
        damage = np.empty((nframes, nip), dtype=float)
        dmicrtmax = np.empty((nframes, nip), dtype=float)
        mode_mix = np.empty((nframes, nip), dtype=float)
        neeq = np.empty((nframes, nip), dtype=float)
        status_rows = np.empty((nframes, len(sorted_labels)), dtype=float)
        status_count_min = np.empty(nframes, dtype=int)
        status_count_max = np.empty(nframes, dtype=int)
        status_position_counts = []
        missing_stress = []
        missing_strain = []

        for fi, frame in enumerate(frames):
            sdata, sinfo = extract_ip_field(
                frame, inst, "S", expected_elements, ["S33", "S13", "S23"]
            )
            srow, smask, smissing = pack_ip_field(
                sdata, expected_keys, "S", fi, allow_missing=True
            )
            stress[fi] = srow
            stress_valid[fi] = smask
            if smissing:
                missing_stress.append({
                    "frame_index": fi, "time_s": float(times[fi]),
                    "missing_integration_points": int(smissing),
                })

            ledata, leinfo = extract_ip_field(
                frame, inst, "LE", expected_elements, ["LE33", "LE13", "LE23"]
            )
            lerow, lemask, le_missing = pack_ip_field(
                ledata, expected_keys, "LE", fi, allow_missing=True
            )
            strain[fi] = lerow
            strain_valid[fi] = lemask
            if le_missing:
                missing_strain.append({
                    "frame_index": fi, "time_s": float(times[fi]),
                    "missing_integration_points": int(le_missing),
                })

            for field_name, target in (
                ("SDEG", damage),
                ("DMICRTMAXVAL", dmicrtmax),
                ("MMIXDME", mode_mix),
                ("NEEQ", neeq),
            ):
                values, info = extract_ip_field(
                    frame, inst, field_name, expected_elements, None
                )
                row, valid, missing = pack_ip_field(
                    values, expected_keys, field_name, fi, allow_missing=False
                )
                target[fi] = row

            status_row, count_min, count_max, positions = read_status(
                frame, inst, expected_elements, sorted_labels
            )
            status_rows[fi] = status_row
            status_count_min[fi] = count_min
            status_count_max[fi] = count_max
            status_position_counts.append(positions)

            if fi % 100 == 0 or fi == nframes - 1:
                print(
                    "%s frame %d / %d, t=%.6f ms, S valid=%d/%d, LE valid=%d/%d"
                    % (
                        job, fi + 1, nframes, times[fi] * 1000.0,
                        int(stress_valid[fi].sum()), nip,
                        int(strain_valid[fi].sum()), nip,
                    ),
                    flush=True,
                )

        arrays = {
            "times_s": times,
            "ip_keys": np.asarray(expected_keys, dtype=int),
            "traction_MPa": stress,
            "traction_valid_ip": stress_valid,
            "traction_valid_frame": np.all(stress_valid, axis=1),
            "nominal_strain": strain,
            "nominal_separation_mm": strain * float(plan["T0_mm"]),
            "strain_valid_ip": strain_valid,
            "strain_valid_frame": np.all(strain_valid, axis=1),
            "SDEG": damage,
            "DMICRTMAXVAL": dmicrtmax,
            "MMIXDME": mode_mix,
            "NEEQ": neeq,
            "STATUS": status_rows,
            "STATUS_record_count_min": status_count_min,
            "STATUS_record_count_max": status_count_max,
            "labels": np.asarray(sorted_labels, dtype=int),
            "centers_xz_mm": np.asarray(
                [mesh["centers_xz"][str(label)] for label in sorted_labels],
                dtype=float,
            ),
            "area_mm2": np.full(len(sorted_labels), float(mesh["area_mm2"])),
            "hist_U2": h["U2"],
            "hist_RF2": h["RF2"],
        }
        for key, value in energy.items():
            arrays["hist_" + key] = value

        npz_path = outroot / (job + ".npz")
        np.savez_compressed(str(npz_path), **arrays)

        meta = {
            "job": job,
            "step": spec["step"],
            "frames": int(nframes),
            "field_interval_s_median": float(np.median(np.diff(times))),
            "mesh_verified": True,
            "input_sha256": spec["sha256"],
            "history_region": history_name,
            "energy_region": energy_name,
            "rp_load_label": int(rp_label),
            "rp_load_coordinates": rp_xyz.tolist(),
            "cohesive_elements": int(len(sorted_labels)),
            "cohesive_integration_points": int(len(expected_keys)),
            "stress_missing_frames": missing_stress,
            "strain_missing_frames": missing_strain,
            "stress_valid_frame_count": int(np.sum(np.all(stress_valid, axis=1))),
            "strain_valid_frame_count": int(np.sum(np.all(strain_valid, axis=1))),
            "STATUS_record_count_min_over_frames": int(status_count_min.min()),
            "STATUS_record_count_max_over_frames": int(status_count_max.max()),
            "STATUS_positions_seen": status_position_counts,
            "DMICRT": "not present in ODB; DMICRTMAXVAL exported instead",
            "complete_status_log": True,
            "export_policy": "Missing S/LE samples are stored as NaN with explicit validity masks; no values are interpolated or invented.",
        }
        meta_path = outroot / (job + ".json")
        meta_path.write_text(json.dumps(meta, indent=2))

        zip_path = outroot / (job + "_exports.zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(modeldir / "plan.json", "plan.json")
            archive.write(npz_path, job + ".npz")
            archive.write(meta_path, job + ".json")
            for extension in ("sta", "dat", "msg", "log"):
                file_path = solver / (job + "." + extension)
                if file_path.exists():
                    archive.write(file_path, file_path.name)

        print("EXPORT COMPLETE:", zip_path)
        print(json.dumps(meta, indent=2))
    finally:
        odb.close()


if __name__ == "__main__":
    main()
