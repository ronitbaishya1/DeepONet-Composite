"""Build and export the K11 paired Abaqus/Explicit replay experiment."""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

TAG = "H5C9I_D10P_R5H_B"
SOURCE = "H5C9I_D10P_R5F_B2B"
FULL = SOURCE + "_nx144_K11_080"
VARIANTS = ("FIXED", "LOCAL_ONLY", "GRAPH")
FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
TARGET = 0.0255
TOL_TIME = 2e-7
STEP = "R5HB_REPLAY"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def blocks(path):
    return keyword_blocks(path.read_text())


def keyword_blocks(text):
    result = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            result.append((line, []))
        else:
            result[-1][1].append(line)
    return result


def tokens(row):
    return [part.strip() for part in row.split(",") if part.strip()]


def flavor(key):
    return key.split(",")[0].upper()


def option(key, name):
    prefix = name.upper() + "="
    fields = [piece.strip() for piece in key.upper().split(",")]
    return next((field[len(prefix):] for field in fields if field.startswith(prefix)), "")


def read_model(src):
    nodes, solids, cohesive, sets = {}, {}, {}, {}
    for key, rows in src:
        if flavor(key) == "*NODE":
            for row in rows:
                n, *xyz = tokens(row)
                nodes[int(n)] = [float(x) for x in xyz]
        elif flavor(key) == "*ELEMENT":
            by_type = {"C3D8I": solids, "COH3D8": cohesive}
            table = by_type[option(key, "TYPE")]
            for row in rows:
                e, *conn = map(int, tokens(row))
                if len(conn) != 8 or e in table:
                    raise ValueError("Unexpected element record: " + row)
                table[e] = tuple(conn)
        elif flavor(key) == "*ELSET":
            sets[option(key, "ELSET")] = {
                int(v) for row in rows for v in tokens(row)
            }
    if len(solids) != 9216 or len(cohesive) != 576:
        raise ValueError("Unexpected K11 mesh size.")
    return nodes, solids, cohesive, sets


def model_faces(conn):
    return [tuple(sorted(conn[i] for i in face)) for face in FACES]


def partition(src, selection):
    nodes, solids, cohesive, sets = read_model(src)
    face_to_solid = defaultdict(set)
    for e, conn in solids.items():
        for face in model_faces(conn):
            face_to_solid[face].add(e)
    cohesion = {
        e: set().union(*(face_to_solid[face] for face in model_faces(conn)))
        for e, conn in cohesive.items()
    }
    if any(len(support) != 2 for support in cohesion.values()):
        raise ValueError("Each cohesive element must join two solids in the source model.")
    base = set(selection["base_local_solids"])
    partitions = {}
    for name in VARIANTS:
        selected = selection["variants"].get(name, ())
        added = {e for patch in selected for e in patch["solid_elements"]}
        if added.intersection(base) or not added.issubset(solids):
            raise ValueError("Selection contains existing/local or unknown solids.")
        if name != "FIXED" and len(added) != selection["solid_budget"]:
            raise ValueError("Selection misses the matched solid-element budget.")
        local = base | added
        cross = [e for e, support in cohesion.items() if len(support & local) == 1]
        if cross:
            raise ValueError("{} splits across a cohesive element: {}".format(name, cross[:4]))
        local_coh = {e for e, support in cohesion.items() if support <= local}
        sides = dict(LOCAL=(local, local_coh),
                     EXTERIOR=(set(solids) - local, set(cohesive) - local_coh))
        side_nodes = {
            role: {n for e in es for n in solids[e]} | {n for e in ec for n in cohesive[e]}
            for role, (es, ec) in sides.items()
        }
        cut = sorted(side_nodes["LOCAL"] & side_nodes["EXTERIOR"])
        shared = 0
        area = 0.
        for face, owners in face_to_solid.items():
            if len(owners) != 2 or len(owners & local) != 1:
                continue
            shared += 1
            xyz = [nodes[n] for n in face]
            spans = [max(p[i] for p in xyz) - min(p[i] for p in xyz) for i in range(3)]
            area += math.prod(v for v in spans if v > 1e-9)
        if not cut or not shared:
            raise ValueError("No shared cut in " + name)
        if name == "FIXED" and (cut != selection["base_cut_nodes"] or
                                local_coh != set(selection["base_local_cohesives"])):
            raise ValueError("Original R5G partition is not reproduced.")
        partitions[name] = dict(sides=sides, nodes=side_nodes, cut=cut, added=sorted(added),
                                patch_ids=[p["patch"] for p in selected],
                                face_count=shared, face_area_mm2=area)
    return (nodes, solids, cohesive, sets), partitions


def odb_values(frame, field, labels, attr):
    observed = defaultdict(list)
    for value in frame.fieldOutputs[field].values:
        label = getattr(value, attr, None)
        if label not in labels:
            continue
        data = value.dataDouble if str(value.precision) == "DOUBLE_PRECISION" else value.data
        vec = tuple(float(v) for v in data)
        if not all(math.isfinite(v) for v in vec):
            raise ValueError("Nonfinite ODB {} at {}".format(field, label))
        observed[label].append(vec)
    if set(observed) != labels:
        raise ValueError("Missing {} for labels {}".format(field, sorted(labels - observed.keys())[:8]))
    return observed


def nodal(frame, field, labels):
    values = odb_values(frame, field, labels, "nodeLabel")
    if any(len(rows) != 1 or len(rows[0]) != 3 for rows in values.values()):
        raise ValueError("Expected one three-component {} value per cut node.".format(field))
    return {label: rows[0] for label, rows in values.items()}


def cohesive_q(frame, labels):
    values = odb_values(frame, "S", labels, "elementLabel")
    names = [str(s).upper() for s in frame.fieldOutputs["S"].componentLabels]
    if all(k in names for k in ("S33", "S13", "S23")):
        indices = [names.index(k) for k in ("S33", "S13", "S23")]
    elif all(len(row) == 3 for rows in values.values() for row in rows):
        indices = [0, 1, 2]  # same COH3D8 convention as the previous exporter
    else:
        raise ValueError("Cannot identify cohesive stress components.")
    def q(stress):
        sn, s1, s2 = (stress[i] for i in indices)
        return (max(0., sn) / 20.)**2 + (s1 / 8.)**2 + (s2 / 8.)**2
    return {label: max(map(q, rows)) for label, rows in values.items()}


def reference(path, cut, cohesive, mesh_nodes):
    from odbAccess import openOdb

    odb = openOdb(path=str(path.resolve()), readOnly=True)
    try:
        frames = odb.steps["D10P_R1_HEALTHY"].frames
        source_nodes = {}
        for instance in odb.rootAssembly.instances.values():
            for node in instance.nodes:
                if node.label in cut:
                    if node.label in source_nodes:
                        raise ValueError("Duplicate full reference node {}".format(node.label))
                    source_nodes[node.label] = node.coordinates
        if set(source_nodes) != cut or any(
                math.dist(source_nodes[n], mesh_nodes[n]) > 1e-5 for n in cut):
            raise ValueError("Full reference ODB cut coordinates do not match the input deck.")
        stop = min(range(len(frames)), key=lambda i: abs(frames[i].frameValue - TARGET))
        if abs(frames[stop].frameValue - TARGET) > TOL_TIME:
            raise ValueError("Full K11 ODB needs a frame at 25.5 ms.")
        frames = [frames[i] for i in range(stop + 1)]
        times = [float(f.frameValue) for f in frames]
        if len(times) < 40 or abs(times[0]) > 1e-10 or any(
                b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Full reference frame times are incomplete or unsorted.")
        return times, [nodal(f, "U", cut) for f in frames], cohesive_q(frames[-1], cohesive)
    finally:
        odb.close()


def append_set(out, key, members):
    vals = sorted(members)
    if not vals:
        raise ValueError("Unexpected empty set: " + key)
    out.append(key)
    for i in range(0, len(vals), 16):
        out.append(", ".join(map(str, vals[i:i+16])))


def surface_components(facets, solids):
    """Return face components joined across element edges."""
    by_edge = defaultdict(list)
    for facet in facets:
        element, face = facet
        corners = [solids[element][i] for i in FACES[int(face[1:]) - 1]]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            by_edge[tuple(sorted((a, b)))].append(facet)
    adjacent = defaultdict(set)
    for items in by_edge.values():
        if len(items) > 2:
            raise ValueError("A beam surface edge belongs to more than two faces.")
        if len(items) == 2:
            a, b = items
            adjacent[a].add(b)
            adjacent[b].add(a)
    visited = set()
    components = []
    for seed in sorted(facets):
        if seed in visited:
            continue
        region = [seed]
        visited.add(seed)
        for face in region:
            new = sorted(adjacent[face] - visited)
            visited.update(new)
            region.extend(new)
        components.append(sorted(region))
    return components


def split_contact_surfaces(data):
    src = keyword_blocks(data)
    solids, sets = {}, {}
    for key, rows in src:
        word = flavor(key)
        if word == "*ELEMENT" and option(key, "TYPE") == "C3D8I":
            for row in rows:
                element, *conn = map(int, tokens(row))
                solids[element] = conn
        elif word == "*ELSET":
            sets[option(key, "ELSET")] = {int(v) for row in rows for v in tokens(row)}

    replacements = {}
    for key, rows in src:
        if flavor(key) != "*SURFACE" or option(key, "TYPE") != "ELEMENT":
            continue
        name = option(key, "NAME")
        facets = {(e, face) for row in rows for group, face in [tokens(row)]
                  for e in sets[group]}
        components = surface_components(facets, solids)
        if len(components) > 1:
            replacements[name] = components
    if not replacements:
        return data, {}

    out = []
    aliases = {}
    for key, rows in src:
        word = flavor(key)
        name = option(key, "NAME")
        if word == "*SURFACE" and name in replacements:
            aliases[name] = []
            for i, component in enumerate(replacements[name], 1):
                piece = "{}_C{:02d}".format(name, i)
                aliases[name].append(piece)
                by_face = defaultdict(set)
                for e, face in component:
                    by_face[face].add(e)
                surface_rows = []
                for face, labels in sorted(by_face.items()):
                    group = "R5HB_{}_{}".format(piece, face)
                    append_set(out, "*ELSET, ELSET=" + group, labels)
                    surface_rows.append(group + ", " + face)
                out += ["*SURFACE, TYPE=ELEMENT, NAME=" + piece] + surface_rows
        elif word == "*CONTACT PAIR":
            pairs = []
            for row in rows:
                main, secondary = tokens(row)
                pairs.extend(main + ", " + piece for piece in aliases.get(secondary, [secondary]))
            out += [key] + pairs
        else:
            out += [key] + rows
    return "\n".join(out) + "\n", {
        name: [len(component) for component in groups] for name, groups in replacements.items()
    }


def job_name(name, role):
    return "R5HB_K11_{}_{}".format(name, role)


def deck(src, mesh, part, role, times, u):
    _, _, _, sets = mesh
    es, ec = part["sides"][role]
    keep = part["nodes"][role]
    cut = set(part["cut"])
    out = ["*HEADING", "K11 paired replay " + role]
    # Keep rigid reference nodes separate and retain the original contact definitions.
    for key, rows in src:
        word = flavor(key)
        if word == "*STEP":
            break
        if word == "*HEADING":
            continue
        if word == "*NODE" and len(rows) > 1:
            rows = [row for row in rows if int(tokens(row)[0]) in keep]
        elif word == "*ELEMENT":
            members = es if option(key, "TYPE") == "C3D8I" else ec
            rows = [r for r in rows if int(tokens(r)[0]) in members]
        elif word == "*ELSET":
            name = option(key, "ELSET")
            members = {int(v) for r in rows for v in tokens(r)} & (es | ec)
            if members:
                append_set(out, key, members)
            elif not name.startswith("D10B_BEAM_"):
                raise ValueError("Empty material set " + name)
            continue
        elif word == "*SURFACE" and option(key, "TYPE") == "ELEMENT":
            rows = [r for r in rows if es & sets[tokens(r)[0]]]
            if not rows:
                continue
        elif word == "*NSET" and not option(key, "NSET").startswith("RP_"):
            continue
        out += [key] + rows

    defined_surfaces = {option(line, "NAME") for line in out
                        if line.startswith("*SURFACE, TYPE=ELEMENT")}
    for n in sorted(cut):
        for dof in range(3):
            out.append("*AMPLITUDE, NAME=R5HB_N{}_U{}, DEFINITION=TABULAR, TIME=STEP TIME, SMOOTH=0.05"
                       .format(n, dof + 1))
            pairs = ["{:.12g}, {:.12g}".format(t, f[n][dof]) for t, f in zip(times, u)]
            out.extend(", ".join(pairs[i:i+4]) for i in range(0, len(pairs), 4))

    out += ["*STEP, NAME=" + STEP + ", NLGEOM=YES",
            "*DYNAMIC, EXPLICIT", ", {:.12g}".format(times[-1])]
    for key, rows in src:
        word = flavor(key)
        if word == "*CONTACT PAIR":
            kept = [row for row in rows if tokens(row)[1] in defined_surfaces]
            if kept:
                out += [key] + kept
        if word == "*BOUNDARY":
            kept = []
            for row in rows:
                first = tokens(row)[0]
                if first.isdigit() and int(first) in cut:
                    raise ValueError("A global gauge node overlaps the replay cut.")
                if not first.isdigit() or int(first) in keep:
                    kept.append(row)
            if kept:
                out += [key] + kept
    for n in sorted(cut):
        for k in (1, 2, 3):
            out += ["*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=R5HB_N{}_U{}".format(n, k),
                    "{}, {}, {}, 1.".format(n, k, k)]
    out += ["*OUTPUT, FIELD, NUMBER INTERVAL={}".format(len(times) - 1),
            "*NODE OUTPUT", "U, RF", "*ELEMENT OUTPUT, ELSET=COH_ALL",
            "S", "*END STEP"]
    repaired, _ = split_contact_surfaces("\n".join(out) + "\n")
    return repaired


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    tmp.replace(path)


def build(root, args):
    result = root / "results" / TAG
    selection = json.loads((result / "R5HB_K11_selection.json").read_text())
    inp = args.reference_input or root / (SOURCE + "_MODELS") / (FULL + ".inp")
    odb = args.reference_odb or root / "results" / SOURCE / "solver" / (FULL + ".odb")
    if digest(inp) != selection["full_input_sha256"]:
        raise ValueError("Full K11 input differs from the verified R5F-B2B input: " + str(inp))
    src = blocks(inp)
    mesh, parts = partition(src, selection)
    print("Preserving the full K11 loading and contact; any new cut is prescribed from full K11 U.")
    for name, part in parts.items():
        print(name, "cut nodes:", len(part["cut"]), "local solids/cohesives:",
              [len(x) for x in part["sides"]["LOCAL"]], "cut area:", part["face_area_mm2"])
    if args.mode == "inspect":
        return
    union = set().union(*(set(p["cut"]) for p in parts.values()))
    times, u, q = reference(odb, union, set(mesh[2]), mesh[0])
    model_dir = root / (TAG + "_MODELS")
    model_dir.mkdir(exist_ok=True)
    (result / "solver").mkdir(exist_ok=True)
    manifest = dict(case="K11", source_odb=str(odb.resolve()), times_s=times,
                    reference_q=q, cohesive_xy={e: [sum(mesh[0][n][i] for n in conn)/8
                                                     for i in (0, 2)]
                                                  for e, conn in mesh[2].items()},
                    variants={}, runs={})
    # Cohesive interface is y=2 mm, so x–z are in-plane coordinates.
    for name, part in parts.items():
        cut = part["cut"]
        manifest["variants"][name] = dict(
            cut=cut, cut_xy={n: mesh[0][n] for n in cut},
            shared_faces=part["face_count"], face_area_mm2=part["face_area_mm2"],
            baseline_frozen_nodes=sorted(set(cut) & set(selection["frozen_base_nodes"])),
            added_solid_count=len(part["added"]), patch_ids=part["patch_ids"],
            reference_u=[{n: row[n] for n in cut} for row in u]
        )
        for role in ("LOCAL", "EXTERIOR"):
            job = job_name(name, role)
            path = model_dir / (job + ".inp")
            data = deck(src, mesh, part, role, times, u)
            if path.exists() and path.read_text() != data:
                raise ValueError("Existing deck differs: " + str(path))
            path.write_text(data)
            es, ec = part["sides"][role]
            manifest["runs"][job] = dict(variant=name, role=role, solids=len(es),
                                         cohesive=sorted(ec), deck_sha256=digest(path))
    write_json(result / "R5HB_K11_manifest.json", manifest)
    print("Wrote six input decks:", model_dir)


def repair_contact(root):
    """Repair just the generated exterior decks and refresh their recorded hashes."""
    result = root / "results" / TAG
    manifest_path = result / "R5HB_K11_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    model_dir = root / (TAG + "_MODELS")
    pending = []
    for job, run in manifest["runs"].items():
        if run["role"] != "EXTERIOR":
            continue
        path = model_dir / (job + ".inp")
        backup = path.with_suffix(".inp.before_contact_fix")
        if digest(path) == run["deck_sha256"]:
            original = path.read_text()
        elif backup.is_file() and digest(backup) == run["deck_sha256"]:
            original = backup.read_text()
        else:
            raise ValueError("Exterior deck differs from its recorded input: " + str(path))
        corrected, groups = split_contact_surfaces(original)
        if path.read_text() not in (original, corrected):
            raise ValueError("Exterior deck changed during repair: " + str(path))
        if groups:
            pending.append((job, run, path, backup, original, corrected, groups))

    for job, run, path, backup, original, corrected, groups in pending:
        if not backup.exists():
            backup.write_text(original)
        if path.read_text() != corrected:
            staged = path.with_suffix(".inp.tmp")
            staged.write_text(corrected)
            staged.replace(path)
        run["deck_sha256"] = digest(path)
        run["contact_surface_component_facets"] = groups
        print(job, groups)
    if pending:
        write_json(manifest_path, manifest)
    print("Exterior contact repair complete. Updated decks:", len(pending))


def export(root):
    from odbAccess import openOdb

    result = root / "results" / TAG
    manifest_path = result / "R5HB_K11_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    out = result / "exports"
    out.mkdir(exist_ok=True)
    for job, run in manifest["runs"].items():
        inp = root / (TAG + "_MODELS") / (job + ".inp")
        if digest(inp) != run["deck_sha256"]:
            raise ValueError("Input changed after build: " + str(inp))
        raw = (result / "solver" / (job + ".sta")).read_text(errors="replace")
        if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" not in raw.upper():
            raise ValueError(job + " did not complete.")
        if ("DECOMPOSED INTO 4 DOMAINS" not in raw.upper() or
                "SINGLE PRECISION PACKAGE AND EXPLICIT EXECUTABLES" not in raw.upper()):
            raise ValueError(job + " must use four domains and single precision.")
        wall = re.findall(r"WALLCLOCK TIME\s*\(SEC\)\s*=\s*([\d.]+)", raw, re.I)
        odb = openOdb(path=str(result / "solver" / (job + ".odb")), readOnly=True)
        try:
            frames = odb.steps[STEP].frames
            times = [float(f.frameValue) for f in frames]
            expected = manifest["times_s"]
            if len(times) != len(expected) or max(abs(a-b) for a,b in zip(times,expected)) > TOL_TIME:
                raise ValueError("Reference and paired frame times do not align for " + job)
            cut = set(manifest["variants"][run["variant"]]["cut"])
            data = dict(times_s=times, u=[nodal(f, "U", cut) for f in frames],
                        rf=[nodal(f, "RF", cut) for f in frames],
                        final_q=cohesive_q(frames[-1], set(run["cohesive"])),
                        wall_seconds=float(wall[-1]) if wall else None)
            write_json(out / (job + ".json"), data)
        finally:
            odb.close()
        print("Exported", job)
    destination = result / "R5HB_K11_exports.zip"
    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        z.write(manifest_path, manifest_path.name)
        for job in manifest["runs"]:
            p = out / (job + ".json")
            z.write(p, p.name)
    temporary.replace(destination)
    print("Copy this file to Mac:", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "build", "repair-contact", "export"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--reference-input", type=Path)
    parser.add_argument("--reference-odb", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        export(args.root.resolve())
    elif args.mode == "repair-contact":
        repair_contact(args.root.resolve())
    else:
        build(args.root.resolve(), args)
