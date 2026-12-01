"""Export the K11 laminate meshes from the paired Abaqus ODBs."""
from __future__ import print_function

import argparse
import json
import os

from odbAccess import openOdb

SOLIDS = frozenset(("C3D8", "C3D8I", "C3D8R"))
COHESIVE = "COH3D8"


def export_mesh(path, cut_labels, cohesive_labels, instance_name):
    odb = openOdb(path=os.path.abspath(path), readOnly=True)
    try:
        instances = odb.rootAssembly.instances
        names = [instance_name] if instance_name else sorted(instances.keys())
        matches = []
        for name in names:
            instance = instances[name]
            elements = [
                (int(e.label), str(e.type), [int(n) for n in e.connectivity])
                for e in instance.elements if e.type in SOLIDS or e.type == COHESIVE
            ]
            solids = [e for e in elements if e[1] in SOLIDS]
            solid_nodes = {n for e in solids for n in e[2]}
            cohesive = {e[0] for e in elements if e[1] == COHESIVE}
            if solids and cut_labels <= solid_nodes and cohesive_labels <= cohesive:
                used = {n for e in elements for n in e[2]}
                coordinates = {
                    int(n.label): [float(x) for x in n.coordinates]
                    for n in instance.nodes if n.label in used
                }
                if len(coordinates) != len(used):
                    raise ValueError("Missing instance coordinates in " + name)
                matches.append(dict(
                    odb=os.path.basename(path), instance=name,
                    nodes=coordinates, elements=elements
                ))
        if len(matches) != 1:
            raise ValueError(
                "{}: expected one laminate instance, found {}. ODB instances: {}"
                .format(path, [m["instance"] for m in matches], names)
            )
        return matches[0]
    finally:
        odb.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--local-odb", required=True)
    parser.add_argument("--exterior-odb", required=True)
    parser.add_argument("--local-instance")
    parser.add_argument("--exterior-instance")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.plan) as source:
        plan = json.load(source)
    cut = set(plan["node_labels"])
    cohesive = set(plan["local_cohesive_elements"])
    result = dict(
        case=plan["case"],
        LOCAL=export_mesh(args.local_odb, cut, cohesive, args.local_instance),
        EXTERIOR=export_mesh(args.exterior_odb, cut, set(), args.exterior_instance)
    )
    parent = os.path.dirname(os.path.abspath(args.out))
    if not os.path.isdir(parent):
        os.makedirs(parent)
    with open(args.out, "w") as output:
        json.dump(result, output, separators=(",", ":"))
    for side in ("LOCAL", "EXTERIOR"):
        mesh = result[side]
        print("{}: {} | {} nodes | {} elements".format(
            side, mesh["instance"], len(mesh["nodes"]), len(mesh["elements"])
        ))
    print(os.path.abspath(args.out))


if __name__ == "__main__":
    main()
