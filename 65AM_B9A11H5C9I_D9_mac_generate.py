#!/usr/bin/env python3
"""H5-C9I-D9 axial mesh study from the corrected H5-C9I-D1 model.
Creates Abaqus inputs only; no FEM results are fabricated.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'H5C9I_D1_material_and_geometry.json'
OUTPUT = 'H5C9I_D9_MESH'
NX_VALUES = (48, 96)
MU_VALUES = (('1e-5', 1e-5), ('3e-5', 3e-5), ('1e-4', 1e-4))


def module_from_path(path):
    spec = importlib.util.spec_from_file_location('d1_corrected_generator', str(path))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def compose(original, metadata, mu):
    """Modify only cohesive viscosity and Abaqus step/output schedule."""
    starts = list(re.finditer(r'(?im)^\*STEP\b', original))
    if len(starts) != 1:
        raise RuntimeError('Expected one step in corrected D1 source input')
    prefix = original[:starts[0].start()]
    if '*SECTION CONTROLS' in prefix.upper():
        raise RuntimeError('Unexpected viscosity controls in D1 source')
    prefix, count = re.subn(
        r'(?im)^\*COHESIVE SECTION,([^\n]+)$',
        lambda m: '*SECTION CONTROLS, NAME=D1_VISCO, VISCOSITY=%.8g\n*COHESIVE SECTION,%s, CONTROLS=D1_VISCO' % (mu, m.group(1)),
        prefix,
    )
    if count != 1:
        raise RuntimeError('Expected one cohesive section definition')
    first = int(metadata['support_a_first'])
    second = int(metadata['support_b_first'])
    common = ('SUPPORT_A, 3, 3, 0.\nSUPPORT_B, 3, 3, 0.\n'
              '%d, 1, 1, 0.\n%d, 2, 2, 0.\n%d, 2, 2, 0.\n' % (first, first, second))
    field = ('*NODE OUTPUT\nU, RF\n'
             '*ELEMENT OUTPUT, ELSET=PLY_ALL\nS, LE\n'
             '*ELEMENT OUTPUT, ELSET=COH_ALL\nS, SDEG, DMICRT, QUADSCRT, STATUS\n')
    energy = '*OUTPUT, HISTORY, FREQUENCY=1\n*ENERGY OUTPUT\nALLIE, ALLSE, ALLWK, ALLCD\n'
    preload = ('*STEP, NAME=PRELOAD, NLGEOM=YES, INC=20000\n'
               '*STATIC\n0.00048, 0.96, 1.e-09, 0.0024\n'
               '*BOUNDARY\n' + common + 'LOAD_NODES, 3, 3, -0.48\n'
               '*OUTPUT, FIELD, NUMBER INTERVAL=96, TIME MARKS=NO\n'
               + field + energy + '*END STEP\n')
    postpeak = ('*STEP, NAME=POSTPEAK, NLGEOM=YES, INC=20000\n'
                '*STATIC\n0.00004, 0.04, 1.e-10, 0.00020\n'
                '*BOUNDARY\nLOAD_NODES, 3, 3, -0.5\n'
                '*OUTPUT, FIELD, NUMBER INTERVAL=160, TIME MARKS=NO\n'
                + field + energy + '*END STEP\n')
    result = prefix + preload + postpeak
    if result.count('*STEP,') != 2 or result.count('*END STEP') != 2:
        raise RuntimeError('Malformed analysis step count')
    for key in ('*DAMAGE INITIATION, CRITERION=QUADS', '*DAMAGE EVOLUTION, TYPE=ENERGY',
                '*ELEMENT, TYPE=COH3D8', '*ELEMENT, TYPE=C3D8R',
                '%d, 2, 2, 0.' % second):
        if key not in result:
            raise RuntimeError('Missing required model keyword: ' + key)
    return result


def generate_content(config_path):
    d1 = module_from_path(ROOT / '65AM_B9A11H5C9I_D1_mac_generate_delamination.py')
    cfg = json.loads(config_path.read_text())
    d1.require(cfg)
    original_material = cfg['ply_engineering_constants_MPa'].copy()
    original_cohesive = cfg['cohesive'].copy()
    for nx in NX_VALUES:
        c = json.loads(json.dumps(cfg))
        c['geometry']['nx_even'] = nx
        nodes, ply1, ply2, coh, surf = d1.mesh(c)
        with tempfile.TemporaryDirectory(prefix='H5C9I_D9_') as temp:
            src, man, _ = d1.write_inp(c, Path(temp))
            original = src.read_text()
        metadata = {'support_a_first': surf['first'], 'support_b_first': surf['second']}
        if c['ply_engineering_constants_MPa'] != original_material or c['cohesive'] != original_cohesive:
            raise RuntimeError('Mesh generation modified material parameters')
        for tag, mu in MU_VALUES:
            job = 'H5C9I_D9_nx%d_%s' % (nx, tag)
            yield job, compose(original, metadata, mu), {
                'nx': nx, 'ny': int(c['geometry']['ny']), 'nz_per_ply': int(c['geometry']['nz_per_ply']),
                'viscosity': mu, 'nodes': len(nodes), 'solids': len(ply1) + len(ply2),
                'cohesive': len(coh), 'dx_mm': surf['dx'], 'dy_mm': surf['dy'],
                'model': 'D1 corrected BC + D8 two-step loading; elastic orthotropic plies + cohesive damage'
            }


def check_config():
    if not CONFIG.exists():
        raise RuntimeError('Missing bundled config ' + str(CONFIG))
    values = list(generate_content(CONFIG))
    if len(values) != 6:
        raise RuntimeError('Expected six Abaqus input decks')
    for name, content, meta in values:
        if 'LOAD_NODES, 3, 3, -0.48' not in content or 'LOAD_NODES, 3, 3, -0.5' not in content:
            raise RuntimeError('Incorrect loading ' + name)
        if content.count('*STEP,') != 2 or meta['cohesive'] != meta['nx'] * meta['ny']:
            raise RuntimeError('Input structure failed ' + name)
    print('CHECK PASS: 6 D9 decks, physical constants preserved, correct supports and D8 loading schedule')
    return values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'check', 'generate'], required=True)
    ap.add_argument('--out', default=OUTPUT)
    a = ap.parse_args()
    values = check_config()
    if a.stage == 'selftest':
        print('SELFTEST PASS: no synthetic physics results generated')
        return
    if a.stage == 'check':
        return
    out = Path(a.out)
    if a.stage == 'generate':
        if out.exists() and any(out.iterdir()):
            raise RuntimeError('Protected directory contains files: ' + str(out))
        out.mkdir(parents=True, exist_ok=True)
        manifest = {'source': 'H5C9I_D1_material_and_geometry.json',
                    'notes': 'Literature-informed exploratory two-ply benchmark, not validated laminate failure',
                    'study': 'Axial mesh refinement only; 48/96; D8 loading and 3 viscosity settings',
                    'jobs': {}}
        for name, content, info in values:
            target = out / (name + '.inp')
            target.write_text(content)
            info['input_sha256'] = hashlib.sha256(content.encode()).hexdigest()
            manifest['jobs'][name] = info
            print('GENERATED', target, 'elements:', info['solids'], 'solid +', info['cohesive'], 'cohesive')
        (out / 'H5C9I_D9_manifest.json').write_text(json.dumps(manifest, indent=2))
        print('PASS: completed six D9 Abaqus input files')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('NOT READY:', exc)
        sys.exit(2)
