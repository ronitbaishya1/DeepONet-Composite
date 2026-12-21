"""Optional rebuild from Ronit's original archives. The compact data are bundled.
Run with --source pointing to a directory with the archives and --out a NEW directory.
Only NumPy and the Python standard library are used. Never load pickled objects.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def unpack(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        return dict(arrays)

def mesh(text):
    tables = {'*NODE': {}, '*ELEMENT,TYPE=C3D8I': {}, '*ELEMENT,TYPE=COH3D8': {}}
    dest = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            dest = tables.get(line.upper().replace(' ', ''))
        elif dest is not None:
            label, *values = [v.strip() for v in line.split(',') if v.strip()]
            require(int(label) not in dest, 'Repeated label')
            dest[int(label)] = list(map(float if dest is tables['*NODE'] else int, values))
    nodes, solid, coh = tables.values()
    require(sorted(solid) == list(range(1,9217)) and sorted(coh) == list(range(9217,9793)), 'K11 labels')
    conn = np.array([d[i] for d in [solid,coh] for i in sorted(d)], dtype=np.int32)
    require(conn.shape == (9792,8) and np.array_equal(np.unique(conn),np.arange(1,13051)), 'Connectivity')
    xyz = np.zeros((13051,3))
    xyz[1:] = [nodes[i] for i in range(1,13051)]
    return conn, xyz

def field_deck(text):
    # Output-only instrumentation of the existing conventional CZM model.
    block = '*ELEMENT OUTPUT, ELSET=COH_ALL\nS, LE, SDEG, DMICRTMAX, DMICRT, MMIXDME, NEEQ, STATUS\n'
    require(text.count(block) == 1, 'Unexpected POSTUR output request')
    new = (block.rstrip() + ', NFORC\n*ELEMENT OUTPUT, ELSET=PLY_ALL\nNFORC\n'
           '*NODE OUTPUT\nU, V, A\n')
    out = text.replace(block,new)
    require(out.replace(new,block)==text, 'Original deck changed outside field output')
    return out

def main(src,out):
    require(not out.exists() or not any(out.iterdir()), 'Choose an empty output folder')
    for folder in ['inputs','abaqus']:
        (out/folder).mkdir(parents=True,exist_ok=True)
    provenance = {}
    def read(archive, suffix):
        path = src/(archive+'.zip')
        with zipfile.ZipFile(path) as z:
            matches = [p for p in z.namelist() if (p == suffix or p.endswith('/'+suffix))
                       and '__MACOSX' not in p and not Path(p).name.startswith('._')]
            require(len(matches)==1, 'Expected a single '+suffix+' in '+str(path))
            raw = z.read(matches[0])
        provenance[path.name+'/'+matches[0]] = digest(raw)
        return raw

    lock_bytes = read('PF_CZM_04C10A0B_results','lock.json')
    lock = json.loads(lock_bytes)
    run = 'PF_CZM_04C10A3B_results'
    summary = json.loads(read(run,'C10A3B_summary.json'))
    require(summary['lock_sha256']==digest(lock_bytes) and summary['study']=='pilot'
            and summary['seeds']==[11] and summary['active_tolerance']==1e-4, 'Pilot identity')
    require(lock['targets']==['D_mean','D_max','Q_hist_max'], 'Target columns')
    deck = read('PF_CZM_04C9C','PF04C_POSTUR.inp').decode('ascii').replace('\r\n','\n')
    conn, xyz = mesh(deck)
    instrumented = field_deck(deck)
    (out/'abaqus'/'D4_POSTUR.inp').write_bytes(instrumented.encode('ascii'))
    selection = json.loads(read('H5C9I_D10P_R5H_B_K11','R5HB_K11_selection.json'))
    require(selection['solid_budget']==360 and selection['case']=='K11', 'Original budget')
    masks = {}
    for method in ['FIXED','LOCAL_ONLY','GRAPH']:
        ids = selection['base_local_solids'] + [i for p in selection['variants'].get(method,[])
                                                 for i in p['solid_elements']]
        masks[method] = np.isin(np.arange(1,9217), ids)
        require(masks[method].sum()==len(ids),'Repeated or missing solid')
    geom = dict(conn=conn, xyz=xyz, base_cut=np.array(selection['base_cut_nodes']),
                base_coh=np.array(selection['base_local_cohesives']), **masks)
    centers = xyz[conn[9216:]].mean(1)
    require(np.allclose(centers[:,1],2.),'Bond plane')
    for case,source in [('POSTUR','PF_CZM_04C9C'),('SLOW','PF_CZM_04C9A')]:
        fold = next(f for f in summary['folds'] if f['test']==case)
        require(fold in lock['folds'] and case not in fold['train']+[fold['validation']], 'Fold leak')
        rec = next(r for r in lock['cases'] if r['case']==case)
        raw = read(source,'PF04C_'+case+'.npz')
        require(digest(raw)==rec['source_sha256'], 'Raw case hash mismatch')
        d = unpack(raw)
        require(np.array_equal(d['node_labels'],np.arange(9217,9793)), 'Cohesive label order')
        require(np.allclose(d['coords_xz_mm'], centers[:,[0,2]],atol=1e-6), 'Coordinate mismatch')
        for key in ['edge_index','edge_geometric_weight','area_mm2','coords_xz_mm']:
            if key in geom:
                require(np.allclose(d[key],geom[key]), 'Geometry mismatch '+key)
            else:
                geom[key]=d[key]
        # Reconstruct from the archived integration points to independently verify alignment.
        D = d['reference_D_ip']
        Q = np.maximum.accumulate(d['reference_Q_ip'].max(2),axis=0)
        state = np.stack([D.mean(2),D.max(2),Q],axis=-1).astype(np.float32)
        require(np.allclose(state[1:],d['target_node_state'],atol=1e-7),'Reference target')
        data = dict(times=d['times_s'], current=state[:-1], truth=state[1:])
        for name,model in [('point','PointMatched'),('graph','Graph_DeepONet')]:
            path = f'folds/{case}/seed11/{model}_GateBCE/{case}_prediction.npz'
            saved = unpack(read(run,path))
            for key in ('current','truth'):
                require(np.allclose(saved[key],data[key],rtol=0,atol=1e-7), 'State mismatch '+case)
            require(np.allclose(saved['times'],data['times'][1:],rtol=0,atol=1e-8), 'Time shift')
            pred = saved['prediction'][:,:,1]
            require(np.isfinite(pred).all() and np.all(pred>=data['current'][:,:,1]-1e-7)
                    and (pred<=1+1e-7).all(), 'Invalid Dmax forecast')
            data[name] = pred
        np.savez_compressed(out/'inputs'/(case+'.npz'), **data)
    np.savez_compressed(out/'inputs'/'mesh.npz',**geom)
    meta = dict(member_sha256=provenance,study=summary['study'], seed=11, folds=summary['folds'],
                fields=lock['targets'], active_threshold=summary['active_tolerance'],
                input_sha256={p.name:digest(p.read_bytes()) for p in sorted((out/'inputs').glob('*.npz'))},
                deck_sha256=digest(instrumented.encode('ascii')))
    (out/'inputs'/'sources.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    main(args.source,args.out)
