from __future__ import print_function
"""R5G-B0: read-only mesh-side/interface topology audit for future *two-way* coupling.
Use `abaqus python` on Windows. This creates NO replacement exterior solver.
The local solver and full baseline MUST have identical node and element labels.
"""
import argparse,csv,json,math,hashlib
from pathlib import Path
from collections import defaultdict,Counter
TAG='H5C9I_D10P_R5G_B0'
FULL_DIR='H5C9I_D10P_R5F_B2B_MODELS'
LOCAL_DIR='H5C9I_D10P_R5G_A_MODELS'
FACES=((0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))

def need(c,msg):
    if not c:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    return h.hexdigest()
def parse_inp(p):
    need(p.exists(),'Missing input: '+str(p))
    n={};els={'C3D8I':{},'COH3D8':{}};typ=None
    with p.open(errors='replace') as f:
        for raw in f:
            s=raw.strip();u=s.upper()
            if not s or s.startswith('**'):continue
            if s.startswith('*'):
                if u.startswith('*NODE') and (',' not in u or 'NSET' not in u):typ='NODE'
                elif u.startswith('*ELEMENT,') and 'TYPE=C3D8I' in u:typ='C3D8I'
                elif u.startswith('*ELEMENT,') and 'TYPE=COH3D8' in u:typ='COH3D8'
                else:typ=None
                continue
            if typ is None:continue
            a=[x.strip() for x in s.split(',') if x.strip()]
            if typ=='NODE' and len(a)>=4:n[int(a[0])]=tuple(float(x) for x in a[1:4])
            elif typ in els and len(a)>=9:els[typ][int(a[0])]=tuple(int(x) for x in a[1:9])
    need(n and els['C3D8I'] and els['COH3D8'],'Input must have node, C3D8I and COH3D8 blocks')
    return n,els

def cut_name(xyz):
    eps=2.e-6
    # classify by plane of a WHOLE FACE, not by an individual corner node
    if all(abs(x[0]-3.5)<eps for x in xyz):return 'X_LEFT'
    if all(abs(x[0]-9.)<eps for x in xyz):return 'X_RIGHT'
    if all(abs(x[1]-3.)<eps for x in xyz):return 'Y_UPPER'
    return None

def quad_area(p):
    # triangulated quadrilateral; rectilinear C3D8I mesh
    def tri(a,b,c):
        u=[b[i]-a[i] for i in range(3)];v=[c[i]-a[i] for i in range(3)]
        q=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        return .5*math.sqrt(sum(w*w for w in q))
    return tri(p[0],p[1],p[2])+tri(p[0],p[2],p[3])

def extract(fulln,fe,localn,le):
    full=fe['C3D8I']; local=le['C3D8I']
    need(len(local)==1584,'Expected 1584 local solid elements')
    need(set(local).issubset(set(full)),'Local element IDs must be subset of full mesh')
    for e,c in local.items():need(c==full[e],'Element connectivity differs from full mesh: '+str(e))
    for n,p in localn.items():
        if n in fulln:need(all(abs(a-b)<1.e-6 for a,b in zip(p,fulln[n])),'Node position differs: '+str(n))
    need(set(le['COH3D8']).issubset(set(fe['COH3D8'])),'Local cohesive IDs not found in full')
    for eid,c in le['COH3D8'].items():need(c==fe['COH3D8'][eid],'Cohesive connectivity differs at '+str(eid))
    ownership=defaultdict(list)
    for e,conn in full.items():
        for face in FACES:
            nodes=tuple(conn[i] for i in face)
            ownership[tuple(sorted(nodes))].append((e,nodes))
    rows=[];counts=Counter();area=Counter();interface_labels=set();seen=set()
    for e,conn in local.items():
        for face in FACES:
            nodes=tuple(conn[i] for i in face); p=[fulln[i] for i in nodes]
            cut=cut_name(p)
            if cut is None:continue
            key=tuple(sorted(nodes)); own=ownership[key]
            # Cut is only if paired with exterior element (not a physical free face).
            if len(own)!=2:continue
            others=[q for q in own if q[0]!=e]
            need(len(others)==1,'Could not pair face '+str((e,key)))
            exterior=others[0][0]
            if exterior in local:continue
            need((e,key) not in seen,'Duplicate face');seen.add((e,key))
            a=quad_area(p);need(a>0 and math.isfinite(a),'Invalid face area')
            centroid=[sum(v[j] for v in p)/4. for j in range(3)]
            normals={'X_LEFT':(-1,0,0),'X_RIGHT':(1,0,0),'Y_UPPER':(0,1,0)}
            row=dict(cut=cut,local_solid_element=e,exterior_solid_element=exterior,
                     node_1=nodes[0],node_2=nodes[1],node_3=nodes[2],node_4=nodes[3],
                     x_mm=centroid[0],y_mm=centroid[1],z_mm=centroid[2],area_mm2=a,
                     outward_n1=normals[cut][0],outward_n2=normals[cut][1],outward_n3=normals[cut][2])
            rows.append(row);counts[cut]+=1;area[cut]+=a;interface_labels.update(nodes)
    rows.sort(key=lambda r:(r['cut'],r['local_solid_element']))
    need(set(counts)=={'X_LEFT','X_RIGHT','Y_UPPER'},'One or more cut planes missing: '+str(counts))
    need(sum(counts.values())>=180,'Too few shared 3D faces')
    for cut,expected in [('X_LEFT',24.),('X_RIGHT',24.),('Y_UPPER',44.)]:
        need(abs(area[cut]-expected)<.01,'Unexpected cut area '+cut+' '+str(area[cut]))
    need(len(interface_labels)<=300,'Face node labels exceed prescribed nodes')
    return rows,counts,area,interface_labels

def run(root,case,stage):
    full=root/FULL_DIR/('H5C9I_D10P_R5F_B2B_nx144_'+case+'_080.inp')
    local=root/LOCAL_DIR/('H5C9I_D10P_R5G_A_'+case+'_XY_AFFINE_045.inp')
    fulln,fe=parse_inp(full);localn,le=parse_inp(local)
    rows,counts,area,iface=extract(fulln,fe,localn,le)
    summary=dict(stage='R5G-B0 mesh topology ONLY',case=case,
        source_full_input=str(full),source_local_input=str(local),
        full_sha256=sha(full),local_sha256=sha(local),
        full_C3D8I=len(fe['C3D8I']),local_C3D8I=len(le['C3D8I']),
        full_COH3D8=len(fe['COH3D8']),local_COH3D8=len(le['COH3D8']),
        shared_cut_face_count=dict(counts),shared_cut_area_mm2=dict(area),
        unique_cut_face_node_labels=len(iface),
        outward_normals_local={'X_LEFT':[-1,0,0],'X_RIGHT':[1,0,0],'Y_UPPER':[0,1,0]},
        external_elements_identified=True,exterior_force_operator_assembled=False,
        two_way_traction_equilibrium_tested=False,
        caveat='NOT a ROM/NO exterior force model; exact face mapping only')
    print('PREFLIGHT PASS',case,'faces',dict(counts),'areas mm2',dict(area),'face nodes',len(iface))
    if stage=='run':
        dest=root/'results'/TAG; (dest/'csv').mkdir(parents=True,exist_ok=True)
        (dest/'summaries').mkdir(parents=True,exist_ok=True)
        fp=dest/'csv'/('R5G_B0_'+case+'_cut_face_pairs.csv')
        with fp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (dest/'summaries'/('R5G_B0_'+case+'_mesh_audit.json')).write_text(json.dumps(summary,indent=2))
        print('OUTPUT',fp)

def selftest():
    assert cut_name([(3.5,0,0),(3.5,1,0),(3.5,1,1),(3.5,0,1)])=='X_LEFT'
    assert abs(quad_area([(0,0,0),(1,0,0),(1,0,1),(0,0,1)])-1)<1e-12
    print('R5G-B0 SELFTEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--root',default='.');p.add_argument('--case',default='K11',choices=['K11','K12'])
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:run(Path(a.root).resolve(),a.case,a.stage)
