from __future__ import print_function
"""R5G-B1A: independent exterior 3D Abaqus/Explicit DIRICHLET pilot.
No two-way coupling or learned exterior force law is claimed.
Uses original K11/K12 B2B input, B0 face mapping and R5G-A affine U handoff.
"""
import argparse, csv, json, hashlib, math
from pathlib import Path
from collections import defaultdict, Counter

TAG='H5C9I_D10P_R5G_B1A'
SRC='H5C9I_D10P_R5F_B2B_MODELS/H5C9I_D10P_R5F_B2B_nx144_{case}_080.inp'
MAP='results/H5C9I_D10P_R5G_B0/csv/R5G_B0_{case}_cut_face_pairs.csv'
UCSV='results/H5C9I_D10P_R5G_A/handoff/R5G_A_{case}_XY_AFFINE_U.csv'
JOB='H5C9I_D10P_R5G_B1A_{case}_EXTERIOR_DIRICHLET_045_CONTACT_FIXED'
N_SOLID=9216; N_COH=576; N_LOCAL_SOLID=1584; N_LOCAL_COH=132
RIGHT_ROLLER_X=20.
RIGHT_CONTACT_HALF_WIDTH=2.
ORIGINAL_PINS=((1,1,1,0.),(291,3,3,0.),(435,3,3,0.))

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def checksum(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def blocks_from_file(path):
    need(path.is_file(),'Missing input '+str(path))
    blocks=[]; head=None; data=[]
    with path.open(errors='replace') as f:
        for raw in f:
            s=raw.rstrip('\r\n')
            if not s.strip() or s.lstrip().startswith('**'):continue
            if s.lstrip().startswith('*'):
                if head is not None:blocks.append((head,data))
                head=s.strip();data=[]
            else:
                need(head is not None,'Unrecognized line before keyword')
                data.append(s.strip())
    if head is not None:blocks.append((head,data))
    return blocks

def block_for(b, prefix):
    q=[(k,d) for k,d in b if k.upper().startswith(prefix.upper())]
    need(len(q)==1,'Expected exactly one keyword '+prefix+', found '+str(len(q)))
    return q[0]

def rows_int(d):
    a=[]
    for row in d:
        for tok in row.split(','):
            if tok.strip():a.append(int(tok))
    return a

def read_mesh(b):
    ns={}; ss={}; typ=None
    for k,d in b:
        u=k.upper()
        if u.startswith('*NODE'):
            for s in d:
                a=[v.strip() for v in s.split(',') if v.strip()]
                if len(a)>=4:ns[int(a[0])]=tuple(float(v) for v in a[1:4])
        elif u.startswith('*ELEMENT,') and 'TYPE=' in u:
            if 'TYPE=C3D8I' in u:typ='C3D8I'
            elif 'TYPE=COH3D8' in u:typ='COH3D8'
            else:continue
            elems=ss.setdefault(typ,{})
            for s in d:
                a=[v.strip() for v in s.split(',') if v.strip()]
                need(len(a)==9,'Unexpected 8-node element record: '+s[:90])
                idx=int(a[0]);need(idx not in elems,'Duplicate element')
                elems[idx]=tuple(int(v) for v in a[1:])
    need(len(ss.get('C3D8I',{}))==N_SOLID,'Unexpected full solid element count')
    need(len(ss.get('COH3D8',{}))==N_COH,'Unexpected full cohesive element count')
    return ns,ss

def is_local_element(conn, coords):
    return all((3.5-1e-7)<=coords[n][0]<=(9+1e-7) and coords[n][1]<=3.+1e-7 for n in conn)

def fmtset(name,ids,kind='ELSET'):
    need(ids,'Empty set '+name)
    lines=['*%s, %s=%s'%(kind,kind,name)]
    a=sorted(set(ids))
    for i in range(0,len(a),16):lines.append(', '.join(str(x) for x in a[i:i+16]))
    return lines

def check_contact_patch(name, faces, blocked_nodes):
    need(faces,'Empty contact patch '+name)
    edge_faces=defaultdict(list)
    nodes=set()
    for elem,face in faces.items():
        nodes.update(face)
        for a,b in zip(face,face[1:]+face[:1]):
            edge_faces[tuple(sorted((a,b)))].append(elem)
    overlap=nodes & blocked_nodes
    need(not overlap,name+' overlaps prescribed beam nodes '+str(sorted(overlap)))
    neighbors=defaultdict(set)
    for incident in edge_faces.values():
        need(len(incident)<=2,name+' contains a nonmanifold edge')
        if len(incident)==2:
            a,b=incident
            neighbors[a].add(b)
            neighbors[b].add(a)
    pending=[next(iter(faces))]
    reached=set(pending)
    while pending:
        new=neighbors[pending.pop()]-reached
        reached.update(new)
        pending.extend(new)
    need(len(reached)==len(faces),name+' is disconnected across facet edges')
    return len(nodes)

def read_handoff(path,coords):
    need(path.is_file(),'Missing handoff '+str(path))
    vals={};frames=defaultdict(set);times={};all_nodes=set();labels={}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            n=int(r['node_label']);fr=int(r['frame']);tt=float(r['time_s'])
            need(n in coords,'Unknown handoff node '+str(n))
            xyz=(float(r['x_mm']),float(r['y_mm']),float(r['z_mm']))
            need(max(abs(x-y) for x,y in zip(coords[n],xyz))<1e-6,'Handoff coordinate changed: '+str(n))
            if fr in times:need(abs(times[fr]-tt)<2e-8,'Inconsistent frame time')
            times[fr]=tt
            u=tuple(float(r[f'U{i}_mm']) for i in range(1,4))
            need(all(math.isfinite(x) for x in u),'Nonfinite U')
            need((fr,n) not in vals,'Duplicate handoff row')
            vals[(fr,n)]=u;frames[fr].add(n);all_nodes.add(n)
    need(len(all_nodes)==300,'Expected exactly 300 unique cut nodes')
    need(sorted(frames)==list(range(len(frames))),'Non-contiguous frame indices')
    need(len(frames)>=40,'Too few time frames')
    for fr,nn in frames.items():need(nn==all_nodes,'Missing cut displacements at frame '+str(fr))
    tt=[times[k] for k in sorted(times)]
    need(abs(tt[0])<1e-9 and all(tt[i]>tt[i-1] for i in range(1,len(tt))),'Invalid time range')
    need(.024<tt[-1]<.027,'Unexpected load horizon')
    return all_nodes,sorted(frames),times,vals

def read_pair(path):
    need(path.is_file(),'Missing B0 cut-pair map '+str(path))
    rows=list(csv.DictReader(path.open(newline='')))
    cnt=Counter(r['cut'] for r in rows);areas=defaultdict(float);nodes=set()
    need(dict(cnt)=={'X_LEFT':48,'X_RIGHT':48,'Y_UPPER':132},'Cut face counts incorrect: '+str(dict(cnt)))
    for r in rows:
        areas[r['cut']]+=float(r['area_mm2']);nodes.update(int(r['node_'+str(i)]) for i in range(1,5))
        need(int(r['local_solid_element'])!=int(r['exterior_solid_element']),'Same element on both sides')
    for name,area in [('X_LEFT',24),('X_RIGHT',24),('Y_UPPER',44)]:
        need(abs(areas[name]-area)<1e-4,'Area mismatch at '+name)
    return rows,dict(cnt),dict(areas),nodes

def make(root,case,stage):
    src=root/SRC.format(case=case); pairfile=root/MAP.format(case=case);handoff=root/UCSV.format(case=case)
    b=blocks_from_file(src);coords,all_el=read_mesh(b)
    local={t:{e:c for e,c in els.items() if is_local_element(c,coords)} for t,els in all_el.items()}
    need(len(local['C3D8I'])==N_LOCAL_SOLID and len(local['COH3D8'])==N_LOCAL_COH,'Geometry selection does not match R5G-A FEM')
    exterior={t:{e:c for e,c in els.items() if e not in local[t]} for t,els in all_el.items()}
    need(len(exterior['C3D8I'])==7632 and len(exterior['COH3D8'])==444,'Exterior count mismatch')
    keep=set(n for d in exterior.values() for conn in d.values() for n in conn)
    interface,frames,times,u=read_handoff(handoff,coords)
    faces,counts,areas,facenodes=read_pair(pairfile)
    need(interface.issubset(keep),'Handoff node missing in exterior mesh')
    need(facenodes.issubset(interface),'B0 face node absent from handoff')
    for r in faces:
        l=int(r['local_solid_element']);e=int(r['exterior_solid_element'])
        need(l in local['C3D8I'] and e in exterior['C3D8I'],'B0 local/exterior element mismatch')
        n=set(int(r['node_'+str(i)]) for i in range(1,5))
        need(n.issubset(all_el['C3D8I'][l]) and n.issubset(all_el['C3D8I'][e]),'Invalid paired face')
    # All cut nodes must belong to both subdomain DOF spaces (including duplicated cohesive interfaces).
    local_nodes=set(n for d in local.values() for conn in d.values() for n in conn)
    need(interface.issubset(local_nodes),'Handoff node missing from local mesh')
    need(len(interface)==len(keep & local_nodes),'Unexpected shared nodes between local and exterior meshes')
    # source input: only one flat part, explicit nodes/elements and material blocks
    out=['*HEADING','R5G-B1A: exterior DIRICHLET probe; NOT a coupled FE-NO solver']
    beam=sorted(keep)
    # RP_LOAD,RP_RIGHT are defined separately below from original full input
    out.append('*NODE')
    for n in beam:out.append('%d, %.12g, %.12g, %.12g'%((n,)+coords[n]))
    for typ in ('C3D8I','COH3D8'):
        out.append('*ELEMENT, TYPE='+typ)
        for e,conn in sorted(exterior[typ].items()):
            out.append(str(e)+', '+', '.join(str(v) for v in conn))
    ext_ids=set(exterior['C3D8I'])|set(exterior['COH3D8'])
    for name in ('PLY1','PLY2','PLY_ALL','COH_ALL'):
        k,d=block_for(b,'*ELSET, ELSET='+name)
        members=set(rows_int(d)) & ext_ids
        need(members,'No members in '+name)
        if name=='COH_ALL':need(members==set(exterior['COH3D8']),'Bad cohesive set')
        if name=='PLY_ALL':need(members==set(exterior['C3D8I']),'Bad solid set')
        out+=fmtset(name,members)
    # exact copied material / orientation / sections from the full K11/K12 input
    i1=next(i for i,(k,d) in enumerate(b) if k.upper()=='*MATERIAL, NAME=PLY_MAT')
    i2=next(i for i,(k,d) in enumerate(b) if k.upper().startswith('*ELSET, ELSET=D10B_BEAM_BOTTOM'))
    need(i2>i1,'Could not isolate original constitutive definitions')
    for k,d in b[i1:i2]:out+=[k]+d
    bottom=set(rows_int(block_for(b,'*ELSET, ELSET=D10B_BEAM_BOTTOM')[1])) & set(exterior['C3D8I'])
    top=set(rows_int(block_for(b,'*ELSET, ELSET=D10B_BEAM_TOP')[1])) & set(exterior['C3D8I'])
    need(len(bottom)==444 and len(top)==576,'Unexpected retained contact surfaces: bottom %d top %d'%(len(bottom),len(top)))
    # Keep the full-width patch around the fixed right roller.
    # Its finite arc spans x=19.25 to 20.75 mm in the K11/K12 fixtures.
    x_min=RIGHT_ROLLER_X-RIGHT_CONTACT_HALF_WIDTH
    x_max=RIGHT_ROLLER_X+RIGHT_CONTACT_HALF_WIDTH
    right_faces={}
    for e in sorted(bottom):
        face=exterior['C3D8I'][e][:4]  # Abaqus brick face S1
        if all(x_min-1e-7<=coords[n][0]<=x_max+1e-7 for n in face):
            right_faces[e]=face
    need(len(right_faces)==96,'Unexpected right roller patch size for the K11/K12 mesh')
    top_faces={e:exterior['C3D8I'][e][4:] for e in sorted(top)}  # Abaqus brick face S2
    blocked_nodes=interface | {n for n,_,_,_ in ORIGINAL_PINS}
    right_nodes=check_contact_patch('BEAM_BOTTOM_RIGHT',right_faces,blocked_nodes)
    top_nodes=check_contact_patch('BEAM_TOP',top_faces,blocked_nodes)
    out+=fmtset('R5GB1_BEAM_BOTTOM_RIGHT',right_faces)
    out+=fmtset('R5GB1_BEAM_TOP',top)
    out+=['*SURFACE, TYPE=ELEMENT, NAME=BEAM_BOTTOM_RIGHT','R5GB1_BEAM_BOTTOM_RIGHT, S1',
          '*SURFACE, TYPE=ELEMENT, NAME=BEAM_TOP','R5GB1_BEAM_TOP, S2']
    for which in ('LOAD','RIGHT'):
        rp=block_for(b,'*NSET, NSET=RP_'+which)
        ids=rows_int(rp[1]);need(len(ids)==1,'RP must contain one node')
        n=ids[0];need(n not in keep,'RP clashes with exterior mesh node')
        need(n in coords,'RP not in original input')
        if which=='RIGHT':
            need(abs(coords[n][0]-RIGHT_ROLLER_X)<1e-7,
                 'Right roller position differs from the K11/K12 fixture')
        out+=['*NODE','%d, %.12g, %.12g, %.12g'%((n,)+coords[n]),'*NSET, NSET=RP_'+which,str(n)]
        for prefix in ('*SURFACE, TYPE=CYLINDER, NAME=SURF_'+which,
                       '*RIGID BODY, ANALYTICAL SURFACE=SURF_'+which):
            k,d=block_for(b,prefix);out+=[k]+d
    for prefix in ('*SURFACE INTERACTION, NAME=D10D_FRICTIONLESS','*SURFACE BEHAVIOR'):
        k,d=block_for(b,prefix);out+=[k]+d
    out+=fmtset('R5GB1_INTERFACE_ALL',interface,'NSET')
    # Node sets for plots only; corner nodes may belong to multiple geometric cuts but get one BC.
    cuts={'X_LEFT':set(),'X_RIGHT':set(),'Y_UPPER':set()}
    for n in interface:
        x,y,z=coords[n]
        if abs(x-3.5)<1e-6:cuts['X_LEFT'].add(n)
        if abs(x-9.)<1e-6:cuts['X_RIGHT'].add(n)
        if abs(y-3.)<1e-6:cuts['Y_UPPER'].add(n)
    for cut,nodes in cuts.items():out+=fmtset('R5GB1_'+cut,nodes,'NSET')
    # Keep full model loading schedule; use 0.048/0.054 ramp with truncated step and load -0.08.
    amp=block_for(b,'*AMPLITUDE, NAME=D10L_RAMP');out +=[amp[0]]+amp[1]
    for n in sorted(interface):
        for j in (0,1,2):
            name='R5GB1_N%d_U%d'%(n,j+1)
            out.append('*AMPLITUDE, NAME='+name+', DEFINITION=TABULAR, TIME=STEP TIME, SMOOTH=0.05')
            cells=[]
            for fr in frames:cells += ['%.12g'%times[fr], '%.12g'%u[(fr,n)][j]]
            for k in range(0,len(cells),8):out.append(', '.join(cells[k:k+8]))
    end=times[frames[-1]]
    out+=['*STEP, NAME=R5GB1_EXTERIOR_045, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %.12g'%end,
          '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, MECHANICAL CONSTRAINT=KINEMATIC',
          'SURF_LOAD, BEAM_TOP','SURF_RIGHT, BEAM_BOTTOM_RIGHT',
          '*BOUNDARY','RP_RIGHT, 1, 6, 0.','RP_LOAD, 1, 1, 0.','RP_LOAD, 3, 6, 0.']
    # Mechanical pin constraints from full model retained if nodes exist in exterior.
    # These prevent rigid modes, but are explicitly audited to avoid silently adding/removing constraints.
    for n,i,j,val in ORIGINAL_PINS:
        need(n in keep,'Full model gauge node missing from exterior '+str(n))
        out.append('%d, %d, %d, %.12g'%(n,i,j,val))
    out+=['*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=D10L_RAMP', 'RP_LOAD, 2, 2, -0.08']
    for n in sorted(interface):
        for j in (1,2,3):
            out+=['*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=R5GB1_N%d_U%d'%(n,j),
                  '%d, %d, %d, 1.'%(n,j,j)]
    out+=['*OUTPUT, FIELD, NUMBER INTERVAL=51', '*NODE OUTPUT','U, RF',
          '*ELEMENT OUTPUT, ELSET=PLY_ALL','S, LE',
          '*ELEMENT OUTPUT, ELSET=COH_ALL','S',
          '*CONTACT OUTPUT','CSTRESS, CDISP',
          '*OUTPUT, HISTORY, TIME INTERVAL=0.0005',
          '*NODE OUTPUT, NSET=RP_LOAD','U2, RF2',
          '*NODE OUTPUT, NSET=RP_RIGHT','RF2',
          '*ENERGY OUTPUT','ALLIE, ALLKE, ALLAE, ALLSE, ALLWK, ETOTAL','*END STEP']
    model=root/('H5C9I_D10P_R5G_B1A_MODELS')/(JOB.format(case=case)+'.inp')
    audit={'stage':'R5G-B1A EXTERIOR PAIRED DIRICHLET PROBE ONLY', 'case':case,
           'full_input_sha256':checksum(src),'B0_face_map_sha256':checksum(pairfile),
           'R5G_A_handoff_sha256':checksum(handoff),
           'full_solids':N_SOLID,'local_solids':N_LOCAL_SOLID,'exterior_solids':len(exterior['C3D8I']),
           'full_cohesives':N_COH,'local_cohesives':N_LOCAL_COH,'exterior_cohesives':len(exterior['COH3D8']),
           'exterior_beam_node_labels':len(keep),'shared_interface_node_labels':len(interface),
           'amplitudes':len(interface)*3,'frames':len(frames),'end_time_s':end,
           'contact_pairs_retained':['SURF_LOAD-BEAM_TOP','SURF_RIGHT-BEAM_BOTTOM_RIGHT'],
           'contact_pair_excluded':'SURF_LEFT-BEAM_BOTTOM (left roller belongs to local FEM)',
           'contact_sets_elements':{'bottom_right':len(right_faces),'top':len(top)},
           'contact_sets_nodes':{'bottom_right':right_nodes,'top':top_nodes},
           'right_contact_patch_x_mm':[x_min,x_max],
           'contact_patch_prescribed_beam_nodes':0,
           'shared_solid_faces':counts,'cut_area_mm2':areas,
           'interface_outward_normals_exterior':{'X_LEFT':[1,0,0],'X_RIGHT':[-1,0,0],'Y_UPPER':[0,-1,0]},
           'same_prescribed_U_both_sides':True,'two_way_equilibrium_demonstrated':False,
           'caveat':'Exterior is an independent FEM complement; not a ROM or neural operator'}
    value='\n'.join(out)+'\n'
    if stage=='build':
        model.parent.mkdir(parents=True,exist_ok=True)
        if model.exists():need(model.read_text()==value,'Existing exterior model differs; refusing overwrite')
        else:model.write_text(value)
        target=root/'results'/TAG/'summaries';target.mkdir(parents=True,exist_ok=True)
        (target/('R5G_B1A_'+case+'_contact_fixed_build.json')).write_text(json.dumps(audit,indent=2))
        print('BUILT',model)
    if stage=='verify':
        need(model.is_file(),'Exterior model missing; run build first')
        need(model.read_text()==value,'Exterior deck differs from deterministic reconstruction')
    print('R5G-B1A '+stage.upper()+' PASS',json.dumps({k:audit[k] for k in ('case','exterior_solids','exterior_cohesives','exterior_beam_node_labels','shared_interface_node_labels','amplitudes','frames','end_time_s','contact_sets_elements')},sort_keys=True))
    if stage=='build':print('IMPORTANT: Abaqus data check must pass before a solver run. No force equilibrium claim.')
    return audit

def selftest():
    assert is_local_element((1,2),{1:(3.5,0,0),2:(9,3,0)})
    assert not is_local_element((1,2),{1:(3.5,0,0),2:(9,4,0)})
    assert fmtset('X',{3,1,2})==['*ELSET, ELSET=X','1, 2, 3']
    faces={1:(1,2,3,4),2:(2,5,6,3)}
    assert check_contact_patch('test patch',faces,set())==6
    for invalid,blocked,message in (
        ({1:(1,2,3,4),2:(3,5,6,7)},set(),'disconnected'),
        (faces,{5},'overlaps prescribed'),
    ):
        try:
            check_contact_patch('test patch',invalid,blocked)
        except RuntimeError as exc:
            assert message in str(exc)
        else:
            raise AssertionError('Expected contact patch validation to fail: '+message)
    print('R5G-B1A SELFTEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','build','verify'))
    p.add_argument('--root',default='.');p.add_argument('--case',default='K11',choices=('K11','K12'))
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:make(Path(a.root).resolve(),a.case,a.stage)
