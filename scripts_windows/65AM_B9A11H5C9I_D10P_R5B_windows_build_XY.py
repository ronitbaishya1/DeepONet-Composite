from __future__ import print_function
import argparse,csv,json,math,hashlib,importlib,sys
from pathlib import Path

TAG='H5C9I_D10P_R5B'
JOB='H5C9I_D10P_R5B_FE_LEFT_XY_ORACLE_045'
YMAX=3.0
XMIN=3.5
XMAX=9.0

def die(s):raise RuntimeError(s)

def source(root):
    scripts=root/'scripts'
    if str(scripts) not in sys.path:sys.path.insert(0,str(scripts))
    original=importlib.import_module('65AM_B9A11H5C9I_D10P_R5B_windows_build')
    return original

def y_data(root,expected_nodes,frames,times,xhist):
    path=root/'H5C9I_D10P_R5B_SOURCE'/'R5B_Y3_U_history.csv'
    if not path.is_file():die('Missing Y=3 oracle trace. Run windows_extract_Y3 --stage extract first: '+str(path))
    h={};got={f:set() for f in frames}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            frame=int(row['frame']);nid=int(row['node_label'])
            if frame not in got:continue
            if nid not in expected_nodes:die('Unexpected Y-cut node %d'%nid)
            if abs(float(row['time_s'])-times[frame][0])>1e-8:die('Y and X trace times differ at frame '+str(frame))
            if abs(float(row['imposed_displacement_mm'])-times[frame][1])>1e-8:
                die('Y and X imposed displacement differs')
            key=(frame,nid)
            value=tuple(float(row[k]) for k in ('U1_mm','U2_mm','U3_mm'))
            if not all(math.isfinite(v) for v in value):die('Nonfinite Y displacements')
            if key in h:die('Duplicate Y record: '+str(key))
            h[key]=value;got[frame].add(nid)
            if key in xhist and any(abs(value[j]-xhist[key][j])>5e-9 for j in range(3)):
                die('X/Y corner disagreement at '+str(key))
    for frame in frames:
        if got[frame]!=expected_nodes:die('Missing Y-cut nodes at frame '+str(frame))
    return h,path

def build(root,write):
    old=source(root)
    blocks,coords,ems,oldnodes,oldelems,xcuts,xhist,times,frames,rpid,rpline=old.read_data(root)
    elems={name:{eid:conn for eid,conn in all_el.items()
         if all(coords[n][1]<=YMAX+1e-8 for n in conn)} for name,all_el in ems.items()}
    if len(elems['C3D8I'])!=1584 or len(elems['COH3D8'])!=132:
        die('Unexpected X-Y mesh: '+str({k:len(v) for k,v in elems.items()}))
    keep_nodes=set(n for group in elems.values() for conn in group.values() for n in conn)
    if len(keep_nodes)!=2380:die('Expected 2380 beam nodes; got '+str(len(keep_nodes)))
    xcuts={b:set(xcuts[b]) & keep_nodes for b in (1,2)}
    if any(len(v)!=70 for v in xcuts.values()):die('Expected 70 nodes on each X-cut')
    ycut=set(n for n in keep_nodes if abs(coords[n][1]-YMAX)<1e-8)
    if len(ycut)!=170:die('Expected 170 nodes on Y=3 cut')
    if len(ycut & xcuts[1])!=5 or len(ycut & xcuts[2])!=5:die('XY corners inconsistent')
    allcut=xcuts[1] | xcuts[2] | ycut
    if len(allcut)!=300:die('Expected 300 unique prescribed boundary nodes')
    hy,hy_path=y_data(root,ycut,frames,times,xhist)
    def amp(f,n,j):
        if (f,n) in xhist:return float(xhist[(f,n)][j])
        return float(hy[(f,n)][j])
    for f in frames:
        for n in allcut:
            if not all(math.isfinite(amp(f,n,j)) for j in range(3)):die('Missing U amplitudes')
    end_time=times[frames[-1]][0]
    out=['** R5B REVISED: X-Y oracle-driven left support subdomain; not coupled FE-NO.',
         '** Geometry X=3.5..9 mm, Y=0..3 mm, Z=0..8 mm.',
         '** Cut planes X=3.5, X=9 (partial height); Y=3 (upper ply).',
         '** Retains original node labels and distinct cohesive upper/lower node DOFs.',
         '** WARNING: prescribed oracle boundary data is not available to a deployed FE-NO.',
         '*HEADING','R5B revised XY oracle FEM left subdomain','*NODE']
    for nid in sorted(keep_nodes):
        x,y,z=coords[nid];out.append('%d, %.12g, %.12g, %.12g'%(nid,x,y,z))
    for typ in ('C3D8I','COH3D8'):
        out.append('*ELEMENT, TYPE='+typ)
        for eid,conn in sorted(elems[typ].items()):out.append(', '.join(map(str,[eid]+conn)))
    keep_elem=set(elems['C3D8I'])|set(elems['COH3D8'])
    for name in ('PLY1','PLY2','PLY_ALL','COH_ALL'):
        present=set(old.nums(old.one(blocks,'*ELSET, ELSET='+name)[1])) & keep_elem
        if name=='COH_ALL' and present!=set(elems['COH3D8']):die('Cohesive ELSET mismatch')
        out+=old.fmtset(name,present,'ELSET')
    for material in ('PLY_MAT','COH_MAT'):
        i=next(i for i,(k,d) in enumerate(blocks) if k.upper()=='*MATERIAL, NAME='+material)
        out += [blocks[i][0]]+blocks[i][1]
        j=i+1
        while j<len(blocks) and not blocks[j][0].upper().startswith(('*MATERIAL','*ORIENTATION','*COHESIVE SECTION','*SOLID SECTION')):
            out += [blocks[j][0]]+blocks[j][1];j+=1
    for name in ('ORI1','ORI2'):
        k,d=old.one(blocks,'*ORIENTATION, NAME='+name);out +=[k]+d
        k,d=old.one(blocks,'*SOLID SECTION, ELSET='+('PLY1' if name=='ORI1' else 'PLY2'))
        out += [k]+d
    k,d=old.one(blocks,'*COHESIVE SECTION, ELSET=COH_ALL');out +=[k]+d
    bottom=set(old.nums(old.one(blocks,'*ELSET, ELSET=D10B_BEAM_BOTTOM')[1])) & set(elems['C3D8I'])
    if len(bottom)!=132:die('Bottom contact face count incorrect')
    out+=old.fmtset('R5B_XY_BEAM_BOTTOM',bottom,'ELSET')
    out+=['*SURFACE, TYPE=ELEMENT, NAME=BEAM_BOTTOM','R5B_XY_BEAM_BOTTOM, S1',
          '*NODE',rpline,'*NSET, NSET=RP_LEFT',str(rpid)]
    for name in ('*SURFACE, TYPE=CYLINDER, NAME=SURF_LEFT',
                 '*RIGID BODY, ANALYTICAL SURFACE=SURF_LEFT',
                 '*SURFACE INTERACTION, NAME=D10D_FRICTIONLESS','*SURFACE BEHAVIOR'):
        k,d=old.one(blocks,name);out +=[k]+d
    out+=old.fmtset('R5B_XY_XLEFT',xcuts[1])
    out+=old.fmtset('R5B_XY_XRIGHT',xcuts[2])
    out+=old.fmtset('R5B_XY_YTOP',ycut)
    # Corner nodes are included only ONCE. Otherwise Abaqus would have conflicting BCs.
    for nid in sorted(allcut):
        for j in range(3):
            an='R5BXY_N%d_U%d'%(nid,j+1)
            out+=['*AMPLITUDE, NAME='+an+', DEFINITION=TABULAR, TIME=STEP TIME, SMOOTH=0.05']
            row=[]
            for f in frames:
                row.extend(('%.12g'%times[f][0],'%.12g'%amp(f,nid,j)))
            for k in range(0,len(row),8):out.append(', '.join(row[k:k+8]))
    out+=['*STEP, NAME=R5B_XY_ORACLE_FE, NLGEOM=YES',
          '*DYNAMIC, EXPLICIT',', %.12g'%end_time,
          '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, MECHANICAL CONSTRAINT=KINEMATIC',
          'SURF_LEFT, BEAM_BOTTOM','*BOUNDARY','RP_LEFT, 1, 6, 0.']
    for nid in sorted(allcut):
        for j in (1,2,3):
            out+=['*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=R5BXY_N%d_U%d'%(nid,j),
                  '%d, %d, %d, 1.'%(nid,j,j)]
    out+=['*OUTPUT, FIELD, NUMBER INTERVAL=51','*NODE OUTPUT','U, RF',
          '*ELEMENT OUTPUT, ELSET=PLY_ALL','S, LE',
          '*ELEMENT OUTPUT, ELSET=COH_ALL','S',
          '*CONTACT OUTPUT','CSTRESS, CDISP',
          '*OUTPUT, HISTORY, TIME INTERVAL=0.0005',
          '*NODE OUTPUT, NSET=RP_LEFT','U2, RF2',
          '*ENERGY OUTPUT','ALLIE, ALLKE, ALLAE, ALLSE, ALLWK, ETOTAL','*END STEP']
    model=root/'H5C9I_D10P_R5B_MODELS'/(JOB+'.inp')
    value='\n'.join(out)+'\n'
    audit={'job':JOB,'x_bounds_mm':[XMIN,XMAX],'y_bounds_mm':[0.,YMAX],
           'z_bounds_mm':[0.,8.], 'solid_elements':len(elems['C3D8I']),
           'cohesive_elements':len(elems['COH3D8']), 'beam_nodes':len(keep_nodes),
           'x_left_cut_nodes':len(xcuts[1]),'x_right_cut_nodes':len(xcuts[2]),
           'y_top_cut_nodes':len(ycut),'cut_corner_nodes':10,
           'unique_prescribed_nodes':len(allcut), 'amplitudes':len(allcut)*3,
           'frames':len(frames),'end_time_s':end_time,
           'end_imposed_displacement_mm':times[frames[-1]][1],
           'source_y_trace_sha256':hashlib.sha256(hy_path.read_bytes()).hexdigest(),
           'original_full_job':'H5C9I_D10P_R1_nx144_CENTER_080',
           'scope':'oracle-driven subdomain check only, not coupled FE-NO prediction',
           'geometry_note':'Y=3 cut retains original cohesive interface and bottom support roller'}
    if write:
        model.parent.mkdir(parents=True,exist_ok=True);model.write_text(value)
        target=root/'results'/TAG/'summaries'/'R5B_XY_build_audit.json'
        target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(audit,indent=2))
        print('BUILT',model)
    else:
        if not model.is_file():die('Model not generated yet. Run --stage build first')
        if model.read_text()!=value:die('Model differs from source regeneration')
    print('R5B XY CHECK PASS:',json.dumps(audit,sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('build','selftest'),required=True)
    p.add_argument('--root',default='.')
    a=p.parse_args();build(Path(a.root).resolve(),a.stage=='build')
if __name__=='__main__':main()
