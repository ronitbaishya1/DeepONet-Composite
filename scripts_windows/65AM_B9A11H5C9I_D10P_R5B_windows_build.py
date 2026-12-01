from __future__ import print_function
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

TAG = 'H5C9I_D10P_R5B'
JOB = 'H5C9I_D10P_R5B_FE_LEFT_ORACLE_045'
FULL_JOB = 'H5C9I_D10P_R1_nx144_CENTER_080'
XMIN, XMAX = 3.5, 9.0
CUT_IDS = (1, 2)

def die(s):
    raise RuntimeError(s)

def sections(lines):
    out=[]
    for line in lines:
        s=line.strip()
        if not s or s.startswith('**'):
            continue
        if s.startswith('*'):
            out.append([s, []])
        else:
            if not out:die('Data before first keyword: '+s)
            out[-1][1].append(s)
    return out

def one(blocks,prefix):
    hits=[(k,d) for k,d in blocks if k.upper().startswith(prefix.upper())]
    if len(hits)!=1:die('Expected exactly one '+prefix+', found '+str(len(hits)))
    return hits[0]

def nums(data):
    out=[]
    for s in data:
        out += [int(x.strip()) for x in s.split(',') if x.strip()]
    return out

def fmtset(name,ids,typ='NSET'):
    ids=sorted(set(ids))
    if not ids:die('Empty '+name)
    out=['*'+typ+', '+typ+'='+name]
    out += [', '.join(map(str,ids[k:k+16])) for k in range(0,len(ids),16)]
    return out

def read_data(root):
    src=root/'H5C9I_D10P_R1_MODELS'/(FULL_JOB+'.inp')
    folder=root/'H5C9I_D10P_R5B_SOURCE'
    ma=folder/'R5A_interface_node_map.csv'
    hi=folder/'R5A_interface_U_history.csv'
    for fp in (src,ma,hi):
        if not fp.is_file():die('Missing input '+str(fp))
    blocks=sections(src.read_text(errors='replace').splitlines())
    node_blocks=[(k,d) for k,d in blocks if k.upper()=='*NODE']
    if len(node_blocks)!=4:die('Unexpected node blocks; expected beam and 3 roller reference nodes')
    coords={}
    for s in node_blocks[0][1]:
        a=[x.strip() for x in s.split(',')]
        coords[int(a[0])]=tuple(map(float,a[1:4]))
    if len(coords)!=13050:die('Wrong beam node count')
    left_rp_line=one(blocks,'*NSET, NSET=RP_LEFT')[1]
    left_rp=nums(left_rp_line)
    if len(left_rp)!=1:die('Unexpected left roller RP')
    rp_id=left_rp[0]
    rp_line=[s for k,d in node_blocks[1:] for s in d if int(s.split(',')[0])==rp_id]
    if len(rp_line)!=1:die('Missing roller RP node')
    em={}
    for eltype in ('C3D8I','COH3D8'):
        _,dat=one(blocks,'*ELEMENT, TYPE='+eltype)
        em[eltype]={}
        for s in dat:
            a=nums([s])
            if len(a)!=9:die('Bad '+eltype+' connectivity')
            if all(XMIN-1e-8<=coords[n][0]<=XMAX+1e-8 for n in a[1:]):
                em[eltype][a[0]]=a[1:]
    if len(em['C3D8I'])!=2112 or len(em['COH3D8'])!=132:
        die('Wrong subdomain element counts: '+str([len(em[k]) for k in em]))
    keep_elem=set(em['C3D8I'])|set(em['COH3D8'])
    keep_nodes={n for el in em.values() for conn in el.values() for n in conn}
    if len(keep_nodes)!=34*90:die('Unexpected subdomain node count '+str(len(keep_nodes)))
    cutmap={k:[] for k in CUT_IDS}
    with ma.open(newline='') as f:
        for row in csv.DictReader(f):
            bid=int(row['boundary_id'])
            if bid in cutmap:
                lab=int(row['node_label'])
                if lab not in coords or lab not in keep_nodes:die('Cut node not in submodel')
                if abs(coords[lab][0]-float(row['x_mm']))>1e-7:die('Incorrect cut coordinate')
                if abs(coords[lab][1]-float(row['y_mm']))>1e-7 or abs(coords[lab][2]-float(row['z_mm']))>1e-7:die('Cut node orientation mismatch')
                cutmap[bid].append(lab)
    if any(len(cutmap[b])!=90 or len(set(cutmap[b]))!=90 for b in CUT_IDS):die('Cut node counts incorrect')
    if set(cutmap[1]) & set(cutmap[2]):die('Overlapping cuts')
    if {n for n in keep_nodes if abs(coords[n][0]-XMIN)<1e-8} !=set(cutmap[1]):die('Left cut incomplete')
    if {n for n in keep_nodes if abs(coords[n][0]-XMAX)<1e-8} !=set(cutmap[2]):die('Right cut incomplete')
    times={};hist={}
    with hi.open(newline='') as f:
        for row in csv.DictReader(f):
            b=int(row['boundary_id'])
            if b not in cutmap:continue
            frame=int(row['frame']);t=float(row['time_s']);u=float(row['imposed_displacement_mm'])
            key=(frame,int(row['node_label']))
            if key in hist:die('Duplicate frame/node '+str(key))
            hist[key]=[float(row[k]) for k in ('U1_mm','U2_mm','U3_mm')]
            if frame in times:
                if abs(times[frame][0]-t)>1e-7 or abs(times[frame][1]-u)>1e-7:die('Inconsistent time for frame')
            else:times[frame]=(t,u)
    frames=sorted(f for f,(t,u) in times.items() if u<=0.045+1e-8)
    if not frames or frames[0]!=0 or frames!=list(range(frames[-1]+1)) or len(frames)<20:die('Invalid pre-onset frames')
    if not 0.04<times[frames[-1]][1]<0.045:die('Wrong last displacement')
    if any((f,n) not in hist for f in frames for b in CUT_IDS for n in cutmap[b]):die('Missing displacement record')
    if any(times[frames[i+1]][0]<=times[frames[i]][0] for i in range(len(frames)-1)):die('Times not increasing')
    return blocks,coords,em,keep_nodes,keep_elem,cutmap,hist,times,frames,rp_id,rp_line[0]

def build(root,write):
    blocks,coords,em,keep_nodes,keep_elem,cuts,hist,times,frames,rpid,rpline=read_data(root)
    t_end=times[frames[-1]][0]
    out=['** R5B oracle-driven FEM left support subdomain. NOT a coupled FE-NO solver.',
         '** FE cut: x=3.5..9.0 mm; exact full-FEM boundary traces supplied at both cuts.',
         '** Cohesive upper/lower ply duplicates preserved by distinct original node labels.',
         '** Unvalidated by Abaqus data check until run on Windows.',
         '*HEADING','R5B Oracle FE left subdomain pre-initiation test', '*NODE']
    for nid in sorted(keep_nodes):
        x,y,z=coords[nid];out.append('%d, %.12g, %.12g, %.12g'%(nid,x,y,z))
    out+=['*ELEMENT, TYPE=C3D8I']
    for eid,conn in sorted(em['C3D8I'].items()):out.append(', '.join(map(str,[eid]+conn)))
    out+=['*ELEMENT, TYPE=COH3D8']
    for eid,conn in sorted(em['COH3D8'].items()):out.append(', '.join(map(str,[eid]+conn)))
    for name in ('PLY1','PLY2','PLY_ALL','COH_ALL'):
        present=set(nums(one(blocks,'*ELSET, ELSET='+name)[1])) & keep_elem
        if name=='COH_ALL' and present!=set(em['COH3D8']):die('Cohesive set mismatch')
        out+=fmtset(name,present,'ELSET')
    for material in ('PLY_MAT','COH_MAT'):
        i=next(i for i,(k,d) in enumerate(blocks) if k.upper()=='*MATERIAL, NAME='+material)
        out+=[blocks[i][0]]+blocks[i][1]
        j=i+1
        while j<len(blocks) and not blocks[j][0].upper().startswith(('*MATERIAL','*ORIENTATION','*COHESIVE SECTION','*SOLID SECTION')):
            out+=[blocks[j][0]]+blocks[j][1];j+=1
    for name in ('ORI1','ORI2'):
        k,d=one(blocks,'*ORIENTATION, NAME='+name)
        out+=[k]+d
        k,d=one(blocks,'*SOLID SECTION, ELSET='+('PLY1' if name=='ORI1' else 'PLY2'))
        out+=[k]+d
    k,d=one(blocks,'*COHESIVE SECTION, ELSET=COH_ALL');out+=[k]+d
    bottom=set(nums(one(blocks,'*ELSET, ELSET=D10B_BEAM_BOTTOM')[1])) & set(em['C3D8I'])
    if len(bottom)!=132:die('Bad bottom surface elements')
    out+=fmtset('R5B_BEAM_BOTTOM',bottom,'ELSET')
    out+=['*SURFACE, TYPE=ELEMENT, NAME=BEAM_BOTTOM','R5B_BEAM_BOTTOM, S1',
          '*NODE',rpline,'*NSET, NSET=RP_LEFT',str(rpid)]
    for name in ('*SURFACE, TYPE=CYLINDER, NAME=SURF_LEFT','*RIGID BODY, ANALYTICAL SURFACE=SURF_LEFT',
                 '*SURFACE INTERACTION, NAME=D10D_FRICTIONLESS','*SURFACE BEHAVIOR'):
        k,d=one(blocks,name);out+=[k]+d
    out+=fmtset('R5B_CUT_LEFT',cuts[1]);out+=fmtset('R5B_CUT_RIGHT',cuts[2])
    # One independent reference amplitude per (node, degree-of-freedom): this preserves
    # separate cohesive upper/lower-ply displacement histories at identical coordinates.
    for bid in CUT_IDS:
        for nid in sorted(cuts[bid]):
            for j in range(3):
                name='R5B_N%d_U%d'%(nid,j+1)
                out+=['*AMPLITUDE, NAME='+name+', DEFINITION=TABULAR, TIME=STEP TIME, SMOOTH=0.05']
                pairs=[]
                for f in frames:
                    val=hist[(f,nid)][j]
                    if not math.isfinite(val):die('Nonfinite amplitude')
                    pairs.extend(('%.12g'%times[f][0],'%.12g'%val))
                for k in range(0,len(pairs),8):out.append(', '.join(pairs[k:k+8]))
    out+=['*STEP, NAME=R5B_ORACLE_FE, NLGEOM=YES','*DYNAMIC, EXPLICIT',', %.12g'%t_end,
          '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, MECHANICAL CONSTRAINT=KINEMATIC',
          'SURF_LEFT, BEAM_BOTTOM',
          '*BOUNDARY','RP_LEFT, 1, 6, 0.']
    for bid in CUT_IDS:
        for nid in sorted(cuts[bid]):
            for j in range(1,4):
                out+=['*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=R5B_N%d_U%d'%(nid,j),
                      '%d, %d, %d, 1.'%(nid,j,j)]
    out+=['*OUTPUT, FIELD, NUMBER INTERVAL=51','*NODE OUTPUT','U, RF',
          '*ELEMENT OUTPUT, ELSET=PLY_ALL','S, LE',
          '*ELEMENT OUTPUT, ELSET=COH_ALL','S',
          '*CONTACT OUTPUT','CSTRESS, CDISP',
          '*OUTPUT, HISTORY, TIME INTERVAL=0.0005',
          '*NODE OUTPUT, NSET=RP_LEFT','U2, RF2',
          '*ENERGY OUTPUT','ALLIE, ALLKE, ALLAE, ALLSE, ALLWK, ETOTAL','*END STEP']
    summary={'job':JOB,'stage':'R5B oracle FEM cut solve',
            'x_bounds_mm':[XMIN,XMAX],'number_solid_elements':len(em['C3D8I']),
            'number_cohesive_elements':len(em['COH3D8']),
            'number_beam_nodes':len(keep_nodes),'number_cut_nodes':180,
            'number_amplitude_curves':540,'amplitude_smooth':0.05,'source_frames':len(frames),
            'end_time_s':t_end,'end_imposed_displacement_mm':times[frames[-1]][1],
            'uses_full_fem_oracle':True,'not_an_FE_NO_coupled_prediction':True,
            'source_full_model':FULL_JOB}
    target=root/'H5C9I_D10P_R5B_MODELS'/(JOB+'.inp')
    if not write and target.is_file() and target.read_text()!=('\n'.join(out)+'\n'):
        die('Provided R5B INP differs from source regeneration')
    if write:
        target=root/'H5C9I_D10P_R5B_MODELS'/(JOB+'.inp')
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text('\n'.join(out)+'\n')
        audits=root/'results'/TAG/'summaries';audits.mkdir(parents=True,exist_ok=True)
        (audits/'R5B_build_audit.json').write_text(json.dumps(summary,indent=2))
        print('BUILT',target)
    print('CHECK PASS',json.dumps(summary,sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','build'],required=True)
    p.add_argument('--root',default='.')
    a=p.parse_args();build(Path(a.root).resolve(),a.stage=='build')
if __name__=='__main__':main()
