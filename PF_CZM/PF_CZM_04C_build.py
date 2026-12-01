"""Build K11 decks from the archived healthy deck; no Abaqus required."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np

SOURCE_HASH='7e0816c7398d1f4d5a80a6ae1209789e90618782fcf19a62a84aa066a0931252'
JOBS=[('PF04C_HEALTHY',4,0,1),('PF04C_BASE',4,1,1),('PF04C_S80',4,.8,1),('PF04C_S120',4,1.2,1),('PF04C_SLOW',4,1,2),('PF04C_Z8_HEALTHY',8,0,1),('PF04C_Z8',8,1,1)]
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def replace(s,a,b):
    if s.count(a)!=1: raise ValueError('Expected exactly one '+a[:90])
    return s.replace(a,b)
def block(s,key):
    a=s.index(key+'\n')+len(key)+1; b=s.index('\n*',a);return s[a:b]
def rows(s,key,kind=int): return [[kind(v.strip()) for v in l.split(',') if v.strip()] for l in block(s,key).splitlines()]
def mesh(nz):
    nx=144; ny=8; slab=(nx+1)*(nz+1); arm=slab*(ny+1); ne=nx*nz*ny
    def n(p,j,k,i):return 1+p*arm+j*slab+k*(nx+1)+i
    def face(p,j,k,i):return [n(p,j,k,i),n(p,j,k,i+1),n(p,j,k+1,i+1),n(p,j,k+1,i)]
    nodes={n(p,j,k,i):[i/6,2*p+j/4,8-8*k/nz] for p in range(2) for j in range(ny+1) for k in range(nz+1) for i in range(nx+1)}
    solid={1+p*ne+j*nx*nz+k*nx+i:face(p,j,k,i)+face(p,j+1,k,i) for p in range(2) for j in range(ny) for k in range(nz) for i in range(nx)}
    coh={1+2*ne+k*nx+i:face(0,ny,k,i)+face(1,0,k,i) for k in range(nz) for i in range(nx)}
    sets={'PLY1':list(range(1,ne+1)),'PLY2':list(range(ne+1,2*ne+1)),'PLY_ALL':list(solid),'COH_ALL':list(coh),'D10B_BEAM_BOTTOM':list(range(1,nx*nz+1)),'D10B_BEAM_TOP':list(range(2*ne-nx*nz+1,2*ne+1)),'SUPPORT_A':[n(0,0,k,0) for k in range(nz+1)],'SUPPORT_B':[n(0,0,k,nx) for k in range(nz+1)],'LOAD_NODES':[n(1,ny,k,nx//2) for k in range(nz+1)]}
    return nodes,solid,coh,sets

def setlines(vals): return '\n'.join(', '.join(map(str,vals[i:i+16])) for i in range(0,len(vals),16))
def remesh(s,nz):
    ns,es,cs,sets=mesh(nz)
    # Replace only mesh and set data; keep roller definitions and material cards.
    old=block(s,'*NODE'); s=s.replace('*NODE\n'+old,'*NODE\n'+'\n'.join('%d, %.12g, %.12g, %.12g'%(k,*v) for k,v in ns.items()),1)
    for typ,elems in [('C3D8I',es),('COH3D8',cs)]:
        key='*ELEMENT, TYPE='+typ;s=replace(s,key+'\n'+block(s,key),key+'\n'+'\n'.join(', '.join(map(str,[k]+v)) for k,v in elems.items()))
    for name,vals in sets.items():
        key=('*NSET, NSET=' if name in ('SUPPORT_A','SUPPORT_B','LOAD_NODES') else '*ELSET, ELSET=')+name
        s=replace(s,key+'\n'+block(s,key),key+'\n'+setlines(vals))
    # Preserve the original physical gauge coordinates, not original labels.
    oldnodes=mesh(4)[0]; lookup={tuple(v):k for k,v in ns.items()}
    for old,tail in [(1,', 1, 1, 0.'),(291,', 3, 3, 0.'),(435,', 3, 3, 0.')]:
        s=replace(s,'\n'+str(old)+tail+'\n','\n'+str(lookup[tuple(oldnodes[old])])+tail+'\n')
    # The original roller RP labels would collide with refined beam labels.
    for i,old in enumerate([13147,13244,13341]):
        s=re.sub(r'(?m)^'+str(old)+r'(?=, (?:4, -3, 4\.|12, 7, 4\.|20, -3, 4\.)$|$)',str(len(ns)+100+i),s)
    return s

def verify_source(s):
    n,e,c,sets=mesh(4)
    actual={int(r[0]):r[1:] for r in rows(s,'*NODE',float)}
    assert set(n)==set(actual) and max(np.max(np.abs(np.array(v)-actual[k])) for k,v in n.items())<1e-9
    for typ,expected in [('C3D8I',e),('COH3D8',c)]: assert {r[0]:r[1:] for r in rows(s,'*ELEMENT, TYPE='+typ)}==expected
    for k,v in sets.items():
        key=('*NSET, NSET=' if k in ('SUPPORT_A','SUPPORT_B','LOAD_NODES') else '*ELSET, ELSET=')+k
        assert sum(rows(s,key),[])==v,k

def build(source,out):
    s=Path(source).read_text();assert digest(s)==SOURCE_HASH,'Wrong original healthy deck';verify_source(s)
    out=Path(out);out.mkdir(parents=True,exist_ok=True); plan={'source_sha256':SOURCE_HASH,'K':162150.,'T0_mm':1.,'strengths':[20.,8.,8.],'GIc':.3,'GIIc':.8,'eta':1.6,'damage_cap':.999,'jobs':{},'mesh':{}}
    for nz in (4,8):
        n,e,c,sets=mesh(nz); plan['mesh'][str(nz)]={'nodes':len(n),'solid':len(e),'cohesive':len(c),'coh_connectivity':c,'coh_nodes':{k:n[k] for k in sorted({v for con in c.values() for v in con})},'centers_xz':{k:np.mean([n[v] for v in con],axis=0)[[0,2]].tolist() for k,con in c.items()},'area_mm2':24*8/len(c)}
    for job,nz,scale,rate in JOBS:
        x=s if nz==4 else remesh(s,nz)
        x=replace(x,'H5C9I D10F nx144 linear elastic three point roller contact',job+' | K11 conventional CZM reference')
        if scale:
            x=replace(x,'*COHESIVE SECTION, ELSET=COH_ALL, MATERIAL=COH_MAT, RESPONSE=TRACTION SEPARATION, THICKNESS=SPECIFIED\n1.',f'*DAMAGE INITIATION, CRITERION=QUADS\n{20*scale:.12g}, {8*scale:.12g}, {8*scale:.12g}\n*DAMAGE EVOLUTION, TYPE=ENERGY, SOFTENING=LINEAR, MIXED MODE BEHAVIOR=BK, POWER=1.6, MODE MIX RATIO=ENERGY\n0.3, 0.8, 0.8\n*SECTION CONTROLS, NAME=PF04C_KEEP, ELEMENT DELETION=NO, MAX DEGRADATION=0.999\n*COHESIVE SECTION, ELSET=COH_ALL, MATERIAL=COH_MAT, RESPONSE=TRACTION SEPARATION, THICKNESS=SPECIFIED, CONTROLS=PF04C_KEEP\n1.')
        x=replace(x,'*ELEMENT OUTPUT, ELSET=COH_ALL\nS\n','*ELEMENT OUTPUT, ELSET=COH_ALL\nS, LE'+(', SDEG, DMICRTMAX, STATUS' if scale else '')+'\n')
        x=replace(x,'ALLIE, ALLKE, ALLAE, ALLSE, ALLWK, ALLVD, ALLFD, ALLPW, ALLCW, ALLMW, ETOTAL','ALLIE, ALLKE, ALLAE, ALLSE, ALLWK, ALLVD, ALLFD, ALLPW, ALLCW, ALLMW, ETOTAL, ALLDMD')
        if rate!=1:
            x=replace(x,'0.048, 1.\n0.054, 1.','0.096, 1.\n0.108, 1.');x=replace(x,'*DYNAMIC, EXPLICIT\n, 0.054','*DYNAMIC, EXPLICIT\n, 0.108');x=replace(x,'TIME INTERVAL=0.0001','TIME INTERVAL=0.0002')
        n,e,c,_=mesh(nz)
        assert {r[0]:r[1:] for r in rows(x,'*ELEMENT, TYPE=COH3D8')}==c
        assert {r[0]:r[1:] for r in rows(x,'*ELEMENT, TYPE=C3D8I')}==e
        for name in ('RP_LEFT','RP_LOAD','RP_RIGHT'):
            rp=rows(x,'*NSET, NSET='+name)[0][0];assert rp not in n
        (out/(job+'.inp')).write_text(x)
        plan['jobs'][job]={'nz':nz,'strength_scale':scale,'duration_s':.054*rate,'ramp_s':.048*rate,'sha256':digest(x),'step':'D10P_R1_HEALTHY','rp_load':rows(x,'*NSET, NSET=RP_LOAD')[0][0]}
    (out/'plan.json').write_text(json.dumps(plan,indent=2));print('Verified original structured mesh and generated',len(JOBS),'decks')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();build(a.source,a.out)
