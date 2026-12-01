#!/usr/bin/env python3
"""H5-C9I D1: user-calibrated TWO-ply cohesive FEM benchmark, separate from 65V.
No synthetic scientific results. Initial model: elastic C3D8R plies + COH3D8
interlaminar delamination, idealized three-point line constraints (no rollers).
Only generating an input file; Abaqus validation is required on Windows.
"""
import argparse, json, math, hashlib, sys
from pathlib import Path

NEEDED={
 'geometry': ('length_mm','width_mm','total_thickness_mm','max_midspan_deflection_mm'),
 'ply_engineering_constants_MPa': ('E1','E2','E3','nu12','nu13','nu23','G12','G13','G23'),
 'cohesive': ('Kn_MPa_per_mm','Ks_MPa_per_mm','Kt_MPa_per_mm','Tn_MPa','Ts_MPa','Tt_MPa','GIc_N_per_mm','GIIc_N_per_mm','GIIIc_N_per_mm','BK_eta')
}
JOB='H5C9I_D1_FEM_delamination'

def require(c):
    missing=[]
    for section,keys in NEEDED.items():
        for k in keys:
            v=c.get(section,{}).get(k)
            if v is None or not isinstance(v,(int,float)) or not math.isfinite(v):missing.append(section+'.'+k)
    if missing:raise ValueError('Fill actual physical inputs before generating:\n  '+'\n  '.join(missing))
    g,p,k=c['geometry'],c['ply_engineering_constants_MPa'],c['cohesive']
    for section, keys in [('geometry',NEEDED['geometry']),('cohesive',NEEDED['cohesive'])]:
        for key in keys:
            if c[section][key]<=0:raise ValueError(section+'.'+key+' must be positive')
    for key in ('E1','E2','E3','G12','G13','G23'):
        if p[key]<=0:raise ValueError('Nonpositive elastic constant '+key)
    if max(abs(p[k]) for k in ('nu12','nu13','nu23'))>=0.5:raise ValueError('Check Poisson ratios and stability (requires |nu|<0.5 for this pilot)')
    # Sufficient orthotropic elastic stability check (engineering compliance SPD)
    try:
        import numpy as np
        E1,E2,E3=[p[x] for x in ('E1','E2','E3')]
        nu12,nu13,nu23=[p[x] for x in ('nu12','nu13','nu23')]
        C=np.array([[1/E1,-nu12/E1,-nu13/E1],[-nu12/E1,1/E2,-nu23/E2],[-nu13/E1,-nu23/E2,1/E3]])
        if min(np.linalg.eigvalsh(C))<=0:raise ValueError('Orthotropic compliance is not positive definite')
    except ImportError:
        pass
    if abs(k['GIIc_N_per_mm']-k['GIIIc_N_per_mm'])>1e-8*max(k['GIIc_N_per_mm'],k['GIIIc_N_per_mm']):
        raise ValueError('BK pilot requires GIIc == GIIIc. Use power law for unequal shear toughnesses.')
    for key in ('nx_even','ny','nz_per_ply'):
        if not isinstance(g.get(key),int):raise ValueError('Mesh '+key+' must be integer')
    if g['nx_even']<8 or g['nx_even']%2 or g['ny']<2 or g['nz_per_ply']<1:raise ValueError('Require even nx>=8, ny>=2, nz>=1')
    if len(g.get('ply_angles_deg',[]))!=2:raise ValueError('Two ply orientation angles required')
    for angle in g['ply_angles_deg']:
        if not isinstance(angle,(float,int)) or not math.isfinite(angle):raise ValueError('Invalid orientation angle')
    for key in ('ply_properties_source','cohesive_strengths_source','fracture_energies_source','geometry_layup_source'):
        if not c.get('provenance',{}).get(key,'').strip():raise ValueError('Document material provenance: provenance.'+key)
    return c

def mesh(c):
    g=c['geometry']; nx,ny,nz=g['nx_even'],g['ny'],g['nz_per_ply']; L,W,H=[g[k] for k in ('length_mm','width_mm','total_thickness_mm')]
    dx,dy,dz=L/nx,W/ny,H/(2*nz)
    nodes=[];els1=[];els2=[];coh=[];n=0;e=0; grids=[];surface={};mid=nx//2
    for layer in (0,1):
        dic={}
        for kk in range(nz+1):
            for jj in range(ny+1):
                for ii in range(nx+1):
                    n+=1;dic[(ii,jj,kk)]=n
                    nodes.append((n,ii*dx,jj*dy,(layer*nz+kk)*dz))
        grids.append(dic)
        elist=els1 if layer==0 else els2
        for kk in range(nz):
            for jj in range(ny):
                for ii in range(nx):
                    e+=1
                    ids=[dic[(ii,jj,kk)],dic[(ii+1,jj,kk)],dic[(ii+1,jj+1,kk)],dic[(ii,jj+1,kk)],
                         dic[(ii,jj,kk+1)],dic[(ii+1,jj,kk+1)],dic[(ii+1,jj+1,kk+1)],dic[(ii,jj+1,kk+1)]]
                    elist.append((e,*ids))
                    if layer==1 and ii==mid-2 and jj==ny//2-1 and kk==nz-1:
                        surface['sample_solid_element']=e
                    if layer==0 and ii==mid-2 and jj==ny//2-1 and kk==nz-1:
                        surface['sample_shear_element']=e
    for jj in range(ny):
        for ii in range(nx):
            a,b=grids
            e+=1
            coh.append((e,a[(ii,jj,nz)],a[(ii+1,jj,nz)],a[(ii+1,jj+1,nz)],a[(ii,jj+1,nz)],
                         b[(ii,jj,0)],b[(ii+1,jj,0)],b[(ii+1,jj+1,0)],b[(ii,jj+1,0)]))
    supportA=[grids[0][(0,j,0)] for j in range(ny+1)]
    supportB=[grids[0][(nx,j,0)] for j in range(ny+1)]
    load=[grids[1][(mid,j,nz)] for j in range(ny+1)]
    surface.update(supportA=supportA,supportB=supportB,load=load,first=supportA[0],second=supportB[0],
                   dx=dx,dy=dy,cohesive_element_area_mm2=dx*dy,
                   source='idealized center-line displacement on upper ply; simple bottom line supports, not contact rollers')
    # top-surface center-width deformed beam profile for future animations
    surface['profile_nodes']=[grids[1][(i,ny//2,nz)] for i in range(nx+1)]
    return nodes,els1,els2,coh,surface

def writerow(f,rows):
    for r in rows:f.write(', '.join(str(x) if isinstance(x,int) else ('%.12g'%x) for x in r)+'\n')

def write_elset(f,name,ids):
    f.write('*ELSET, ELSET='+name+'\n')
    for i in range(0,len(ids),16):f.write(', '.join(str(x) for x in ids[i:i+16])+'\n')

def write_nset(f,name,ids):
    f.write('*NSET, NSET='+name+'\n')
    for i in range(0,len(ids),16):f.write(', '.join(str(x) for x in ids[i:i+16])+'\n')

def write_inp(c,dest):
    g=c['geometry'];p=c['ply_engineering_constants_MPa'];k=c['cohesive']; nodes,l1,l2,coh,s=mesh(c)
    out=dest/(JOB+'.inp');m=dest/(JOB+'_manifest.json');
    if out.exists() or m.exists():raise FileExistsError('Protected previous Abaqus input; do not overwrite: '+str(out))
    with out.open('w') as f:
        f.write('*HEADING\nH5C9I D1 two-ply delamination FEM benchmark (NOT full hybrid)\n')
        f.write('** Units: N, mm, MPa. 3-point LINE constraints, NOT physical rollers.\n')
        f.write('** Intralaminar strength/degradation NOT included. Cohesive delamination only.\n')
        f.write('*NODE\n');writerow(f,nodes)
        f.write('*ELEMENT, TYPE=C3D8R\n');writerow(f,l1+l2)
        f.write('*ELEMENT, TYPE=COH3D8\n');writerow(f,coh)
        write_elset(f,'PLY1',[a[0] for a in l1]);write_elset(f,'PLY2',[a[0] for a in l2]);write_elset(f,'PLY_ALL',[a[0] for a in l1+l2]);write_elset(f,'COH_ALL',[a[0] for a in coh]);
        write_nset(f,'SUPPORT_A',s['supportA']);write_nset(f,'SUPPORT_B',s['supportB']);write_nset(f,'LOAD_NODES',s['load'])
        f.write('*MATERIAL, NAME=PLY_MAT\n*ELASTIC, TYPE=ENGINEERING CONSTANTS\n')
        f.write(', '.join('%.10g'%p[key] for key in ('E1','E2','E3','nu12','nu13','nu23','G12','G13'))+'\n')
        f.write('%.10g\n'%p['G23'])
        for i,deg in enumerate(g['ply_angles_deg'],1):
            a=math.radians(deg);u=(math.cos(a),math.sin(a),0);v=(-math.sin(a),math.cos(a),0)
            f.write('*ORIENTATION, NAME=ORI%d, SYSTEM=RECTANGULAR\n'%i)
            f.write(', '.join('%.9f'%x for x in (*u,*v))+'\n')
            f.write('*SOLID SECTION, ELSET=PLY%d, MATERIAL=PLY_MAT, ORIENTATION=ORI%d\n,\n'%(i,i))
        f.write('*MATERIAL, NAME=COH_MAT\n*ELASTIC, TYPE=TRACTION\n')
        f.write(', '.join('%.12g'%k[j] for j in ('Kn_MPa_per_mm','Ks_MPa_per_mm','Kt_MPa_per_mm'))+'\n')
        f.write('*DAMAGE INITIATION, CRITERION=QUADS\n')
        f.write(', '.join('%.12g'%k[j] for j in ('Tn_MPa','Ts_MPa','Tt_MPa'))+'\n')
        f.write('*DAMAGE EVOLUTION, TYPE=ENERGY, MIXED MODE BEHAVIOR=BK, POWER=%.9g, SOFTENING=LINEAR\n'%k['BK_eta'])
        f.write('%.12g, %.12g, %.12g\n'%(k['GIc_N_per_mm'],k['GIIc_N_per_mm'],k['GIIIc_N_per_mm']))
        f.write('*COHESIVE SECTION, ELSET=COH_ALL, MATERIAL=COH_MAT, RESPONSE=TRACTION SEPARATION, THICKNESS=SPECIFIED\n1.\n')
        f.write('*STEP, NAME=BENDING, NLGEOM=YES, INC=2000\n*STATIC\n0.001, 1.0, 1.e-08, 0.02\n')
        f.write('*BOUNDARY\nSUPPORT_A, 3, 3, 0.\nSUPPORT_B, 3, 3, 0.\n')
        # U1/U2 at SUPPORT_A plus U2 at SUPPORT_B remove all in-plane rigid motion (including yaw about Z).
        f.write('%d, 1, 1, 0.\n%d, 2, 2, 0.\n'%(s['first'],s['first']))
        f.write('%d, 2, 2, 0.\n'%s['second'])
        f.write('LOAD_NODES, 3, 3, %.10g\n'%(-g['max_midspan_deflection_mm']))
        f.write('*OUTPUT, FIELD, NUMBER INTERVAL=80\n*NODE OUTPUT\nU, RF\n')
        f.write('*ELEMENT OUTPUT, ELSET=PLY_ALL\nS, LE\n')
        f.write('*ELEMENT OUTPUT, ELSET=COH_ALL\nS, SDEG, DMICRT, STATUS\n')
        f.write('*END STEP\n')
    sha=hashlib.sha256(out.read_bytes()).hexdigest()
    manifest=dict(job=JOB,inp_sha256=sha,sample_solid_element=s['sample_solid_element'],sample_shear_element=s['sample_shear_element'],
                  load_nodes=s['load'],profile_nodes=s['profile_nodes'],cohesive_element_area_mm2=s['cohesive_element_area_mm2'],
                  cohesive_centers=[[coh[j*g['nx_even']+i][0],(i+.5)*s['dx'],(j+.5)*s['dy']]
                                    for j in range(g['ny']) for i in range(g['nx_even'])],
                  length_mm=g['length_mm'],width_mm=g['width_mm'],thickness_mm=g['total_thickness_mm'],
                  n_nodes=len(nodes),n_solid=len(l1+l2),n_cohesive=len(coh),
                  model_scope='elastic C3D8R plies + cohesive delamination only, independent reference, not seven-region hybrid',
                  load_model=s['source'], material_provenance=c['provenance'])
    m.write_text(json.dumps(manifest,indent=2))
    return out,m,manifest

def test():
    # Internal numerical and topology check only. These are NOT real glass/epoxy strengths.
    c=json.loads((Path(__file__).with_name('H5C9I_D1_material_and_geometry.json')).read_text())
    c['geometry'].update(length_mm=30,width_mm=4,total_thickness_mm=3,max_midspan_deflection_mm=0.25)
    c['ply_engineering_constants_MPa'].update(E1=40000,E2=12000,E3=11000,nu12=.25,nu13=.25,nu23=.30,G12=4500,G13=4000,G23=3500)
    c['cohesive'].update(Kn_MPa_per_mm=50000,Ks_MPa_per_mm=30000,Kt_MPa_per_mm=30000,Tn_MPa=20,Ts_MPa=20,Tt_MPa=20,
                        GIc_N_per_mm=.25,GIIc_N_per_mm=.5,GIIIc_N_per_mm=.5,BK_eta=1.5)
    c['provenance']={x:'INTERNAL SELFTEST ONLY' for x in c['provenance']}
    require(c)
    nodes,l1,l2,coh,s=mesh(c)
    assert len(nodes)==2*(24+1)*(4+1)*(2+1)
    assert len(coh)==24*4 and len(l1)==len(l2)==24*4*2
    assert len(set(x[0] for x in nodes))==len(nodes)
    assert not (set(s['load'])&set(s['supportA']+s['supportB']))
    assert s['first'] != s['second']
    assert nodes[s['first']-1][1] != nodes[s['second']-1][1]  # different x support positions
    assert coh[0][1:5]!=coh[0][5:9]
    print('SELFTEST PASS: two disjoint ply node grids, cohesive connectivity, supports/load, admissible constants')

def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['selftest','check','generate'],required=True)
    a.add_argument('--project',default='.');a.add_argument('--config',default='H5C9I_D1_material_and_geometry.json')
    o=a.parse_args();root=Path(o.project).resolve()
    if o.stage=='selftest':test();return
    config=(root/o.config).resolve()
    if not config.is_file():raise FileNotFoundError('Config missing: '+str(config))
    c=json.loads(config.read_text())
    try:require(c)
    except ValueError as e:
        print('NOT READY: material/geometry configuration is incomplete or invalid.\n'+str(e))
        sys.exit(2)
    print('INPUT PASS: material/geometry fields and provenance provided. Validate values independently; COH delamination only.')
    if o.stage=='check':return
    dest=root/'H5C9I_D1_ODB';dest.mkdir(exist_ok=True)
    out,man,meta=write_inp(c,dest)
    print('CREATED:',out,'\nMANIFEST:',man,'\nNODES:',meta['n_nodes'],'SOLID:',meta['n_solid'],'COHESIVE:',meta['n_cohesive'])
    print('NEXT: Copy entire H5C9I_D1_ODB directory to Windows ODBS, run exactly one Abaqus job.')
if __name__=='__main__':main()
