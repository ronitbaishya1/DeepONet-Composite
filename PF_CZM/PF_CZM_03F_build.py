#!/usr/bin/env python3
"""Generate Abaqus/Standard decks and matched Python NC reference. N, mm, MPa."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
import PF_CZM_03E2_mixed_bending as M
H=M.H; B=M.B

def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False))
def f(x): return format(float(x),'.15g')
def line(*x):return ', '.join(str(i) for i in x)
def nset(name,ids):return ['*Nset, nset='+name]+[line(*ids[i:i+16]) for i in range(0,len(ids),16)]
def material(damage):
    a=['*Material, name=BOND','*Elastic, type=TRACTION','24000., 18000., 18000.']
    if damage:a+=['*Damage Initiation, criterion=QUADS','40., 60., 60.','*Damage Evolution, type=ENERGY, softening=LINEAR, mixed mode behavior=BK, power=1.6, mode mix ratio=ENERGY','0.3, 0.8, 0.8']
    return a

def section(damage):
    return ['*Cohesive Section, elset=COH, material=BOND, response=TRACTION SEPARATION, thickness=SPECIFIED'+(', controls=COHCTRL' if damage else ''),'1., 1.']+(['*Section Controls, name=COHCTRL, element deletion=NO'] if damage else [])

def steps(vertices,counts,bc,damage):
    out=[]
    for j,(v,count) in enumerate(zip(vertices,counts),1):
        dt=f(1/count);out += ['*Step, name=SEG%d, nlgeom=NO, inc=20000, unsymm=YES'%j,'*Static',line(dt,1.,1e-10,dt),'*Boundary']+bc(v)
        out+=['*Output, field, frequency=1','*Node Output, nset=EXPORT','U, RF','*Element Output, elset=COH','S, E'+(', SDEG, QUADSCRT' if damage else ''),'*End Step']
    return out

def single(name,vertices,counts):
    out=['*Heading',name,'*Node','1,0.,0.','2,1.,0.','3,1.,0.','4,0.,0.','*Element, type=COH2D4, elset=COH','1,1,2,3,4']+nset('EXPORT',[1,2,3,4])+nset('TOP',[3,4])+nset('BOTTOM',[1,2])+section(True)+material(True)+['*Boundary','BOTTOM, 1, 2, 0.']
    out+=steps(vertices,counts,lambda v:[line('TOP',1,1,f(v[1])),line('TOP',2,2,f(v[0]))],True)
    return out,dict(kind='single',damage=True,vertices=vertices,counts=counts,upper=[4,3],lower=[1,2],x=[0.,1.],coh=[1],actuators=[[3,2,1],[3,1,1]],top=[3,4])

def structure(name,m,V,fix,vertices,counts,damage):
    xy=m['xy'];N=len(xy);ids=m['ids'];x=m['axes'][0];ia=int(np.argmin(abs(x-4)));cells=m['cells'];assert m['nr']==4*N
    a=['*Heading',name,'*Node']
    for off,sign in [(0,1),(N,-1)]:a.extend(line(i+1+off,f(X),f(sign*Y)) for i,(X,Y) in enumerate(xy))
    # Each precrack Gauss point gets one auxiliary DOF, constrained to its actual normal jump.
    # A compression-only SPRING1 reproduces the original integrated penalty exactly.
    c=m['Bc'].tocsr();dummy=2*N+1+np.arange(c.shape[0]);assert len(dummy)==2*ia
    for i,node in enumerate(dummy):
        j=i//2; a.append(line(int(node),f(x[j]+(x[j+1]-x[j])*(B.b.G[i%2]+1)/2),0.))
    a+=['*Element, type=CPS4, elset=ARMS'];e=1
    for cell in cells:a.append(line(e,*(cell+1)));e+=1
    for cell in cells:a.append(line(e,*(cell[[3,2,1,0]]+N+1)));e+=1
    a+=['*Element, type=COH2D4, elset=COH'];coh=[]
    for j in range(ia,len(x)-1):
        l,r=ids[0,j:j+2]+1;a.append(line(e,l+N,r+N,r,l));coh.append(e);e+=1
    spring_defs=[];eqs=[]
    for i,node in enumerate(dummy):
        tag='PC%d'%i;k=24000*m['cw'][i];a+=['*Element, type=SPRING1, elset='+tag,line(e,int(node))];e+=1
        spring_defs+=['*Spring, elset='+tag+', nonlinear','2',line(f(-k),-1.),'0., 0.','0., 1.']
        r=c.getrow(i);terms=[(int(node),2,1.)]+[(int(j//2+1),int(j%2+1),-float(w)) for j,w in zip(r.indices,r.data)]
        eqs+=['*Equation',str(len(terms))]
        for start in range(0,len(terms),4):eqs.append(line(*(v for trip in terms[start:start+4] for v in (trip[0],trip[1],f(trip[2])))))
    upper=(ids[0]+1).tolist();lower=(ids[0]+N+1).tolist();act=[]
    for k in range(2):
        i=int(np.flatnonzero(V[:,k])[0]);act.append([i//2+1,i%2+1,int(V[i,k])])
    a+=nset('EXPORT',sorted(set(upper+lower+[int(i//2+1) for i in fix])))
    a+=['*Solid Section, elset=ARMS, material=PLY, orientation=ALIGNED','1.','*Orientation, name=ALIGNED','1.,0.,0.,0.,1.,0.','3,0.']+section(damage)+spring_defs+['*Material, name=PLY','*Elastic, type=ENGINEERING CONSTANTS','22506.9, 10810, 10810, 0.3, 0.3, 0.4, 3239.5, 6130,','3100']+material(damage)+eqs+['*Boundary']
    # Establish all supports at zero; subsequent BCs change actuator values only.
    for i in fix:a.append(line(int(i//2+1),int(i%2+1),int(i%2+1),0.))
    a+=steps(vertices,counts,lambda v:[line(node,dof,dof,f(sign*val)) for (node,dof,sign),val in zip(act,v)],damage)
    return a,dict(kind='structure',damage=damage,vertices=vertices,counts=counts,upper=upper,lower=lower,x=x.tolist(),coh=coh,ia=ia,actuators=act,precrack_springs=len(dummy))

def build(out,ref):
    out.mkdir(parents=True,exist_ok=True);m,V,fix,free=M.setup(.0078125);sc=json.loads((ref/'elastic_screen.json').read_text());screen={r['mode']:r for r in sc}
    endpoint=json.loads((ref/'CZM_MIX/summary.json').read_text())['endpoint_mm'];end=np.array(endpoint)
    assert np.allclose(end,screen['MIX']['onset']*1.2*np.array([.77,.23]),atol=1e-12)
    # Full separation along proportional beta=.5 ray. Insert exact initiation and failure vertices.
    ray=np.sqrt(np.array([1/24000.,1/18000.]));ray/=np.linalg.norm(ray);y0=.5/(.5*24000/40**2+.5*18000/60**2);ke=np.dot(ray**2,[24000.,18000.]);s0=np.sqrt(2*y0/ke);gc=.3+.5*.5**1.6;sf=2*gc/(ke*s0)
    jobs={};hashes={}
    def write(name,ans):
        lines,p=ans;path=out/(name+'.inp');path.write_text('\n'.join(lines)+'\n');jobs[name]=p;hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    write('PF03F_II',single('PF03F_II',[[0.,60/18000],[0.,2*.8/60],[0.,.5*2*.8/60]],[120,240,60]))
    write('PF03F_MIX',single('PF03F_MIX',[(s0*ray).tolist(),(sf*ray).tolist(),(.5*sf*ray).tolist()],[120,240,60]))
    for name,vertices in [('PF03F_OPEN_FIRST',[[.006,0],[.006,.012],[0,0]]),('PF03F_SHEAR_FIRST',[[0,.012],[.006,.012],[0,0]])]:write(name,single(name,vertices,[240]*3))
    for name,vs,ns,damage in [('PF03F_ELASTIC',[(.5*end).tolist()],[30],False),('PF03F_BEND',[endpoint,(.5*end).tolist()],[120,20],True),('PF03F_BEND_OPEN',[[end[0],0.],endpoint,(.5*end).tolist()],[120,120,20],True),('PF03F_BEND_SHEAR',[[0.,end[1]],endpoint,(.5*end).tolist()],[120,120,20],True)]:write(name,structure(name,m,V,fix,vs,ns,damage))
    dump(out/'plan.json',dict(jobs=jobs,deck_sha256=hashes,screen=screen,reference_endpoint=endpoint,notes='Synthetic fracture parameters; exact Gauss-point compression penalty via equations and springs; NC bonded quadrature in Abaqus.'))
    print('Generated',len(jobs),'decks;',len(m['cells']),'elements per arm; endpoint',endpoint)

def nc_setup(h):
    m,V,fix,free=original_setup(h);x=m['axes'][0];ia=int(np.argmin(abs(x-4)));ids=m['ids'];nd=m['nd'];N=np.eye(2);n=m['n'];T=m['T']
    for comp,key in [(0,'Bs'),(1,'Bn')]:
        ed=np.stack([ids[0,ia:-1],ids[0,ia+1:]],1)*2+comp;cols=np.column_stack((ed,ed+nd));vals=np.column_stack((N,-N));m[key]=(coo_matrix((np.tile(vals.ravel(),n),(np.repeat(np.arange(2*n),4),np.repeat(cols,2,axis=0).ravel())),shape=(2*n,2*nd)).tocsr()@T).tocsr()
    m.update(N=N,order=2,wt=np.repeat(m['hi']/2,2),qp=np.column_stack((x[ia:-1],x[ia+1:])).ravel());return m,V,fix,free
original_setup=M.setup

def reference(out,plan):
    out.mkdir(parents=True,exist_ok=True);p=json.loads(plan.read_text());M.setup=nc_setup
    m,V,fix,free=nc_setup(.0078125);v=np.array(p['jobs']['PF03F_ELASTIC']['vertices'][0]);u,_,eq,n,s,stored,c=B.mech(m,(V@v,fix,free),np.ones(len(m['qp'])),1.,contact=True);F,_=M.force(m,V,u,n,s,c,np.zeros(len(n)));np.savez_compressed(out/'elastic.npz',force=F,normal=n,shear=s,qp=m['qp'],load=v);print('Elastic NC',F,'eq',eq,flush=True)
    for job,case in [('PF03F_BEND','CZM_MIX'),('PF03F_BEND_OPEN','CZM_OPEN_FIRST'),('PF03F_BEND_SHEAR','CZM_SHEAR_FIRST')]:
        dest=out/job/'fields.npz'
        if dest.exists() and json.loads((dest.parent/'summary.json').read_text())['passed']: print('Reuse',job);continue
        M.solve(out,job,M.CASES[case],p['screen'])
    M.setup=original_setup

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--mode',choices=['build','reference'],required=True);a.add_argument('--out',required=True);a.add_argument('--ref',default='Results/PF_CZM_03E2_mixed_bending/demo01');a.add_argument('--plan');p=a.parse_args();build(Path(p.out),Path(p.ref)) if p.mode=='build' else reference(Path(p.out),Path(p.plan))
