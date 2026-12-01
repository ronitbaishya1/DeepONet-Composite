#!/usr/bin/env python3
"""Matched Mode-I reference and deck generator. No Abaqus execution."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
import PF_CZM_02A_orthotropic as o
import PF_CZM_01C_refinement as r
import PF_CZM_01_DCB as b
P=o.P.copy(); H=.015625; PEAK=o.PEAK; STEPS=120
JOBS=('PF02B_SINGLE','PF02B_ELASTIC','PF02B_CZM')

def write(p,s):p.write_text(s,encoding='ascii')
def sets(name,ids,kind='Nset'):
    return '*'+kind+', '+kind.lower()+'='+name+'\n'+'\n'.join(', '.join(str(int(v)) for v in ids[i:i+16]) for i in range(0,len(ids),16))+'\n'
def num(x):return format(float(x),'.16g')
def cohesive(damage):
    s='*Cohesive Section, elset=COH, material=BOND, response=TRACTION SEPARATION, thickness=SPECIFIED'+(', controls=COHCTRL' if damage else '')+'\n1., 1.\n'
    if damage:s+='*Section Controls, name=COHCTRL, element deletion=NO\n'
    s+='*Material, name=BOND\n*Elastic, type=TRACTION\n24000., 24000., 24000.\n'
    if damage:s+='*Damage Initiation, criterion=MAXS\n40., 40., 40.\n*Damage Evolution, type=ENERGY, softening=LINEAR\n0.3\n'
    return s

def step(name,peak,n,damage):
    return (f'*Step, name={name}, nlgeom=NO, inc=10000\n*Static\n{num(1/n)}, 1., 1e-10, {num(1/n)}\n'
            '*Boundary\nTOP, 2, 2, '+num(peak/2)+'\nBOTTOM, 2, 2, '+num(-peak/2)+'\n'
            '*Output, field, frequency=1\n*Node Output, nset=EXPORT\nU, RF\n*Element Output, elset=COH\nS, E'+(', SDEG, MAXSCRT' if damage else '')+'\n*End Step\n')

def decks(folder):
    folder.mkdir(parents=True,exist_ok=True);x,y=r.axes(H,True);nx=len(x)-1;ny=len(y)-1
    X,Y=np.meshgrid(x,y);xy=np.c_[X.ravel(),Y.ravel()];n=len(xy);ids=np.arange(1,n+1).reshape(ny+1,nx+1)
    cells=np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],-1).reshape(-1,4);ne=len(cells);ia=int(np.where(x==P['a0'])[0][0]);upper=ids[0,ia:];lower=upper+n
    top=ids[:,0];bot=top+n
    # Full mirrored specimen; global material axes relabel original local (1,3,2).
    c=o.K11;mat='*Solid Section, elset=ARMS, material=PLY, orientation=ALIGNED\n1.\n*Orientation, name=ALIGNED\n1.,0.,0.,0.,1.,0.\n3,0.\n*Material, name=PLY\n*Elastic, type=ENGINEERING CONSTANTS\n'+', '.join(map(num,[c['E1'],c['E3'],c['E2'],c['nu13'],c['nu12'],c['nu23']*c['E3']/c['E2'],c['G13'],c['G12']]))+',\n'+num(c['G23'])+'\n'
    # Cohesive section and material precede ply material; no mixing of sections inside a material.
    mesh='*Heading\nPF02B matched symmetric DCB, units N mm MPa\n*Node\n'+''.join(f'{i+1}, {num(a)}, {num(v)}\n' for i,(a,v) in enumerate(xy))+''.join(f'{n+i+1}, {num(a)}, {num(-v)}\n' for i,(a,v) in enumerate(xy))
    mesh+='*Element, type=CPS4, elset=ARMS\n'+''.join(f'{i+1}, '+', '.join(map(str,row))+'\n' for i,row in enumerate(cells))+''.join(f'{ne+i+1}, '+', '.join(map(str,row[[0,3,2,1]]+n))+'\n' for i,row in enumerate(cells))
    cohids=np.arange(2*ne+1,2*ne+len(upper));mesh+='*Element, type=COH2D4, elset=COH\n'+''.join(f'{e}, {l}, {ll}, {uu}, {u}\n' for e,l,ll,uu,u in zip(cohids,lower[:-1],lower[1:],upper[1:],upper[:-1]))
    mesh+=sets('TOP',top)+sets('BOTTOM',bot)+sets('PIN',[1,n+1])+sets('EXPORT',np.unique(np.r_[top,bot,upper,lower]))
    for job,damage in [(JOBS[1],False),(JOBS[2],True)]:
        # all section definitions before material definitions
        co=cohesive(damage); j=co.index('*Material'); k=mat.index('*Material')
        s=mesh+mat[:k]+co[:j]+mat[k:]+co[j:]+'*Boundary\nPIN, 1, 1, 0.\n'
        s+=step('LOAD',PEAK if damage else .04,120 if damage else 20,damage)
        if damage:s+=step('UNLOAD',PEAK/2,20,True)
        write(folder/(job+'.inp'),s)
    # Single element: all physical DOFs prescribed, no unconstrained rigid modes.
    # Stop exactly at complete separation; no deletion, no viscosity.
    s='*Heading\nSingle Mode-I cohesive element, area 1 mm2\n*Node\n1,0.,0.\n2,1.,0.\n3,1.,0.\n4,0.,0.\n*Element, type=COH2D4, elset=COH\n1,1,2,3,4\n'+sets('TOP',[3,4])+sets('BOTTOM',[1,2])+sets('EXPORT',[1,2,3,4])+cohesive(True)+'*Boundary\nEXPORT, 1, 1, 0.\n'
    s+=step('LOAD',2*P['Gc']/P['ft'],270,True)+step('UNLOAD',P['Gc']/P['ft'],30,True);write(folder/(JOBS[0]+'.inp'),s)
    meta={'P':P,'K11':o.K11,'peak':PEAK,'h':H,'steps':STEPS,'upper_nodes':upper.tolist(),'lower_nodes':lower.tolist(),'top':top.tolist(),'bottom':bot.tolist(),'coh_labels':cohids.tolist(),'interface_x':x[ia:].tolist(),'elements_per_arm':ne,'nodes_per_arm':n,'jobs':{JOBS[0]:{'top':[3,4],'bottom':[1,2],'upper_nodes':[4,3],'lower_nodes':[1,2],'coh_labels':[1],'peak':2*P['Gc']/P['ft'],'unload':True,'damage':True},JOBS[1]:{'top':top.tolist(),'bottom':bot.tolist(),'upper_nodes':upper.tolist(),'lower_nodes':lower.tolist(),'coh_labels':cohids.tolist(),'peak':.04,'unload':False,'damage':False},JOBS[2]:{'top':top.tolist(),'bottom':bot.tolist(),'upper_nodes':upper.tolist(),'lower_nodes':lower.tolist(),'coh_labels':cohids.tolist(),'peak':PEAK,'unload':True,'damage':True}}}
    meta['deck_sha256']={j:hashlib.sha256((folder/(j+'.inp')).read_bytes()).hexdigest() for j in JOBS}
    (folder/'plan.json').write_text(json.dumps(meta,indent=2));return meta

def reference(out,which="all"):
    out.mkdir(parents=True,exist_ok=True);x,y=r.axes(H,True);loads=np.r_[np.linspace(0,PEAK,STEPS+1),np.linspace(PEAK,PEAK/2,21)[1:]]
    for name,N in [('NC',np.eye(2)),('GAUSS',b.N)]:
        if which!='all' and name!=which:continue
        m=o.mesh(x,y,P,o.matrices(o.K11)[2]);idx=np.searchsorted(x,P['a0']);nn=m['n'];inter=2*np.arange(idx,len(x))+1;ed=np.stack([inter[:-1],inter[1:]],1)
        m['B']=coo_matrix((np.tile((2*N).ravel(),nn),(np.repeat(np.arange(2*nn),2),np.repeat(ed,2,axis=0).ravel())),shape=(2*nn,m['nd'])).tocsr()
        u,F,eq=r.mechanics(m,P,np.ones(2*nn),1.);op0=(m['B']@u).reshape(-1,2);onset=P['ft']/P['K']/np.max(op0);k=F
        q=np.zeros((nn,2));u*=0;A=2*P['Gc']*P['K']/P['ft']**2;d0=P['ft']/P['K'];loss=[];forces=[];openings=[];eqs=[];energy=[]
        for i,D in enumerate(loads):
            lower=q.copy()
            for it in range(1000):
                g=b.law(q,A);u,F,eq=r.mechanics(m,P,g,D,u);op=(m['B']@u).reshape(-1,2);new=np.maximum(lower,np.clip((np.maximum(op,0)/d0-1)/(A-1),0,1))
                if np.max(abs(new-q))<1e-9:
                    q=new;u,F,eq=r.mechanics(m,P,b.law(q,A),D,u);op=(m['B']@u).reshape(-1,2)
                    if np.max(abs(q-np.maximum(lower,np.clip((np.maximum(op,0)/d0-1)/(A-1),0,1))))<3e-9:break
                q=new
            else:raise RuntimeError(f'{name} did not converge step {i}')
            forces.append(F);eqs.append(eq);loss.append(1-b.law(q,A));openings.append(op.copy());energy.append(float(P['Gc']*np.sum(m['wt']*q.ravel())))
            if i%40==0:print(name,i,flush=True)
        np.savez_compressed(out/(name+'.npz'),opening=loads,force=forces,loss=loss,local_opening=openings,x=m['x'],eq=eqs,energy=energy,onset=onset,stiffness=k)
        print(name,'stiffness',k,'onset',onset,'peak',max(forces),'loss',np.max(loss),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['decks','reference'],required=True);ap.add_argument('--out',required=True);ap.add_argument('--which',choices=['all','NC','GAUSS'],default='all');a=ap.parse_args()
    if a.mode=='decks':print('Prepared',decks(Path(a.out))['elements_per_arm'],'elements per arm')
    else:reference(Path(a.out),a.which)
