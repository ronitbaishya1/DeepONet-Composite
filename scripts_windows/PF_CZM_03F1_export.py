#!/usr/bin/env python3
"""Abaqus Python, read-only ODB export; can export completed batches separately."""
import argparse,csv,hashlib,json,zipfile
from pathlib import Path
from odbAccess import openOdb

def data(v):
    try:return v.data
    except Exception:return v.dataDouble

def nodes(fr,key):
    a={}
    for v in fr.fieldOutputs[key].values:
        if v.nodeLabel in a:raise ValueError('Duplicate node '+str(v.nodeLabel))
        a[v.nodeLabel]=data(v)
    return a

def ips(fr,key,labels,initial=False,component=None):
    if key not in fr.fieldOutputs:
        if initial:return {k:0. for k in labels}
        raise ValueError('Missing output '+key)
    a={}; field=fr.fieldOutputs[key]; ci=list(field.componentLabels).index(component) if component else None
    for v in field.values:
        k=(v.elementLabel,v.integrationPoint)
        if k in a:raise ValueError('Duplicate IP')
        d=data(v);a[k]=float(d[ci] if ci is not None else (d[0] if isinstance(d,(tuple,list)) else d))
    if set(a)!=set(labels):raise ValueError('IP inventory mismatch '+key)
    return a

def export(root,batch):
    base=root/'results/PF_CZM_03F_validation';model=base/'models';sol=base/'solver';out=base/'exports_03F1';out.mkdir(exist_ok=True);p=json.loads((model/'plan.json').read_text());files=[]
    names=[n for n,j in p['jobs'].items() if batch=='all' or j['kind']==batch]
    for job in names:
        j=p['jobs'][job];assert hashlib.sha256((model/(job+'.inp')).read_bytes()).hexdigest()==p['deck_sha256'][job],'Changed input deck '+job
        assert 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in (sol/(job+'.sta')).read_text(errors='replace').upper(),'Incomplete '+job
        odb=openOdb(str(sol/(job+'.odb')),readOnly=True);hp=out/(job+'_history.csv');ip=out/(job+'_ip.csv');labels=[(e,k) for e in j['coh'] for k in (1,2)];ia=j.get('ia',0);prev=[0.,0.]
        try:
            with hp.open('w',newline='') as f,ip.open('w',newline='') as g:
                w=csv.writer(f);z=csv.writer(g);w.writerow(['segment','time','load0','load1','force0','force1','bc_error','max_D','traction_check_MPa']);z.writerow(['segment','time','element','ip','x','normal','shear','D','E22','E12','S22','S12'])
                for seg,end in enumerate(j['vertices'],1):
                    frames=odb.steps['SEG%d'%seg].frames;assert abs(frames[-1].frameValue-1)<1e-7,'Incomplete step'
                    for fr in frames:
                        t=float(fr.frameValue)
                        if seg>1 and t==0:continue
                        U=nodes(fr,'U');RF=nodes(fr,'RF');initial=seg==1 and t==0
                        if j['kind']=='single':
                            L=[sum(U[k][i] for k in j['top'])/2 for i in (1,0)];F=[sum(RF[k][i] for k in j['top']) for i in (1,0)]
                        else:L=[sign*U[node][dof-1] for node,dof,sign in j['actuators']];F=[sign*RF[node][dof-1] for node,dof,sign in j['actuators']]
                        target=[a+t*(b-a) for a,b in zip(prev,end)];bc=max(abs(a-b) for a,b in zip(L,target));D=ips(fr,'SDEG',labels,initial) if j['damage'] else {k:0. for k in labels}
                        Sn=ips(fr,'S',labels,initial,'S22');Ss=ips(fr,'S',labels,initial,'S12');En=ips(fr,'E',labels,initial,'E22');Es=ips(fr,'E',labels,initial,'E12');terr=0.
                        # NC points are element endpoints. Use actual nodal displacement jump.
                        for k,(el,ii) in enumerate(labels):
                            ix=ia+k//2+ii-1;u=U[j['upper'][ix]];l=U[j['lower'][ix]];normal=u[1]-l[1];shear=u[0]-l[0];d=D[(el,ii)];z.writerow([seg,t,el,ii,j['x'][ix],normal,shear,d,En[(el,ii)],Es[(el,ii)],Sn[(el,ii)],Ss[(el,ii)]]);tn=24000*(min(En[(el,ii)],0)+(1-d)*max(En[(el,ii)],0));ts=18000*(1-d)*Es[(el,ii)];terr=max(terr,abs(Sn[(el,ii)]-tn),abs(Ss[(el,ii)]-ts))
                        w.writerow([seg,t,*L,*F,bc,max(D.values()),terr])
                    prev=end
        finally:odb.close()
        files += [hp,ip];print('EXPORTED',job,flush=True)
    dest=base/('PF03F1_'+batch+'_exports.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(model/'plan.json','plan.json')
        for f in files:z.write(f,f.name)
    print(dest)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',default='.');a.add_argument('--batch',choices=['single','structure','all'],default='all');p=a.parse_args();export(Path(p.root).resolve(),p.batch)
