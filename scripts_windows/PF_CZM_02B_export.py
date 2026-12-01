#!/usr/bin/env python3
"""Run with Abaqus Python. Read only; export three completed jobs."""
import argparse,csv,json,hashlib,zipfile
from pathlib import Path
from odbAccess import openOdb

def vector(v):
    try:return v.data
    except Exception:return v.dataDouble

def node_field(frame,name):
    result={}
    for v in frame.fieldOutputs[name].values:
        if v.nodeLabel in result:raise RuntimeError('Duplicate node label in '+name)
        result[v.nodeLabel]=vector(v)
    return result

def ip_field(frame,name,component=None):
    field=frame.fieldOutputs[name];i=list(field.componentLabels).index(component) if component else None;result={}
    for v in field.values:
        key=(v.elementLabel,v.integrationPoint)
        if key in result:raise RuntimeError('Duplicate IP '+str(key))
        d=vector(v)
        if i is not None:d=d[i]
        elif isinstance(d,(tuple,list)):d=d[0]
        result[key]=float(d)
    return result

def export(root):
    base=root/'results/PF_CZM_02B_validation';model=base/'models';sol=base/'solver';out=base/'exports';out.mkdir(exist_ok=True)
    plan=json.loads((model/'plan.json').read_text());files=[]
    for job,p in plan['jobs'].items():
        deck=model/(job+'.inp');assert hashlib.sha256(deck.read_bytes()).hexdigest()==plan['deck_sha256'][job],'Deck hash changed'
        sta=sol/(job+'.sta');assert 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in sta.read_text(errors='replace').upper(),'Incomplete job '+job
        odb=openOdb(str(sol/(job+'.odb')),readOnly=True)
        path=out/(job+'_history.csv');ips=out/(job+'_ip.csv')
        try:
            with path.open('w',newline='') as f,ips.open('w',newline='') as g:
                w=csv.writer(f);z=csv.writer(g);w.writerow(['step','time','opening','force','force_imbalance','bc_gap','max_slip','min_jump','max_damage']);z.writerow(['step','time','element','ip','opening','traction','shear','damage','criterion'])
                for step in (['LOAD','UNLOAD'] if p['unload'] else ['LOAD']):
                    frames=odb.steps[step].frames;assert abs(frames[-1].frameValue-1)<1e-8,'Incomplete step '+job
                    for fr in frames:
                        t=float(fr.frameValue);U=node_field(fr,'U');RF=node_field(fr,'RF');top=p['top'];bot=p['bottom'];up=p['upper_nodes'];lo=p['lower_nodes'];D=sum(U[i][1] for i in top)/len(top)-sum(U[i][1] for i in bot)/len(bot);ft=sum(RF[i][1] for i in top);fb=sum(RF[i][1] for i in bot);target=p['peak']*(t if step=='LOAD' else 1-.5*t)
                        bc=max([abs(U[i][1]-target/2) for i in top]+[abs(U[i][1]+target/2) for i in bot]);slip=max(abs(U[i][0]-U[j][0]) for i,j in zip(up,lo));jump=min(U[i][1]-U[j][1] for i,j in zip(up,lo))
                        # Some releases omit element fields at the first initial frame. Zero state is known only at initial LOAD time.
                        keys=[(e,i) for e in p['coh_labels'] for i in (1,2)]
                        if step=='LOAD' and t==0 and not all(k in fr.fieldOutputs for k in ('S','E')):
                            E=S=T={k:0. for k in keys}
                        else:E=ip_field(fr,'E','E22');S=ip_field(fr,'S','S22');T=ip_field(fr,'S','S12')
                        if p['damage']:
                            zero=step=='LOAD' and t==0
                            Dmg=ip_field(fr,'SDEG') if 'SDEG' in fr.fieldOutputs or not zero else {k:0. for k in keys}
                            C=ip_field(fr,'MAXSCRT') if 'MAXSCRT' in fr.fieldOutputs or not zero else {k:0. for k in keys}
                        else:Dmg=C={k:0. for k in keys}
                        for d in (E,S,T,Dmg,C):assert set(d)==set(keys),'Unexpected integration point inventory '+job
                        w.writerow([step,t,D,.5*(ft-fb),abs(ft+fb),bc,slip,jump,max(Dmg.values())])
                        for k in keys:z.writerow([step,t,k[0],k[1],E[k],S[k],T[k],Dmg[k],C[k]])
        finally:odb.close()
        files.extend([path,ips]);print('EXPORTED',job,flush=True)
    dest=base/'PF02B_exports.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(model/'plan.json','plan.json')
        for f in files:z.write(f,f.name)
    print(dest)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');a=ap.parse_args();export(Path(a.root).resolve())
