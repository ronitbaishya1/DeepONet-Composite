from __future__ import print_function
import argparse
import csv
import json
import math
import re
from pathlib import Path

TAG='H5C9I_D10H'
METHODS=('analytic',)
HEAD=['step_time','U2_load_mm','RF2_load_N','RF2_left_N','RF2_right_N',
      'RF2_balance_N','RF2_balance_percent','max_abs_U3_beam_mm','RF3_gauge_N','max_CPRESS_MPa']
PRESS_HEAD=['roller','node','x_mm','y_mm','z_mm','CPRESS_MPa','field_name']


def parse_mesh(fp):
    lines=fp.read_text().splitlines()
    nodes={};i=lines.index('*NODE')+1
    while i<len(lines) and not lines[i].startswith('*'):
        s=lines[i].split(',')
        if len(s)>=4:nodes[int(s[0])]=tuple(float(q) for q in s[1:4])
        i+=1
    sets={}
    for i,s in enumerate(lines):
        mm=re.match(r'^\*NSET,\s*NSET=(RP_LEFT|RP_LOAD|RP_RIGHT|D10G_PATCH_LEFT|D10G_PATCH_RIGHT|D10G_PATCH_LOAD)$',s)
        if mm:
            key=mm.group(1);j=i+1;ids=[]
            while j<len(lines) and not lines[j].startswith('*'):
                if not lines[j].startswith('**'):
                    ids.extend(int(v.strip()) for v in lines[j].split(',') if v.strip())
                j+=1
            sets[key]=ids
    return nodes,sets


def field_values(frame,name):
    if name not in frame.fieldOutputs:raise RuntimeError('ODB is missing field output '+name)
    values={}
    for v in frame.fieldOutputs[name].values:
        nid=getattr(v,'nodeLabel',None)
        if nid is not None:
            if nid in values:raise RuntimeError('Ambiguous ODB node label %s across instances'%(nid,))
            values[nid]=v.data
    return values


def sum_vec(mapping,labels,component=1):
    missing=set(labels)-set(mapping)
    if missing:raise RuntimeError('Missing nodal field values for %d nodes; example %s'%(len(missing),sorted(missing)[:5]))
    return sum(float(mapping[n][component]) for n in labels)


def mean_vec(mapping,labels,component=1):
    return sum_vec(mapping,labels,component)/len(labels)


def allpressure(frame,nodes):
    data={};available=[]
    for key in frame.fieldOutputs.keys():
        if not str(key).upper().startswith('CPRESS'):continue
        available.append(str(key))
        for v in frame.fieldOutputs[key].values:
            label=getattr(v,'nodeLabel',None)
            if label not in nodes:continue
            try:p=float(v.data)
            except (ValueError,TypeError,OverflowError):continue
            if not math.isfinite(p) or p<=0 or p>1.e15:continue
            x,y,z=nodes[label]
            if abs(y)<1e-7:role='left' if x<12 else 'right'
            elif abs(y-4.)<1e-7:role='load'
            else:continue
            # Protect against pair-specific duplicate values at the same node
            if label not in data or p>data[label]['CPRESS_MPa']:
                data[label]=dict(roller=role,node=label,x_mm=x,y_mm=y,z_mm=z,CPRESS_MPa=p,field_name=str(key))
    return list(data.values()),available


def write_rows(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def analyze(root,nx,method,stage):
    from odbAccess import openOdb
    job='%s_nx%d_%s_050'%(TAG,nx,method)
    inp=root/(TAG+'_MODELS')/(job+'.inp')
    odbfile=root/'results'/TAG/'solver'/(job+'.odb')
    sta=root/'results'/TAG/'solver'/(job+'.sta')
    if not inp.is_file():raise RuntimeError('Model input not found: '+str(inp))
    nodes,sets=parse_mesh(inp)
    if stage=='inspect' and not odbfile.is_file():
        print('MISSING ODB:',job);return
    if not odbfile.is_file():raise RuntimeError('Missing Abaqus ODB '+str(odbfile))
    if stage=='extract' and (not sta.is_file() or 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' not in sta.read_text(errors='replace')):
        raise RuntimeError('No confirmed successful full-analysis STA for '+job)
    odb=openOdb(path=str(odbfile),readOnly=True)
    try:
        if len(odb.steps)!=1:raise RuntimeError('Expected exactly one Abaqus step, got '+str(list(odb.steps.keys())))
        step=next(iter(odb.steps.values()));frames=step.frames
        print('ODB:',job,'frames',len(frames),'time',frames[-1].frameValue if frames else None)
        if stage=='inspect':
            print('INPUT SETS:',json.dumps({k:len(v) for k,v in sets.items()},sort_keys=True))
            print('LAST FRAME FIELDS:',list(frames[-1].fieldOutputs.keys()) if frames else [])
            return
        if len(frames)<2 or abs(float(frames[-1].frameValue)-1.)>1e-5:
            raise RuntimeError('ODB missing complete time history: '+job)
        k=('RP_' if method=='analytic' else 'D10G_PATCH_')
        lab={r:sets[k+r] for r in ('LEFT','LOAD','RIGHT')}
        if any(not v for v in lab.values()):raise RuntimeError('Required NSET is empty')
        records=[]
        for f in frames:
            u=field_values(f,'U');rf=field_values(f,'RF')
            force={r:sum_vec(rf,lab[r]) for r in lab}
            load_u=mean_vec(u,lab['LOAD'])
            balance=sum(force.values());den=max(abs(force['LOAD']),1e-12)
            pressures,_=allpressure(f,nodes) if f==frames[-1] else ([],[])
            validp=[]
            for key in f.fieldOutputs.keys():
                if not str(key).upper().startswith('CPRESS'):continue
                for v in f.fieldOutputs[key].values:
                    try:p=float(v.data)
                    except (TypeError,ValueError,OverflowError):continue
                    if math.isfinite(p) and p>=0 and p<1e15:validp.append(p)
            max_u3=max(abs(float(u[n][2])) for n in nodes if n in u)
            row=dict(step_time=float(f.frameValue),U2_load_mm=load_u,RF2_load_N=force['LOAD'],
                     RF2_left_N=force['LEFT'],RF2_right_N=force['RIGHT'],RF2_balance_N=balance,
                     RF2_balance_percent=100.*abs(balance)/den,
                     max_abs_U3_beam_mm=max_u3,
                     RF3_gauge_N=float(rf[nx+1][2]),
                     max_CPRESS_MPa=max(validp) if validp else '')
            records.append(row)
        final=records[-1]
        if abs(final['U2_load_mm']+0.05)>5e-4:raise RuntimeError('Incorrect final displacement: '+str(final))
        if abs(final['RF2_load_N'])<1.e-3:raise RuntimeError('No load force transmitted!')
        if final['RF2_balance_percent']>1.:raise RuntimeError('Force imbalance >1%, inspect constraints: '+str(final))
        pressure,available=allpressure(frames[-1],nodes)
        d=root/'results'/TAG;write_rows(d/'csv'/(job+'_history.csv'),records,HEAD)
        write_rows(d/'csv'/(job+'_contact_nodes.csv'),pressure,PRESS_HEAD)
        by_role={}
        for role in ('left','load','right'):
            pp=[r for r in pressure if r['roller']==role]
            if not pp:raise RuntimeError('No positive CPRESS on roller '+role)
            by_role[role]={'positive_nodes':len(pp),
                           'peak_CPRESS_MPa':max(r['CPRESS_MPa'] for r in pp),
                           'x_min_mm':min(r['x_mm'] for r in pp),
                           'x_max_mm':max(r['x_mm'] for r in pp),
                           'z_min_mm':min(r['z_mm'] for r in pp),
                           'z_max_mm':max(r['z_mm'] for r in pp)}
        summary={'job':job,'nx':nx,'method':method,'final':final,'frames':len(records),
                 'pressure_fields':available,'positive_CPRESS_nodes':len(pressure),
                 'roller_contact_inventory':by_role,
                 'limitations':('Analytical roller has infinite span; contact pressures are nodal diagnostics, not integrated forces.' if method=='analytic' else 'Fixed-width constrained patches are a non-equivalent diagnostic, not real roller contact.')}
        dest=d/'summaries'/(job+'_audit.json');dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(summary,indent=2))
        print('EXTRACT PASS:',job,'RF2',final['RF2_load_N'],'U2',final['U2_load_mm'],
              'RF balance %',final['RF2_balance_percent'],'CPRESS nodes',len(pressure))
    finally:
        odb.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='.')
    p.add_argument('--stage',choices=['selftest','inspect','extract'],required=True)
    a=p.parse_args();root=Path(a.root).resolve();nxs=[192]
    todo=[(192,'analytic')]
    if a.stage=='selftest':
        for nx,method in todo:
            job='%s_nx%d_%s_050'%(TAG,nx,method)
            fp=root/(TAG+'_MODELS')/(job+'.inp')
            if not fp.exists():raise RuntimeError('Missing: '+str(fp))
            nodes,sets=parse_mesh(fp);rootset=('RP_' if method=='analytic' else 'D10G_PATCH_')
            if len(nodes)!=(nx+1)*90 or any(rootset+k not in sets for k in ('LEFT','RIGHT','LOAD')):
                raise RuntimeError('Invalid model topology or sets '+job)
            print('SELFTEST PASS:',job,len(nodes),'beam nodes',[(key,len(val)) for key,val in sets.items() if key.startswith(rootset)])
        return
    for nx,method in todo:analyze(root,nx,method,a.stage)

if __name__=='__main__':main()
