from __future__ import print_function
import argparse, csv, json, re
from pathlib import Path

NAMES=('H5C9I_D10D_R1_facet_s2s_probe','H5C9I_D10D_R1_facet_n2s_probe','H5C9I_D10D_R1_facet_n2s_full')
STEP='D10D_ELASTIC_CONTACT'
ROLES=('RP_LEFT','RP_LOAD','RP_RIGHT')

def rp_labels(path):
    lines=path.read_text(errors='replace').splitlines();found={}
    for i,line in enumerate(lines):
        m=re.search(r'^\*NSET,\s*NSET\s*=\s*(RP_(?:LEFT|LOAD|RIGHT))\s*$',line,re.I)
        if m:
            vals=[]
            for s in lines[i+1:]:
                if s.startswith('*'):break
                vals.extend([int(t.strip()) for t in s.split(',') if t.strip()])
            if len(vals)!=1:raise RuntimeError('Bad reference point set '+m.group(1))
            found[m.group(1).upper()]=vals[0]
    if set(found)!=set(ROLES) or len(set(found.values()))!=3:raise RuntimeError('RP labels missing/duplicate '+str(found))
    return found

def getregion(odb, label):
    sets=odb.rootAssembly.nodeSets
    matches=[]
    for key in sets.keys():
        k=str(key)
        if 'REFERENCE_POINT' in k.upper() and re.search(r'(?<!\d)'+str(label)+r'\s*$',k):
            matches.append((k,sets[key]))
    if len(matches)!=1:
        raise RuntimeError('Unable to identify RP label %d; candidate names %s; all sets %s'%(label,[v[0] for v in matches],list(sets.keys())))
    return matches[0]

def component(field,reg,label,ndx):
    vv=[v for v in field.getSubset(region=reg).values if int(v.nodeLabel)==label]
    if len(vv)!=1:raise RuntimeError('Reference node %d not unique in U/RF data'%label)
    return float(vv[0].data[ndx])

def max_contact_pressure(frame):
    ps=[]
    for key in frame.fieldOutputs.keys():
        if not str(key).strip().upper().startswith('CPRESS'):continue
        for v in frame.fieldOutputs[key].values:
            try:
                p=float(v.data)
                if 0<=p<1e20:ps.append(p)
            except (TypeError,ValueError):pass
    return max(ps) if ps else 0.0

def run(root,stage):
    from odbAccess import openOdb
    modeldir=root/'H5C9I_D10D_R1_MODELS';solver=root/'results'/'H5C9I_D10D_R1'/'solver'
    csvdir=root/'results'/'H5C9I_D10D_R1'/'csv';summary=root/'results'/'H5C9I_D10D_R1'/'summaries'
    csvdir.mkdir(parents=True,exist_ok=True);summary.mkdir(parents=True,exist_ok=True)
    headers=['step_time']+[role+'_'+col for role in ROLES for col in ('U2_mm','RF2_N')]+['RF2_sum_N','max_CPRESS_MPa']
    for name in NAMES:
        inp=modeldir/(name+'.inp');odb_path=solver/(name+'.odb');sta=solver/(name+'.sta')
        if not inp.exists():raise RuntimeError('Missing input '+str(inp))
        if not odb_path.exists():
            print('SKIP: no ODB for '+name);continue
        if not sta.exists() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='replace').upper():
            print('SKIP: cannot verify successful completion '+name);continue
        labels=rp_labels(inp)
        odb=openOdb(str(odb_path),readOnly=True)
        try:
            if STEP not in odb.steps:raise RuntimeError('No '+STEP+' in '+name)
            frames=odb.steps[STEP].frames
            regs={role:getregion(odb,labels[role]) for role in ROLES}
            data=[]
            for fr in frames:
                if 'U' not in fr.fieldOutputs or 'RF' not in fr.fieldOutputs:continue
                d={'step_time':float(fr.frameValue)}
                for role in ROLES:
                    label=labels[role];reg=regs[role][1]
                    d[role+'_U2_mm']=component(fr.fieldOutputs['U'],reg,label,1)
                    d[role+'_RF2_N']=component(fr.fieldOutputs['RF'],reg,label,1)
                d['RF2_sum_N']=sum(d[role+'_RF2_N'] for role in ROLES)
                d['max_CPRESS_MPa']=max_contact_pressure(fr)
                data.append(d)
            if len(data)<2:raise RuntimeError('Not enough frames for '+name)
            print(name, 'U2 final=',data[-1]['RP_LOAD_U2_mm'], 'RF2 final=',data[-1]['RP_LOAD_RF2_N'], 'CPRESS final=',data[-1]['max_CPRESS_MPa'])
            target=-0.005 if name.endswith('_probe') else -0.05
            if abs(data[-1]['RP_LOAD_U2_mm']-target)>max(0.0001,abs(target)*0.01):
                raise RuntimeError('Load reference displacement not expected target %.6g mm; do not export incorrect case'%target)
            if stage=='extract':
                dest=csvdir/(name+'_all_RP.csv')
                with dest.open('w',newline='') as fo:
                    w=csv.DictWriter(fo,fieldnames=headers);w.writeheader();w.writerows(data)
                met={'job':name,'frames':len(data),'rps':{r:{'label':labels[r],'set':regs[r][0]} for r in ROLES},
                     'final':data[-1],'peak_load_N':max(abs(v['RP_LOAD_RF2_N']) for v in data),
                     'note':'Nonzero sustained contact must be verified before stiffness is interpretable.'}
                (summary/(name+'_export.json')).write_text(json.dumps(met,indent=2))
                print('CSV:',dest)
        finally:odb.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','inspect','extract'],required=True)
    p.add_argument('--root',default='.');a=p.parse_args()
    if a.stage=='selftest':
        assert len(ROLES)==3 and len(NAMES)==3 and STEP=='D10D_ELASTIC_CONTACT'
        print('SELFTEST PASS');return
    run(Path(a.root).resolve(),a.stage)
if __name__=='__main__':main()
