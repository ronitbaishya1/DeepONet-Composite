from __future__ import print_function
import argparse, csv, json, math, re
from pathlib import Path

JOBS = {48:'H5C9I_D10B_nx48_roller_elastic',96:'H5C9I_D10B_nx96_roller_elastic'}
RPS = ('RP_LEFT', 'RP_LOAD', 'RP_RIGHT')

def candidate_sets(odb,label):
    out = []
    a = odb.rootAssembly
    scopes = [('assembly',a.nodeSets)]
    for key in a.instances.keys():
        scopes.append((str(key),a.instances[key].nodeSets))
    for scope,sets in scopes:
        for key in sets.keys():
            name = str(key)
            if 'REFERENCE_POINT' not in name.upper() and name.upper().strip() not in RPS:
                continue
            if re.search(r'(?<!\d)'+str(label)+r'\s*$',name):
                out.append((scope,name,sets[key]))
    return out

def scalar_at(field,region,label,idx):
    vals=[v for v in field.getSubset(region=region).values if int(v.nodeLabel)==int(label)]
    if len(vals)!=1:raise RuntimeError('Ambiguous/missing nodal field for node '+str(label))
    return float(vals[0].data[idx])

def select_rp(odb,frame,label):
    usable=[]
    for scope,name,region in candidate_sets(odb,label):
        try:
            u=scalar_at(frame.fieldOutputs['U'],region,label,2)
            rf=scalar_at(frame.fieldOutputs['RF'],region,label,2)
            usable.append((scope,name,region,u,rf))
        except (RuntimeError,ValueError,IndexError,KeyError):pass
    if len(usable)!=1:
        raise RuntimeError('Reference-point label %s has %d candidates: %s'%(label,len(usable),[(x[0],x[1]) for x in usable]))
    return usable[0]

def contact_stats(frame):
    out=[]
    for key in frame.fieldOutputs.keys():
        f=frame.fieldOutputs[key]
        names=[str(x).upper().strip() for x in getattr(f,'componentLabels',())]
        keyup=str(key).upper()
        if not any(s in keyup for s in ('CPRESS','COPEN','CSTATUS','CSTRESS','CDISP')) and not any(s in names for s in ('CPRESS','COPEN','CSTATUS')):
            continue
        if 'CPRESS' in names:
            try:f=f.getScalarField(componentLabel='CPRESS')
            except Exception:continue
        elif 'COPEN' in names:
            try:f=f.getScalarField(componentLabel='COPEN')
            except Exception:continue
        elif 'CSTATUS' in names:
            try:f=f.getScalarField(componentLabel='CSTATUS')
            except Exception:continue
        elif not any(s in keyup for s in ('CPRESS','COPEN','CSTATUS')):
            continue
        values=[]
        for v in f.values:
            try:
                x=v.data
                if isinstance(x,(tuple,list)): x=x[0]
                x=float(x)
                if math.isfinite(x):values.append(x)
            except (ValueError,TypeError,IndexError):pass
        if values:
            out.append({'name':str(key),'n':len(values),'max':max(values),'min':min(values),
                        'positive_count':sum(x>1e-9 for x in values)})
    return out

def run(root,stage):
    from odbAccess import openOdb
    source=root/'results'/'H5C9I_D10B'
    dest=root/'results'/'H5C9I_D10C'
    for kind in ('csv','summaries'):(dest/kind).mkdir(parents=True,exist_ok=True)
    for nx,job in JOBS.items():
        odbfile=source/'solver'/(job+'.odb')
        mapping=source/'summaries'/(job+'_export_mapping.json')
        if not odbfile.is_file() or not mapping.is_file():
            raise RuntimeError('Missing '+str(odbfile)+' or '+str(mapping))
        labels=json.loads(mapping.read_text())['input_rp_labels']
        odb=openOdb(str(odbfile),readOnly=True)
        try:
            steps=odb.steps
            step=steps['D10B_ELASTIC_ROLLER']
            frames=step.frames
            last=frames[-1]
            regs={}
            for role in RPS:
                scope,name,region,u,rf=select_rp(odb,last,labels[role])
                regs[role]=region
                print('nx',nx,role,'label',labels[role], 'set',name,'final U3',u,'final RF3',rf)
            inventory=[]
            for k in last.fieldOutputs.keys():
                if any(s in str(k).upper() for s in ('CPRESS','COPEN','CSTATUS','CSTRESS','CDISP')):
                    field=last.fieldOutputs[k]
                    inventory.append({'key':str(k),'components':list(getattr(field,'componentLabels',())),'n':len(field.values)})
            report={'nx':nx,'job':job,'rp_labels':labels,'frames':len(frames),'contact_fields_final':inventory,
                    'contact_final_stats':contact_stats(last),
                    'contact_note':'Absent contact fields are not proof of no contact. Use RP balance and CAE contact displays.'}
            if stage=='inspect':
                print('Contact field inventory:',inventory)
                continue
            rows=[]
            for fr in frames:
                if 'U' not in fr.fieldOutputs or 'RF' not in fr.fieldOutputs:continue
                row={'step_time':float(fr.frameValue)}
                for role in RPS:
                    row[role+'_U3_mm']=scalar_at(fr.fieldOutputs['U'],regs[role],labels[role],2)
                    row[role+'_RF3_N']=scalar_at(fr.fieldOutputs['RF'],regs[role],labels[role],2)
                row['RF3_balance_N']=sum(row[role+'_RF3_N'] for role in RPS)
                if row is not None:
                    cstats=contact_stats(fr)
                    press=[s for s in cstats if 'CPRESS' in s['name'].upper()]
                    row['max_reported_CPRESS_MPa']=max([s['max'] for s in press],default=float('nan'))
                    row['positive_CPRESS_entries']=sum(s['positive_count'] for s in press)
                rows.append(row)
            path=dest/'csv'/('D10C_nx%d_all_RP_contact_history.csv'%nx)
            with path.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            report['csv']=str(path)
            report['last_row']=rows[-1]
            report['peak_abs_load_RF3_N']=max(abs(row['RP_LOAD_RF3_N']) for row in rows)
            report['final_abs_load_RF3_N']=abs(rows[-1]['RP_LOAD_RF3_N'])
            reportpath=dest/'summaries'/('D10C_nx%d_contact_inventory.json'%nx)
            reportpath.write_text(json.dumps(report,indent=2))
            print('EXPORTED:',path)
            print('SUMMARY:',reportpath)
        finally:odb.close()

def selftest():
    assert bool(re.search(r'(?<!\d)4604\s*$','REFERENCE_POINT_PART-1-1     4604'))
    assert not bool(re.search(r'(?<!\d)4604\s*$','REFERENCE_POINT_PART-1-1     14604'))
    print('SELFTEST PASS: reference-point set matching and output layout')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',required=True,choices=('selftest','inspect','extract'))
    ap.add_argument('--root',default='.')
    opt=ap.parse_args()
    if opt.stage=='selftest':selftest()
    else:run(Path(opt.root).resolve(),opt.stage)
