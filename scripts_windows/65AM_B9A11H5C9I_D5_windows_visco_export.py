from __future__ import print_function
import argparse, bisect, csv, json, math, re, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
D=ROOT/'H5C9I_D1_DIAGNOSTICS'
EX=ROOT/'H5C9I_D1_visco_exports'
JOBS=['H5C9I_D1_diag_visco_1e-5','H5C9I_D1_diag_visco_1e-4']

def read_mesh(path):
    nodes, solids, coh, named = {}, {}, {}, {}
    section=''
    for raw in path.read_text().splitlines():
        line=raw.strip()
        if not line or line.startswith('**'):continue
        if line.startswith('*'):
            up=line.upper()
            if up.startswith('*NODE,') or up=='*NODE':section='NODE'
            elif up.startswith('*ELEMENT, TYPE=C3D8R'):section='SOLID'
            elif up.startswith('*ELEMENT, TYPE=COH3D8'):section='COH'
            elif up.startswith('*NSET,'):
                m=re.search(r'NSET\s*=\s*([^,\s]+)',up)
                section='NSET:'+m.group(1) if m else ''
            else:section=''
            continue
        vals=[x.strip() for x in line.split(',') if x.strip()]
        if section=='NODE':nodes[int(vals[0])]=tuple(float(x) for x in vals[1:4])
        elif section in ('SOLID','COH'):
            (solids if section=='SOLID' else coh)[int(vals[0])]=[int(x) for x in vals[1:]]
        elif section.startswith('NSET:'):
            named.setdefault(section[5:],[]).extend(int(x) for x in vals)
    if not all((nodes,solids,coh,named.get('LOAD_NODES'))):
        raise RuntimeError('Input missing nodes, solid/cohesive elements, or LOAD_NODES: '+str(path))
    v=list(nodes.values());x0=(min(x[0] for x in v)+max(x[0] for x in v))/2
    y0=(min(x[1] for x in v)+max(x[1] for x in v))/2
    ztop=max(x[2] for x in v)
    def center(ids):return [sum(nodes[n][i] for n in ids)/len(ids) for i in range(3)]
    samples={e:center(n) for e,n in solids.items()}
    sample=min(samples,key=lambda e:(abs(samples[e][0]-x0)+abs(samples[e][1]-y0)+2*abs(samples[e][2]-ztop)))
    return dict(load_nodes=named['LOAD_NODES'],sample=sample,centers={e:center(n) for e,n in coh.items()},n_cohesive=len(coh))

def scalar(v):
    d=v.data
    try:return float(d[0])
    except (TypeError,IndexError):return float(d)

def component(v,i):
    d=v.data
    try:return float(d[i])
    except (TypeError,IndexError):return float(d)

def repository_item(repo,key):
    # Abaqus odbAccess Repository supports keys() and indexing, not dict.get().
    return repo[key] if key in repo.keys() else None

def history_series(step,key):
    matches=[]
    for name in step.historyRegions.keys():
        region=step.historyRegions[name]
        for out_name in region.historyOutputs.keys():
            if str(out_name).upper()==key:
                output=region.historyOutputs[out_name]
                matches.append((name,[(float(t),float(v)) for t,v in output.data]))
    if not matches:return []
    matches.sort(key=lambda row:(0 if 'ASSEMBLY' in row[0].upper() or 'WHOLE' in row[0].upper() else 1,-len(row[1])))
    return matches[0][1]

def at(series,t):
    if not series:return float('nan')
    times=[p[0] for p in series]
    i=bisect.bisect_left(times,t)
    if i<=0:return series[0][1]
    if i>=len(series):return series[-1][1]
    ta,ya=series[i-1];tb,yb=series[i]
    return ya+(yb-ya)*(t-ta)/(tb-ta) if tb>ta else yb

def rows_export(odb,mesh,job):
    if 'BENDING' not in odb.steps:raise RuntimeError('Missing BENDING step')
    step=odb.steps['BENDING'];series={k:history_series(step,k) for k in ('ALLIE','ALLCD','ALLSE','ALLWK')}
    rows=[];last_map=[]
    for idx,fr in enumerate(step.frames):
        if idx==0:continue
        ud={int(v.nodeLabel):component(v,2) for v in fr.fieldOutputs['U'].values}
        rd={int(v.nodeLabel):component(v,2) for v in fr.fieldOutputs['RF'].values}
        loads=mesh['load_nodes']
        if not all(n in ud and n in rd for n in loads):raise RuntimeError('Missing LOAD_NODES U or RF in frame '+str(idx))
        ss=[v for v in fr.fieldOutputs['S'].values if int(v.elementLabel)==mesh['sample']]
        ee=[v for v in fr.fieldOutputs['LE'].values if int(v.elementLabel)==mesh['sample']]
        if not ss or not ee:raise RuntimeError('Missing solid S/LE at sample element '+str(mesh['sample']))
        sd=repository_item(fr.fieldOutputs,'SDEG')
        if sd is None:raise RuntimeError('Missing cohesive SDEG in frame %d. Available fields: %s'%(idx,', '.join(fr.fieldOutputs.keys())))
        dm={int(v.elementLabel):scalar(v) for v in sd.values}
        if not all(e in dm for e in mesh['centers']):raise RuntimeError('Cohesive SDEG elements missing in frame '+str(idx))
        initiation=repository_item(fr.fieldOutputs,'DMICRT')
        crit=max((max(float(x) for x in v.data) if hasattr(v.data,'__len__') else float(v.data)) for v in initiation.values) if initiation is not None and initiation.values else float('nan')
        time=float(fr.frameValue)
        energy={k:at(v,time) for k,v in series.items()}
        denom=abs(energy['ALLIE'])
        ratio=abs(energy['ALLCD'])/denom if denom>1e-15 and math.isfinite(denom) and math.isfinite(energy['ALLCD']) else float('nan')
        values=list(dm.values())
        rows.append(dict(job=job,frame=idx,time_fraction=time,load_N=abs(sum(rd[n] for n in loads)),deflection_mm=-sum(ud[n] for n in loads)/len(loads),stress_11_MPa=sum(component(v,0) for v in ss)/len(ss),strain_11=sum(component(v,0) for v in ee)/len(ee),damage_max=max(values),damage_mean=sum(values)/len(values),delamination_fraction=sum(v>=0.95 for v in values)/len(values),damage_init_max=crit,ALLIE_Nmm=energy['ALLIE'],ALLCD_Nmm=energy['ALLCD'],ALLSE_Nmm=energy['ALLSE'],ALLWK_Nmm=energy['ALLWK'],regularization_ratio=ratio))
        last_map=[dict(job=job,element=e,x_mm=xyz[0],y_mm=xyz[1],sdeg=dm[e]) for e,xyz in mesh['centers'].items()]
    if len(rows)<3:raise RuntimeError('Too few output frames')
    return rows,last_map,list(k for k,v in series.items() if v)

def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def status():
    ok=True
    for job in JOBS:
        inp=D/(job+'.inp');sta=D/(job+'.sta');odb=D/(job+'.odb')
        complete=sta.is_file() and 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in sta.read_text(errors='ignore').upper()
        print('%s: input=%s ODB=%s successful=%s'%(job,inp.is_file(),odb.is_file(),complete))
        ok &= inp.is_file() and odb.is_file() and complete
    return bool(ok)

def selftest():
    assert abs(at([(0,0),(1,10)],0.3)-3)<1e-9
    assert math.isnan(at([],0))
    class MockRepo:
        def __init__(self):self.data={'SDEG':'ok'}
        def keys(self):return list(self.data)
        def __getitem__(self,key):return self.data[key]
    assert repository_item(MockRepo(),'SDEG')=='ok'
    assert repository_item(MockRepo(),'DMICRT') is None
    print('SELFTEST PASS: interpolation and Abaqus Repository access; no ODB opened')

def inspect():
    if not status():raise RuntimeError('Both complete .inp, .sta and .odb sets required in '+str(D))
    try:from odbAccess import openOdb
    except ImportError:raise RuntimeError('Use Abaqus Python for ODB inspection')
    for job in JOBS:
        odb=openOdb(path=str(D/(job+'.odb')),readOnly=True)
        try:
            if 'BENDING' not in odb.steps.keys():raise RuntimeError('BENDING step not found in '+job)
            step=odb.steps['BENDING']
            frames=step.frames
            if len(frames)<2:raise RuntimeError('Too few frames in '+job)
            keys=list(frames[-1].fieldOutputs.keys())
            energy_keys=[k for k in ('ALLIE','ALLCD','ALLSE','ALLWK') if history_series(step,k)]
            print('%s: frames=%d fields=%s history=%s'%(job,len(frames),','.join(keys),','.join(energy_keys)))
            missing=[k for k in ('U','RF','S','LE','SDEG') if k not in keys]
            if missing:raise RuntimeError('%s missing ODB field output: %s'%(job,','.join(missing)))
            if not all(k in energy_keys for k in ('ALLIE','ALLCD')):
                print('WARNING: missing ALLIE or ALLCD history in '+job+'; energy ratio will be unavailable')
        finally:odb.close()
    print('INSPECT PASS: required ODB field outputs are present')

def extract():
    if not status():raise RuntimeError('Both complete .inp, .sta and .odb sets required in '+str(D))
    if EX.exists() and any(EX.iterdir()):raise RuntimeError('Export folder protected: '+str(EX)+'; rename existing folder before re-export')
    try:from odbAccess import openOdb
    except ImportError:raise RuntimeError('Use Abaqus Python for ODB extraction')
    EX.mkdir(exist_ok=True)
    summary={}
    for job in JOBS:
        mesh=read_mesh(D/(job+'.inp'))
        odb=openOdb(path=str(D/(job+'.odb')),readOnly=True)
        try:rows,spatial,energy_keys=rows_export(odb,mesh,job)
        finally:odb.close()
        writecsv(EX/(job+'_history.csv'),rows)
        writecsv(EX/(job+'_damage_final.csv'),spatial)
        summary[job]=dict(frames=len(rows),sample_solid_element=mesh['sample'],cohesive_count=mesh['n_cohesive'],energy_history_keys=energy_keys,final_regularization_ratio=rows[-1]['regularization_ratio'],max_regularization_ratio=max((r['regularization_ratio'] for r in rows if math.isfinite(r['regularization_ratio'])),default=float('nan')),final_damage_max=rows[-1]['damage_max'],final_delamination_fraction=rows[-1]['delamination_fraction'],final_load_N=rows[-1]['load_N'])
        print('%s: %d frames, final damage %.4f, max |ALLCD/ALLIE| %.6g'%(job,len(rows),rows[-1]['damage_max'],summary[job]['max_regularization_ratio']))
    (EX/'H5C9I_D1_visco_export_summary.json').write_text(json.dumps(summary,indent=2))
    print('EXPORT PASS:',EX)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','status','inspect','extract']);a=p.parse_args()
    try:
        if a.stage=='selftest':selftest()
        elif a.stage=='status':sys.exit(0 if status() else 2)
        elif a.stage=='inspect':inspect()
        else:extract()
    except Exception as exc:print('NOT READY:',str(exc));sys.exit(2)
