from __future__ import print_function
import argparse, bisect, csv, json, math, re, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'H5C9I_D9_MESH'
OUT=ROOT/'H5C9I_D9_exports'
JOBS=['H5C9I_D9_nx%d_%s'%(nx,mu) for nx in (48,96) for mu in ('1e-5','3e-5','1e-4')]
STEPS=['PRELOAD','POSTPEAK']

def mesh_info(inp):
    nodes,solids,cohs,sets={},{},{},{};section=''
    for line in inp.read_text().splitlines():
        x=line.strip()
        if not x or x.startswith('**'):continue
        if x.startswith('*'):
            key=x.upper()
            if key.startswith('*NODE,') or key=='*NODE':section='NODE'
            elif key.startswith('*ELEMENT, TYPE=C3D8R'):section='SOLID'
            elif key.startswith('*ELEMENT, TYPE=COH3D8'):section='COH'
            elif key.startswith('*NSET,'):
                match=re.search(r'NSET\s*=\s*([^,\s]+)',key)
                section=('NSET:'+match.group(1)) if match else ''
            else:section=''
            continue
        a=[z.strip() for z in x.split(',') if z.strip()]
        if section=='NODE':nodes[int(a[0])]=tuple(float(z) for z in a[1:4])
        elif section=='SOLID':solids[int(a[0])]=[int(z) for z in a[1:]]
        elif section=='COH':cohs[int(a[0])]=[int(z) for z in a[1:]]
        elif section.startswith('NSET:'):sets.setdefault(section[5:],[]).extend(int(z) for z in a)
    if not nodes or not solids or not cohs or not sets.get('LOAD_NODES'):raise RuntimeError('Mesh / LOAD_NODES missing')
    v=list(nodes.values()); x0=(min(n[0] for n in v)+max(n[0] for n in v))/2;y0=(min(n[1] for n in v)+max(n[1] for n in v))/2;zmax=max(n[2] for n in v)
    def center(ids):return tuple(sum(nodes[n][j] for n in ids)/len(ids) for j in range(3))
    sample=min(solids, key=lambda e: abs(center(solids[e])[0]-x0)+abs(center(solids[e])[1]-y0)+2*abs(center(solids[e])[2]-zmax))
    return {'load_nodes':sets['LOAD_NODES'],'sample':sample,'cohesive':{e:center(ids) for e,ids in cohs.items()},'n_cohesive':len(cohs)}

def value_component(v,i):
    d=v.data
    try:return float(d[i])
    except (IndexError,TypeError):return float(d)

def scalar(v):
    d=v.data
    try:return float(d[0])
    except (IndexError,TypeError):return float(d)

def repo_find(repo,name):
    # Abaqus Repository is not a Python dict: .get() is invalid.
    return repo[name] if name in repo.keys() else None

def history(step,key):
    records=[]
    for rname in step.historyRegions.keys():
        r=step.historyRegions[rname]
        for oname in r.historyOutputs.keys():
            if str(oname).upper()==key:
                records.append((rname,[(float(t),float(v)) for t,v in r.historyOutputs[oname].data]))
    if not records:return []
    records.sort(key=lambda x:(0 if 'ASSEMBLY' in x[0].upper() or 'WHOLE' in x[0].upper() else 1,-len(x[1])))
    return records[0][1]

def sample_history(series,t):
    if not series:return float('nan')
    ts=[x[0] for x in series]; j=bisect.bisect_left(ts,t)
    if j==0:return series[0][1]
    if j==len(series):return series[-1][1]
    a,b=series[j-1],series[j]
    return a[1]+(b[1]-a[1])*(t-a[0])/(b[0]-a[0]) if b[0]>a[0] else b[1]

def field_max(fr,key):
    v=repo_find(fr.fieldOutputs,key)
    if v is None or not v.values:return float('nan')
    return max(max(float(z) for z in q.data) if hasattr(q.data,'__len__') else float(q.data) for q in v.values)

def check_status(verbose=True, jobs=None):
    jobs = JOBS if jobs is None else jobs
    all_good=True
    for j in jobs:
        inp=DATA/(j+'.inp');odb=DATA/(j+'.odb');sta=DATA/(j+'.sta')
        ok=inp.is_file() and odb.is_file() and sta.is_file() and 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in sta.read_text(errors='ignore').upper()
        if verbose:print(j+': input=%s ODB=%s successful=%s'%(inp.is_file(),odb.is_file(),ok))
        all_good=all_good and ok
    return all_good

def inspect(jobs=None):
    jobs = JOBS if jobs is None else jobs
    if not check_status(jobs=jobs):raise RuntimeError('Three successful .odb/.sta/.inp sets required')
    from odbAccess import openOdb
    for job in jobs:
        odb=openOdb(path=str(DATA/(job+'.odb')),readOnly=True)
        try:
            for name in STEPS:
                if name not in odb.steps.keys():raise RuntimeError('%s missing step %s'%(job,name))
                frames=odb.steps[name].frames
                if len(frames)<2:raise RuntimeError(job+' '+name+' has <2 frames')
                fields=list(frames[-1].fieldOutputs.keys())
                for key in ('U','RF','S','LE','SDEG'):
                    if key not in fields:raise RuntimeError(job+' '+name+' missing '+key)
                print(job,name,'frames',len(frames),'damage initiation',','.join(k for k in ('QUADSCRT','DMICRT') if k in fields) or 'NOT OUTPUT')
        finally:odb.close()
    print('INSPECT PASS: all step frames and primary fields available')

def export_job(job):
    from odbAccess import openOdb
    mesh=mesh_info(DATA/(job+'.inp'))
    odb=openOdb(path=str(DATA/(job+'.odb')),readOnly=True)
    rows=[];damage_map=[];previous_global_time=-1
    try:
        for step_name,offset in [('PRELOAD',0.),('POSTPEAK',0.96)]:
            step=odb.steps[step_name]
            energies={key:history(step,key) for key in ('ALLIE','ALLCD','ALLSE','ALLWK')}
            if not all(energies[k] for k in ('ALLIE','ALLCD')):
                raise RuntimeError(job+' '+step_name+' missing required ALLIE/ALLCD history')
            for fi,fr in enumerate(step.frames):
                if fi==0:continue
                uv={int(v.nodeLabel):value_component(v,2) for v in fr.fieldOutputs['U'].values}
                rv={int(v.nodeLabel):value_component(v,2) for v in fr.fieldOutputs['RF'].values}
                load_nodes=mesh['load_nodes']
                if not all(n in uv and n in rv for n in load_nodes):raise RuntimeError('LOAD_NODES missing in '+job+' '+step_name)
                ss=[v for v in fr.fieldOutputs['S'].values if int(v.elementLabel)==mesh['sample']]
                es=[v for v in fr.fieldOutputs['LE'].values if int(v.elementLabel)==mesh['sample']]
                if not ss or not es:raise RuntimeError('Selected solid S/LE sample missing')
                sdeg=repo_find(fr.fieldOutputs,'SDEG')
                if sdeg is None:raise RuntimeError('SDEG missing')
                damage={int(v.elementLabel):scalar(v) for v in sdeg.values}
                if not all(e in damage for e in mesh['cohesive']):raise RuntimeError('Some cohesive elements have no SDEG')
                inst=field_max(fr,'QUADSCRT')
                if not math.isfinite(inst):inst=field_max(fr,'DMICRT')
                t=float(fr.frameValue)
                glob=t+offset
                if glob<=previous_global_time+1.e-10:continue
                previous_global_time=glob
                en={key:sample_history(energies[key],t) for key in energies}
                ratio=abs(en['ALLCD'])/abs(en['ALLIE']) if math.isfinite(en['ALLIE']) and abs(en['ALLIE'])>1.e-12 else float('nan')
                dg=list(damage.values())
                rows.append({'job':job,'step':step_name,'frame':fi,'global_time':glob,'deflection_mm':-sum(uv[n] for n in load_nodes)/len(load_nodes),
                    'load_N':abs(sum(rv[n] for n in load_nodes)), 'stress_11_MPa':sum(value_component(v,0) for v in ss)/len(ss),
                    'strain_11':sum(value_component(v,0) for v in es)/len(es),'damage_max':max(dg),'damage_mean':sum(dg)/len(dg),
                    'delamination_fraction':sum(z>=0.95 for z in dg)/len(dg),'damage_init_max':inst,
                    'ALLIE_Nmm':en['ALLIE'],'ALLCD_Nmm':en['ALLCD'],'ALLSE_Nmm':en['ALLSE'],'ALLWK_Nmm':en['ALLWK'],'regularization_ratio':ratio})
                damage_map=[{'job':job,'element':e,'x_mm':c[0],'y_mm':c[1],'sdeg':damage[e]} for e,c in mesh['cohesive'].items()]
    finally:odb.close()
    if not any(r['step']=='POSTPEAK' for r in rows):raise RuntimeError('No POSTPEAK results')
    return rows,damage_map,mesh

def write_csv(f,rows):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def extract(jobs=None):
    jobs = JOBS if jobs is None else jobs
    inspect(jobs)
    for j in jobs:
        for suffix in ('_history.csv', '_damage_final.csv'):
            if (OUT/(j+suffix)).exists():
                raise RuntimeError('Protected existing output: '+str(OUT/(j+suffix)))
    all_results={}
    from odbAccess import openOdb
    for j in jobs:
        rows,spatial,mesh=export_job(j)
        all_results[j]=(rows,spatial,mesh)
    OUT.mkdir(exist_ok=True)
    meta={}
    for j,(rows,spatial,mesh) in all_results.items():
        write_csv(OUT/(j+'_history.csv'),rows)
        write_csv(OUT/(j+'_damage_final.csv'),spatial)
        post=[r for r in rows if r['step']=='POSTPEAK']
        meta[j]={'frames':len(rows),'postpeak_frames':len(post),'cohesive_count':mesh['n_cohesive'],
                 'final_force_N':rows[-1]['load_N'],'final_degraded_fraction':rows[-1]['delamination_fraction'],
                 'final_viscous_ratio':rows[-1]['regularization_ratio'],
                 'initiation_data_present':any(math.isfinite(r['damage_init_max']) for r in rows)}
        print('EXPORT',j,'frames',len(rows),'POSTPEAK',len(post))
    existing={}
    summary=OUT/'H5C9I_D9_export_summary.json'
    if summary.exists():existing=json.loads(summary.read_text())
    existing.update(meta)
    summary.write_text(json.dumps(existing,indent=2))
    print('EXPORT PASS:',OUT)

def selftest():
    assert abs(sample_history([(0,1),(1,3)],0.5)-2)<1.e-12
    class Repo(object):
        def __init__(self):self.store={'SDEG':7}
        def keys(self):return list(self.store)
        def __getitem__(self,x):return self.store[x]
    assert repo_find(Repo(),'SDEG')==7 and repo_find(Repo(),'DMICRT') is None
    print('SELFTEST PASS: Abaqus Repository access and history interpolation')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['selftest','status','inspect','extract'],required=True)
    ap.add_argument('--case',choices=JOBS,default=None,help='Optional one job; otherwise all six')
    a=ap.parse_args()
    selected=[a.case] if a.case else JOBS
    try:
        if a.stage=='selftest':selftest()
        if a.stage=='status':sys.exit(0 if check_status(jobs=selected) else 2)
        if a.stage=='inspect':inspect(selected)
        if a.stage=='extract':extract(selected)
    except Exception as exc:print('NOT READY:',str(exc));sys.exit(2)
