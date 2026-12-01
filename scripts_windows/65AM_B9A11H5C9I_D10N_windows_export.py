from __future__ import print_function
import argparse, bisect, csv, json, math, re
from pathlib import Path

TAG='H5C9I_D10N'
STEP='D10N_EXPLICIT_HOLD'
CASES={'nx144_T030_H034':(144,.034)}
ENERGIES=('ALLIE','ALLKE','ALLAE','ALLSE','ALLWK','ALLVD','ALLFD','ALLPW','ALLCW','ALLMW','ETOTAL')

def fail(s):raise RuntimeError(s)
def path_for(root,case):
    job=TAG+'_'+case+'_050'
    return job,root/(TAG+'_MODELS')/(job+'.inp'),root/'results'/TAG/'solver'/(job+'.odb')
def mesh(inp,nx):
    if not inp.is_file():fail('Missing INP: '+str(inp))
    lines=inp.read_text().splitlines()
    nodes={};sets={};reading=False;done=False
    for i,s in enumerate(lines):
        s=s.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            if s.upper()=='*NODE' and not done:
                reading=True;continue
            if reading: done=True
            reading=False
            match=re.match(r'^\*NSET,\s*NSET=(RP_(?:LEFT|LOAD|RIGHT))\s*$',s,re.I)
            if match:
                for nxt in lines[i+1:]:
                    if nxt.strip() and not nxt.lstrip().startswith('**'):
                        sets[match.group(1).upper()]=int(nxt.split(',')[0]);break
            continue
        if reading:
            p=[q.strip() for q in s.split(',')]
            if len(p)!=4:fail('Bad beam node '+s)
            nodes[int(p[0])]=tuple(float(v) for v in p[1:])
    if len(nodes)!=(nx+1)*90:fail('Unexpected beam node count '+str(len(nodes)))
    if set(sets)!=set(('RP_LEFT','RP_LOAD','RP_RIGHT')):fail('Missing rigid reference points')
    wanted={}
    for z in (0.,8.):
        ids=[k for k,xyz in nodes.items() if all(abs(v-w)<1e-7 for v,w in zip(xyz,(12.,4.,z)))]
        if len(ids)!=1:fail('Cannot find top edge node for z='+str(z))
        wanted[int(z)]=ids[0]
    return nodes,sets,wanted

def series_at(data,t):
    if not data:return None
    times=[v[0] for v in data]
    k=bisect.bisect_left(times,t)
    if k==0:return float(data[0][1]) if abs(t-times[0])<1e-6 else None
    if k>=len(data):return float(data[-1][1]) if abs(t-times[-1])<1e-6 else None
    a,b=data[k-1],data[k]
    if abs(b[0]-a[0])<1e-15:return float(b[1])
    w=(t-a[0])/(b[0]-a[0]);return float(a[1])*(1-w)+float(b[1])*w

def histories(step):
    eoptions=[];noptions=[]
    for k in step.historyRegions.keys():
        reg=step.historyRegions[k];keys=set(reg.historyOutputs.keys())
        if 'ALLKE' in keys and 'ALLIE' in keys and 'ALLWK' in keys and 'ETOTAL' in keys:
            eoptions.append((str(k),reg,len(keys & set(ENERGIES))))
        if 'U2' in keys and 'RF2' in keys:noptions.append((str(k),reg))
    if not eoptions:fail('Whole-model energy history missing ALLKE/ALLIE/ALLWK/ETOTAL')
    if len(noptions)!=1:fail('Expected one load RP U2/RF2 history region, got '+str([x[0] for x in noptions]))
    eoptions.sort(key=lambda t:t[2],reverse=True)
    er=eoptions[0][1];nr=noptions[0][1]
    ed={k:[(float(x),float(y)) for x,y in er.historyOutputs[k].data]
        for k in ENERGIES if k in er.historyOutputs.keys()}
    nd={k:[(float(x),float(y)) for x,y in nr.historyOutputs[k].data] for k in ('U2','RF2')}
    return eoptions[0][0],noptions[0][0],ed,nd

def samples(frame,beam_nodes,sets,wanted):
    ff=frame.fieldOutputs;keys=ff.keys()
    ans={'U3_top_z0_mm':None,'U3_top_z8_mm':None,'U3_width_even_mm':None,
         'max_abs_U3_beam_mm':None,'max_CPRESS_MPa':None,'positive_CPRESS_nodes':0,
         'RF2_left_N':None,'RF2_right_N':None,'RF2_load_N':None,'RF2_sum_N':None}
    if 'U' in keys:
        beamU3=[];edge={}
        for v in ff['U'].values:
            if v.nodeLabel in beam_nodes:
                beamU3.append(abs(float(v.data[2])))
                if v.nodeLabel in wanted.values():edge[v.nodeLabel]=float(v.data[2])
        if beamU3:ans['max_abs_U3_beam_mm']=max(beamU3)
        if len(edge)==2:
            ans['U3_top_z0_mm']=edge[wanted[0]];ans['U3_top_z8_mm']=edge[wanted[8]]
            ans['U3_width_even_mm']=.5*(edge[wanted[0]]+edge[wanted[8]])
    if 'RF' in keys:
        rp={v.nodeLabel:float(v.data[1]) for v in ff['RF'].values if v.nodeLabel in sets.values()}
        if all(k in rp for k in sets.values()):
            for role,key in [('LEFT','RF2_left_N'),('RIGHT','RF2_right_N'),('LOAD','RF2_load_N')]:
                ans[key]=rp[sets['RP_'+role]]
            ans['RF2_sum_N']=sum(rp[k] for k in sets.values())
    pressures={}
    for k in keys:
        if not str(k).upper().startswith('CPRESS'):continue
        for v in ff[k].values:
            n=getattr(v,'nodeLabel',None)
            if n not in beam_nodes:continue
            try:q=float(v.data)
            except (TypeError,ValueError,OverflowError):continue
            if math.isfinite(q) and 0<q<1e20:pressures[n]=max(pressures.get(n,0.),q)
    if pressures:
        ans['max_CPRESS_MPa']=max(pressures.values())
        ans['positive_CPRESS_nodes']=len(pressures)
    return ans

def csv_write(path,rows):
    if not rows:fail('No rows to write')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0].keys()));wr.writeheader();wr.writerows(rows)

def export_case(root,case,stage):
    nx,period=CASES[case]
    job,inp,odbpath=path_for(root,case)
    beam,sets,wanted=mesh(inp,nx)
    if stage=='selftest':
        print('SELFTEST PASS',job,'beam nodes',len(beam),'RPs',sets,'ODB exists',odbpath.is_file());return
    if not odbpath.is_file():fail('Missing ODB: '+str(odbpath))
    from odbAccess import openOdb
    odb=openOdb(path=str(odbpath),readOnly=True)
    try:
        if STEP not in odb.steps.keys():fail('Expected step '+STEP)
        step=odb.steps[STEP];frames=step.frames
        if not frames:fail('No field frames')
        ename,nname,energy,node=histories(step)
        print('INSPECT',job,'field frames',len(frames),'end time',frames[-1].frameValue,
              'energy region',ename,'node region',nname,'energy vars',sorted(energy))
        if stage=='inspect':return
        if abs(float(frames[-1].frameValue)-period)>max(1e-6,period/10000.):
            fail('ODB incomplete: final time '+str(frames[-1].frameValue))
        tvalues=[t for t,v in energy['ALLIE']]
        rows=[]
        for t in tvalues:
            u=series_at(node['U2'],t);force=series_at(node['RF2'],t)
            row={'time_s':t,'imposed_displacement_mm':u,'force_N':abs(force) if force is not None else None,
                 'signed_load_RF2_N':force}
            for name in ENERGIES:row[name]=series_at(energy.get(name),t)
            if row['ALLIE'] is not None and row['ALLIE']>1e-10 and row['ALLKE'] is not None:
                row['KE_over_IE_pct']=100.*row['ALLKE']/row['ALLIE']
            else:row['KE_over_IE_pct']=None
            if row['ALLWK'] is not None and row['ETOTAL'] is not None and abs(row['ALLWK'])>1e-10:
                row['ETOTAL_over_WK_pct']=100.*abs(row['ETOTAL'])/abs(row['ALLWK'])
            else:row['ETOTAL_over_WK_pct']=None
            rows.append(row)
        if abs(float(rows[-1]['imposed_displacement_mm'])+0.05)>0.001:
            fail('Final imposed U2 not -0.05 mm; check BC, amplitude, history')
        if rows[-1]['force_N'] is None or rows[-1]['force_N']<1e-3:fail('No reaction force')
        fs=[]
        for frame in frames:
            data={'time_s':float(frame.frameValue)}
            data.update(samples(frame,beam,sets,wanted))
            fs.append(data)
        if not fs[-1] or fs[-1]['RF2_sum_N'] is None:
            fail('Final frame lacks all three reference point reactions')
        if fs[-1]['positive_CPRESS_nodes']<1:
            fail('Final frame has no positive beam CPRESS: verify contact field output')
        final=rows[-1];tail=[r for r in rows if r['imposed_displacement_mm'] is not None and abs(r['imposed_displacement_mm'])>=0.01]
        maxke=max((r['KE_over_IE_pct'] for r in tail if r['KE_over_IE_pct'] is not None),default=None)
        # ETOTAL relative to final work is better behaved than ETOTAL / near-zero initial work.
        end_wk=abs(final['ALLWK'])
        maxenergy=max((abs(r['ETOTAL']) for r in tail if r['ETOTAL'] is not None),default=None)
        finaler=100.*abs(final['ETOTAL'])/end_wk if end_wk>1e-10 else None
        summary={'case':case,'job':job,'nx':nx,'period_s':period,
           'source':'Actual Abaqus/Explicit ODB; not a surrogate or simulated output',
           'energy_region':ename,'load_history_region':nname,
           'energy_available':sorted(energy),'history_samples':len(rows),'field_frames':len(fs),
           'final':final,'final_fields':fs[-1],
           'max_KE_over_IE_pct_after_0p01mm':maxke,
           'final_ETOTAL_over_final_WK_pct':finaler,
           'max_abs_ETOTAL_over_final_WK_pct_after_0p01mm':100.*maxenergy/end_wk if maxenergy is not None and end_wk>1e-10 else None,
           'warning':'Approximate density assumptions; no damage and no mass scaling; verify quasi-static and rate/mesh convergence'}
        out=root/'results'/TAG
        csv_write(out/'csv'/(job+'_history.csv'),rows)
        csv_write(out/'csv'/(job+'_field.csv'),fs)
        p=out/'summaries'/(job+'_audit.json');p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(summary,indent=2))
        print('EXTRACT PASS',job,'F',round(final['force_N'],5),'KE/IE max',maxke,'ETOTAL %',finaler)
    finally:odb.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='.')
    p.add_argument('--stage',required=True,choices=['selftest','inspect','extract'])
    p.add_argument('--cases',default='nx144_T030_H034')
    a=p.parse_args();cases=[x.strip() for x in a.cases.split(',') if x.strip()]
    if not cases or any(c not in CASES for c in cases):fail('Cases: '+','.join(CASES))
    for case in cases:export_case(Path(a.root).resolve(),case,a.stage)

if __name__=='__main__': main()
