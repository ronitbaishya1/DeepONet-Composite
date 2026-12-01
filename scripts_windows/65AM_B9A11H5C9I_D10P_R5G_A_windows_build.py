from __future__ import print_function
"""R5G-A: replace EVERY R5B X-Y oracle amplitude using Mac surrogate predictions.
Abaqus input generation only; does not change or delete the R5B source model.
Uses only Python stdlib, runnable with `abaqus python` on Windows.
"""
import argparse,csv,hashlib,json,math,re
from pathlib import Path
TAG='H5C9I_D10P_R5G_A'
SOURCE='H5C9I_D10P_R5B_FE_LEFT_XY_ORACLE_045.inp'

def need(cond,msg):
    if not cond:raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def getinput(root,case):
    prefix='R5G_A_'+case+'_XY_AFFINE'
    inp=root/'results'/TAG/'handoff'/(prefix+'_U.csv')
    mpath=root/'results'/TAG/'handoff'/(prefix+'_manifest.json')
    for p in (inp,mpath):need(p.is_file(),'Missing handoff from Mac: '+str(p))
    m=json.loads(mpath.read_text())
    need(m.get('case')==case and m.get('target_full_field_U_used_to_build') is False,'Handoff provenance invalid')
    need(sha(inp)==m['output_sha256'],'Handoff checksum mismatch')
    frames={};time={};nodes=set()
    with inp.open(newline='') as f:
        for row in csv.DictReader(f):
            k=int(row['frame']);nid=int(row['node_label']);key=(k,nid)
            need(key not in frames,'Duplicate frame/node '+str(key))
            u=tuple(float(row[x]) for x in ('U1_mm','U2_mm','U3_mm'))
            need(all(math.isfinite(q) for q in u),'Invalid displacement '+str(key))
            frames[key]=u;nodes.add(nid)
            t=float(row['time_s']);d=float(row['imposed_displacement_mm'])
            if k in time:need(abs(time[k][0]-t)<1e-8 and abs(time[k][1]-d)<1e-8,'Time mismatch')
            else:time[k]=(t,d)
    need(len(nodes)==300 and len(time)==m['frames'] and len(frames)==len(time)*300,'Incomplete handoff geometry')
    need(sorted(time)==list(range(len(time))) and time[0][0]==0.,'Expected contiguous time frames from zero')
    need(all(time[i+1][0]>time[i][0] for i in range(len(time)-1)),'Bad time sequence')
    return m,frames,time,nodes

def geometry(source):
    lines=source.splitlines()
    labels=set(); elems={'C3D8I':0,'COH3D8':0};nodes={}
    mode=''
    for s in lines:
        st=s.strip()
        if st.startswith('*'):
            mode=('NODE' if st.upper()=='*NODE' else 'C3D8I' if st.upper()=='*ELEMENT, TYPE=C3D8I' else
                  'COH3D8' if st.upper()=='*ELEMENT, TYPE=COH3D8' else '')
            continue
        if not st or st.startswith('**'):continue
        if mode=='NODE':
            a=[p.strip() for p in st.split(',')]
            if len(a)>=4:nodes[int(a[0])]=tuple(float(x) for x in a[1:4])
        if mode in elems:elems[mode]+=1
    candidates={n for n,(x,y,z) in nodes.items() if (abs(x-3.5)<1e-7 or abs(x-9.)<1e-7 or abs(y-3.)<1e-7)
                and 3.5-1e-7<=x<=9+1e-7 and y<=3+1e-7}
    need(len(candidates)==300 and elems=={'C3D8I':1584,'COH3D8':132},'Unexpected X-Y template topology: '+str(elems))
    return candidates,elems

def transform(root,case,write):
    path=root/'H5C9I_D10P_R5B_MODELS'/SOURCE
    need(path.is_file(),'R5B X-Y template missing. This was generated in R5B: '+str(path))
    original=path.read_text(errors='replace'); correct,elems=geometry(original)
    m,fields,times,cutnodes=getinput(root,case)
    need(cutnodes==correct,'Cut labels do not match original Abaqus geometry')
    need(m['cut_nodes']==300 and m['amplitude_curves']==900,'Bad Mac boundary manifest')
    lines=original.splitlines(); out=[]; amp=0; changed=False; dynamic=False; i=0
    while i<len(lines):
        line=lines[i]; upper=line.upper().strip()
        if upper.startswith('**') and any(k in upper for k in ('ORACLE','R5B','FULL-FEM')):
            i+=1;continue
        if upper.startswith('*AMPLITUDE,') and 'R5BXY_N' in upper:
            found=re.search(r'R5BXY_N(\d+)_U([123])',line,re.I)
            need(found is not None,'Cannot interpret R5B amplitude '+line)
            n=int(found.group(1));dof=int(found.group(2));need(n in cutnodes,'Unexpected R5B amplitude label')
            out.append(re.sub('R5BXY_N','R5GA_N',line,flags=re.I))
            for frame in sorted(times):
                val=fields[(frame,n)][dof-1]
                # one pair per line (Abaqus supports one or up to four pairs per line)
                out.append('%.12g, %.12g'%(times[frame][0],val))
            i+=1
            while i<len(lines) and not lines[i].strip().startswith('*'):i+=1
            amp+=1;continue
        if upper=='*ELASTIC, TYPE=ENGINEERING CONSTANTS':
            need(not changed,'Multiple ply engineering constants definitions')
            out.append(line)
            one=[float(t) for t in lines[i+1].split(',') if t.strip()]
            two=[float(t) for t in lines[i+2].split(',') if t.strip()]
            need(len(one)==8 and len(two)==1,'Unexpected engineering constants layout')
            need(abs(one[0]-22620.)<1e-4 and abs(one[7]-3100.)<1e-4,'Source E1/G13 constants changed')
            one[0]=float(m['target_input_E1_MPa']);one[7]=float(m['target_input_G13_MPa'])
            out.append(', '.join('%.12g'%v for v in one));out.append('%.12g'%two[0]);changed=True;i+=3;continue
        if upper=='*DYNAMIC, EXPLICIT':
            need(not dynamic,'Unexpected multiple dynamic steps')
            out.append(line);out.append(', %.12g'%times[max(times)][0]);dynamic=True;i+=2;continue
        if upper.startswith('*STEP, NAME='):
            out.append('*STEP, NAME=R5GA_XY_SURROGATE_FE, NLGEOM=YES');i+=1;continue
        if upper=='*HEADING':
            out.extend(['*HEADING','R5G-A X-Y local FEM driven entirely by AFFINE boundary prediction']);i+=2;continue
        if 'R5BXY_N' in line:line=re.sub('R5BXY_N','R5GA_N',line,flags=re.I)
        out.append(line);i+=1
    need(changed and dynamic and amp==900,'Not all 900 oracle amplitudes replaced: '+str(amp))
    need(original.count('*AMPLITUDE, NAME=R5BXY_N')==900,'R5B template format unexpected')
    new='\n'.join(['** R5G-A one-way surrogate boundary, no target full-field oracle U used.']+out)+'\n'
    need('R5BXY_N' not in new,'Leftover old oracle boundary definition')
    need(new.count('*AMPLITUDE, NAME=R5GA_N')==900,'Missing surrogate amplitudes')
    need(new.count('AMPLITUDE=R5GA_N')==900,'Missing surrogate boundary references')
    name='H5C9I_D10P_R5G_A_'+case+'_XY_AFFINE_045'
    target=root/'H5C9I_D10P_R5G_A_MODELS'/(name+'.inp')
    if write:
        target.parent.mkdir(parents=True,exist_ok=True);target.write_text(new)
        summary=dict(case=case,job=name,source_template=SOURCE,source_sha256=sha(path),
                     handoff_sha256=m['output_sha256'],output_inp_sha256=sha(target),
                     E1_MPa=m['target_input_E1_MPa'],G13_MPa=m['target_input_G13_MPa'],
                     solid_elements=1584,cohesive_elements=132,boundary_nodes=300,amplitudes=900,
                     frames=len(times),end_time_s=times[max(times)][0],
                     target_U_oracle_used=False,scope='ONE-WAY surrogate-driven local FEM, NOT two-way FE-NO')
        dest=root/'results'/TAG/'summaries';dest.mkdir(parents=True,exist_ok=True)
        (dest/('R5G_A_'+case+'_build.json')).write_text(json.dumps(summary,indent=2))
        print('BUILT',target);print(json.dumps(summary,indent=2))
    else:
        need(target.exists(),'Build the generated model first')
        need(target.read_text()==new,'Generated Abaqus model does not match the handoff and template')
        print('VERIFY PASS; all 900 amplitudes are replaced; E1/G13 updated for case',case)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','inspect','build','verify'],required=True)
    p.add_argument('--root',default='.');p.add_argument('--case',default='K11');a=p.parse_args()
    root=Path(a.root).resolve()
    if a.stage=='selftest':
        src=root/'H5C9I_D10P_R5B_MODELS'/SOURCE
        need(src.exists(),'Original R5B X-Y input missing')
        co,em=geometry(src.read_text(errors='replace'))
        print('SELFTEST PASS: R5B X-Y template',len(co),'cut nodes',em)
    elif a.stage=='inspect':
        m,f,t,n=getinput(root,a.case);print('HANDOFF PASS',a.case,len(n),'nodes',len(t),'frames',len(f),'rows')
        src=root/'H5C9I_D10P_R5B_MODELS'/SOURCE;g,_=geometry(src.read_text(errors='replace'))
        need(n==g,'Handoff labels mismatch');print('GEOMETRY PASS')
    else:transform(root,a.case,a.stage=='build')
