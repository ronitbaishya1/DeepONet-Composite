# -*- coding: utf-8 -*-
"""H5-C9E-B: verified, multicoordinate q-boundary probes + original-NO forces.
Abaqus Python in ODBS/scripts. Sources are read-only, no 65V solver edits.
"""
from __future__ import print_function
import argparse,csv,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
HERE=ROOT/'scripts';PLAN=ROOT/'H5C9E_plan';JOBS=ROOT/'H5C9E_ODB';EXPORT=ROOT/'H5C9E_exports'
SLICES={'left_outer':(0,4),'left_inner':(4,8),'center_left':(8,13),
        'center_right':(13,18),'right_inner':(18,22),'right_outer':(22,26)}
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}
FACES={'inner_left':('left_inner','center_left'),'inner_right':('center_right','right_inner')}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def source(name,alias):
 p=HERE/name
 if not p.is_file():raise FileNotFoundError('Missing prior verified Windows helper: '+str(p))
 s=importlib.util.spec_from_file_location(alias,str(p));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def context():
 b=source('65AM_B9A3_W_reference_NO.py','c9e_b9a3')
 c=source('65AM_B9A11H5C5_B_windows_Abaqus.py','c9e_c5')
 a=source('65AM_B9A11H5C6_A_windows_original_NO.py','c9e_c6')
 if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
 p=PLAN/'H5C9E_plan.json';h=PLAN/'H5C9E_plan.sha256'
 for x in (p,h):
  if not x.is_file():raise FileNotFoundError('Copy plan files into '+str(PLAN))
 if sha(p)!=h.read_text().strip():raise RuntimeError('Plan checksum mismatch')
 plan=json.loads(p.read_text())
 d,an_sha=b.anchor()
 if plan['stage']!='H5-C9E-A-interface-energy-data-plan' or an_sha!=plan['original_65V_anchor_sha256']:
  raise RuntimeError('Wrong H5-C9E plan or anchor')
 if len(plan['cases'])!=24:raise RuntimeError('Expected 24 cases')
 with np.load(str(b.ANCHOR),allow_pickle=False) as z:
  q=np.asarray(z['q'],float);sc=np.asarray(z['c_scale'],float);fs=np.asarray(z['force_scale'],float)
 if q.shape!=(26,) or sc.shape!=(26,) or fs.shape!=(26,) or (sc<=0).any():raise RuntimeError('Invalid anchor scales')
 qa,sca,material,saved,anchorhash,_=a.load()
 if anchorhash!=an_sha or not np.allclose(q,qa) or not np.allclose(sc,sca):raise RuntimeError('Original NO/FE anchor mismatch')
 for reg in PAIRS:
  if not (b.INP_DIR/('B9A3_'+reg+'.inp')).is_file():raise FileNotFoundError('Missing prior Abaqus region input')
 # Same original NO force-head and PCA mapping as converged 65V.
 baseline=a.evaluate(q,sc,material)
 flat=np.concatenate([baseline[face] for face in ('left_outer','left_inner','center_left','center_right','right_inner','right_outer')])
 if np.max(np.abs(flat-saved))>.02:
  raise RuntimeError('STOP: original NO no longer reproduces 65V anchor (N gap='+str(float(np.max(abs(flat-saved))))+')')
 for case in plan['cases']:
  if tuple(case['q_indices_0based'])!=PAIRS[case['region']] or max(abs(x) for x in case['normalized_shifts'])>.05:
   raise RuntimeError('Invalid modes or amplitudes')
 if len(set(c['job'] for c in plan['cases']))!=24:raise RuntimeError('Duplicate job')
 return b,c,a,d,q,sc,fs,material,saved,plan,sha(p)

def target_and_patch(b,d,sc,region,indices,shifts,lines):
 """Rebuild BOTH modal displacement shifts from the original B9A3 BC, once."""
 desc=b.grid(d,region)
 target={f:np.asarray(d[f]['u'],float).copy() for f in desc['interfaces']}
 for qi,s in zip(indices,shifts):
  face=next((f for f,(lo,hi) in SLICES.items() if lo<=qi<hi),None)
  if face not in desc['interfaces']:raise RuntimeError('Mode not in this region: '+str(qi))
  mode=qi-SLICES[face][0]
  delta=(s*sc[qi]*np.asarray(d[face]['basis'][:,mode],float)).reshape(112,3)
  target[face]+=delta
 # Faces have 112 PCA grid points each, 224 unique boundary labels.
 ix={}
 for side,face in (('left',desc['interfaces'][0]),('right',desc['interfaces'][1])):
  for i,pair in enumerate(desc['map']):
   j=int(pair[0 if side=='left' else 1]);lab=int(desc['faces'][side][i])
   if lab in ix:raise RuntimeError('Duplicate boundary node')
   ix[lab]=(face,j)
 if len(ix)!=224:raise RuntimeError('Unexpected boundary mapping')
 starts=[i for i,line in enumerate(lines) if line.strip().upper()=='*BOUNDARY']
 if len(starts)!=1:raise RuntimeError('Expected single BOUNDARY block')
 st=starts[0]+1;en=next((i for i in range(st,len(lines)) if lines[i].lstrip().startswith('*')),None)
 if en is None:raise RuntimeError('Boundary block not closed')
 out=list(lines);seen=set()
 for i in range(st,en):
  if not lines[i].strip() or lines[i].lstrip().startswith('**'):continue
  cells=[v.strip() for v in lines[i].split(',')]
  if len(cells)!=4 or not cells[0].upper().startswith('BLOCK-1.') or cells[1]!=cells[2]:raise RuntimeError('Unknown BC line')
  lab=int(cells[0].split('.')[-1]);comp=int(cells[1]);value=float(cells[3])
  if comp not in (1,2,3) or lab not in ix:raise RuntimeError('Unknown BC node/comp')
  face,j=ix[lab]
  if (lab,comp) in seen:raise RuntimeError('Duplicate boundary DOF')
  seen.add((lab,comp))
  base=float(d[face]['u'][j,comp-1]);final=float(target[face][j,comp-1])
  if abs(value-base)>2.e-7:raise RuntimeError('B9A3 original BC has changed')
  out[i]='BLOCK-1.%d, %d, %d, %.12e\n'%(lab,comp,comp,final)
 if len(seen)!=672:raise RuntimeError('Expected 672 prescribed DOFs; got '+str(len(seen)))
 return out,target

def selftest():
 assert SLICES['left_inner']==(4,8) and PAIRS['inner_right']==(14,15)
 assert 4+4+5+5+4+4==26
 # Exercise 672 prescribed BC edits with two nonzero PCA coordinates.
 class Helper:
  def grid(self,d,r):
   return dict(interfaces=('left_inner','center_left'),faces={'left':list(range(1,113)),'right':list(range(113,225))},
    map=[(i,i) for i in range(112)])
 d={}
 for f,n in (('left_inner',4),('center_left',5)):
  basis=np.zeros((336,n));basis[0,0]=1.0
  d[f]=dict(u=np.zeros((112,3)),basis=basis)
 lines=['*BOUNDARY\n']+['BLOCK-1.%d, %d, %d, 0.0\n'%(i,j,j) for i in range(1,225) for j in (1,2,3)]+['*STEP\n']
 out,target=target_and_patch(Helper(),d,np.ones(26),'inner_left',(5,6),(.02,-.01),lines)
 assert len(out)==len(lines) and len(target)==2
 assert abs(target['left_inner'][0,0])<1e-12 # q5/q6 do not touch PCA mode zero
 # Explicit second test with q4, which does touch the first PCA mode.
 out,target=target_and_patch(Helper(),d,np.ones(26),'inner_left',(4,6),(.02,-.01),lines)
 assert abs(target['left_inner'][0,0]-.02)<1e-12
 print('H5-C9E-B SELFTEST PASS: 672 BC entries and combined two-mode perturbation')

def generate(ctx):
 b,c,a,d,q,sc,fs,mat,saved,plan,ph=ctx
 if JOBS.exists() and any(JOBS.iterdir()):raise RuntimeError('Protected output already exists: '+str(JOBS))
 created=[];JOBS.mkdir(parents=True,exist_ok=True)
 for case in plan['cases']:
  reg=case['region'];src=b.INP_DIR/('B9A3_'+reg+'.inp')
  lines=src.read_text(encoding='utf-8').splitlines(keepends=True)
  lines,target=target_and_patch(b,d,sc,reg,case['q_indices_0based'],case['normalized_shifts'],lines)
  inp=JOBS/(case['job']+'.inp')
  inp.write_text('** H5-C9E prospective fixed-q dataset; original B9A3 model unchanged\n'+''.join(lines),encoding='utf-8')
  created.append({'job':case['job'],'source_hash':sha(src),'input_hash':sha(inp)})
 (JOBS/'H5C9E_generation.json').write_text(json.dumps({'plan_sha256':ph,'cases':created},indent=2)+'\n')
 # Safe one-command sequential runner; skip completed jobs only with successful STA.
 batch=['@echo off','setlocal','cd /d "'+str(JOBS)+'"']
 for case in plan['cases']:
  job=case['job']
  batch += ['if exist "'+job+'.odb" (',
            '  findstr /C:"COMPLETED SUCCESSFULLY" "'+job+'.sta" >nul 2>&1',
            '  if errorlevel 1 (echo ERROR: existing failed or unverified '+job+'.odb & exit /b 1)',
            '  echo SKIP finished '+job,
            ') else (',
            '  if exist "'+job+'.lck" (echo ERROR: job locked '+job+' & exit /b 1)',
            '  call abaqus job='+job+' input='+job+'.inp cpus=4 interactive',
            '  if errorlevel 1 (echo ERROR: Abaqus exited with failure for '+job+' & exit /b 1)',
            '  findstr /C:"COMPLETED SUCCESSFULLY" "'+job+'.sta" >nul 2>&1',
            '  if errorlevel 1 (echo ERROR: no successful STA for '+job+' & exit /b 1)',
            ')']
 batch+=['echo ALL 24 JOBS VERIFIED SUCCESSFUL']
 (JOBS/'H5C9E_run_all.cmd').write_bytes(('\r\n'.join(batch)+'\r\n').encode('ascii'))
 print('GENERATED',len(created),'Abaqus inputs. RUN once from ODBS root: H5C9E_ODB\\H5C9E_run_all.cmd')

def status(ctx):
 plan=ctx[9];good=0
 for case in plan['cases']:
  job=case['job'];odb=JOBS/(job+'.odb');sta=JOBS/(job+'.sta')
  ok=odb.is_file() and sta.is_file() and 'COMPLETED SUCCESSFULLY' in sta.read_text(errors='ignore').upper()
  print(job,case['split'],'PASS' if ok else 'MISSING/FAILED');good+=int(ok)
 print(str(good)+'/24 complete')

def export(ctx):
 b,c,a,d,q,sc,fs,mat,saved,plan,ph=ctx
 mf=JOBS/'H5C9E_generation.json'
 if not mf.is_file():raise FileNotFoundError('Run generate and 24 Abaqus jobs first')
 gen=json.loads(mf.read_text());records={r['job']:r for r in gen['cases']}
 if gen['plan_sha256']!=ph or len(records)!=24:raise RuntimeError('Generation manifest differs from plan')
 if EXPORT.exists() and any(EXPORT.iterdir()):raise RuntimeError('Protected output already exists: '+str(EXPORT))
 for case in plan['cases']:
  job=case['job'];reg=case['region'];inp=JOBS/(job+'.inp');src=b.INP_DIR/('B9A3_'+reg+'.inp')
  sta=JOBS/(job+'.sta');odb=JOBS/(job+'.odb')
  if any(not x.is_file() for x in (inp,src,sta,odb)):raise RuntimeError('Missing job artifacts '+job)
  if sha(inp)!=records[job]['input_hash'] or sha(src)!=records[job]['source_hash']:
   raise RuntimeError('Input/source changed '+job)
  if 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='ignore').upper():raise RuntimeError('Abaqus failed '+job)
 for reg in PAIRS:c.memo_grid[reg]=b.grid(d,reg)
 rows=[];verified=[]
 for case in plan['cases']:
  job=case['job'];reg=case['region'];indices=case['q_indices_0based'];shifts=case['normalized_shifts']
  src=b.INP_DIR/('B9A3_'+reg+'.inp');lines=src.read_text(encoding='utf-8').splitlines(keepends=True)
  _,target=target_and_patch(b,d,sc,reg,indices,shifts,lines)
  fem,ugap,geogap=c.project_reactions(b,d,target,reg,JOBS/(job+'.odb'))
  qq=q.copy()
  for qi,dqi in zip(indices,shifts):qq[qi]+=dqi
  model=a.evaluate(qq,sc,mat)
  old={face:np.asarray(val,float) for face,val in model.items()}
  for face,idx,v in fem:
   local=int(idx-SLICES[face][0]);pred=float(old[face][local])
   rows.append(dict(job=job,region=reg,split=case['split'],qa=int(indices[0]),qb=int(indices[1]),
       dqa=float(shifts[0]),dqb=float(shifts[1]),face=face,output_q_index_0based=idx,
       FEM_g_N=float(v),old_NO_g_N=pred,force_scale_N=float(fs[idx]),c_scale_mm=float(sc[idx])))
  verified.append(dict(job=job,odb_sha256=sha(JOBS/(job+'.odb')),u_max_gap_mm=ugap,xyz_max_gap_mm=geogap))
 if len(rows)!=24*9:raise RuntimeError('Expected 216 projected force records')
 EXPORT.mkdir(parents=True,exist_ok=True);fn=EXPORT/'H5C9E_force_dataset.csv'
 with fn.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (EXPORT/'H5C9E_export_summary.json').write_text(json.dumps(dict(stage='H5-C9E-B',anchor_sha256=plan['original_65V_anchor_sha256'],
  plan_sha256=ph,csv_sha256=sha(fn),case_count=24,rows=len(rows),verified_ODB=verified,split_locked=True),indent=2)+'\n')
 print('EXPORTED:',fn,'; copy entire H5C9E_exports folder to Mac project root')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('selftest','check','generate','status','export'),required=True);v=p.parse_args()
 if v.stage=='selftest':return selftest()
 ctx=context();print('H5-C9E-B CHECK PASS: locked plan, original NO, verified B9A3+C5 helpers')
 if v.stage=='check':return
 {'generate':generate,'status':status,'export':export}[v.stage](ctx)
if __name__=='__main__':main()
