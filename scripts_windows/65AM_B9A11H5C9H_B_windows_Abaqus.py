# -*- coding: utf-8 -*-
"""H5-C9H-C Windows Abaqus Python: generate 24 prospective material/q jobs, export forces.
Reuses audited H5-C9E PCA boundary and Abaqus reaction projection.
NO BAT/CMD files: execute displayed abaqus commands via Abaqus Command Prompt.
Never edits original anchors, B9A3 inputs, C9E results, or checkpoints.
"""
from __future__ import print_function
import argparse,hashlib,importlib.util,json,csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
HERE=ROOT/'scripts';PLAN=ROOT/'H5C9H_plan';JOBS=ROOT/'H5C9H_ODB';EXPORT=ROOT/'H5C9H_exports'
PAIR={'inner_left':(5,6),'inner_right':(14,15)}
NOMINAL=np.array([46500.,12500.,12000.,.28,.28,.4,4750.,4500.,3500.])

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def helper():
 path=HERE/'65AM_B9A11H5C9E_B_windows_Abaqus.py'
 if not path.is_file():raise FileNotFoundError('Copy original H5-C9E Windows Python into scripts first: '+str(path))
 spec=importlib.util.spec_from_file_location('C9E_verified',str(path));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 return m

def elastic_spd(val):
 E1,E2,E3,n12,n13,n23,G12,G13,G23=val
 if min(E1,E2,E3,G12,G13,G23)<=0:return False
 S=np.array([[1/E1,-n12/E1,-n13/E1],[-n12/E1,1/E2,-n23/E2],[-n13/E1,-n23/E2,1/E3]])
 return np.linalg.eigvalsh(S).min()>0

def read_original_material(lines):
 starts=[i for i,s in enumerate(lines) if s.strip().upper()=='*ELASTIC, TYPE=ENGINEERING CONSTANTS']
 if len(starts)!=1:raise RuntimeError('Unexpected ELASTIC keyword; REFUSE material editing')
 i=starts[0]
 if i+2>=len(lines) or any(lines[k].lstrip().startswith('*') for k in [i+1,i+2]):raise RuntimeError('Missing material constants')
 vals=[float(v.strip()) for v in lines[i+1].split(',') if v.strip()]+[float(v.strip()) for v in lines[i+2].split(',') if v.strip()]
 if len(vals)!=9 or not np.allclose(vals,NOMINAL,rtol=0,atol=1e-7):raise RuntimeError('B9A3 engineering constants differ from audited source: '+str(vals))
 if not elastic_spd(vals):raise RuntimeError('Source material elastic compliance not SPD')
 return i,vals

def patch_material(lines,three):
 out=list(lines);i,nom=read_original_material(out)
 val=list(nom)
 for j,k in enumerate((0,1,6)):val[k]=float(three[j])
 if max(abs(val[k]/nom[k]-1) for k in (0,1,6))>.08000001 or not elastic_spd(val):raise RuntimeError('Unsafe material edit or non-SPD')
 out[i+1]=', '.join('%.12g'%v for v in val[:8])+'\n'
 out[i+2]='%.12g\n'%val[8]
 return out

def get_context():
 lib=helper();ctx=lib.context()
 # C9E context validates frozen 65V, PCA maps, and original NO source.
 planfile=PLAN/'H5C9H_plan.json';hashfile=PLAN/'H5C9H_plan.sha256'
 for f in (planfile,hashfile):
  if not f.is_file():raise FileNotFoundError('Transfer both new H5-C9H plan files to Windows '+str(PLAN))
 if sha(planfile)!=hashfile.read_text().strip():raise RuntimeError('Plan checksum mismatch')
 p=json.loads(planfile.read_text())
 if p.get('stage')!='H5-C9H-A' or len(p['cases'])!=24:raise RuntimeError('Not H5-C9H prospective plan')
 b,c,a,d,q,sc,fs,mat,saved,oldplan,oldsha=ctx
 if p['anchor_sha256']!=b.anchor()[1]:raise RuntimeError('Original 65V anchor changed')
 if not np.allclose(mat,[46500,12500,4750],rtol=0,atol=1e-7):raise RuntimeError('Material anchor changed')
 ids=[z['job'] for z in p['cases']]
 if len(set(ids))!=24:raise RuntimeError('Duplicate case jobs')
 for x in p['cases']:
  if x.get('experiment_type') not in ('material_only','q_only','mixed'):raise RuntimeError('Unknown experiment group')
  if tuple(x['q_indices_0based'])!=PAIR[x['region']]:raise RuntimeError('Changed q indices')
  if np.max(np.abs(x['normalized_shifts']))>.10:raise RuntimeError('Unsafe q shift')
  vals=np.array(x['material_MPa'],float)
  if vals.shape!=(3,) or np.max(np.abs(vals/mat-1))>.08:raise RuntimeError('Unsafe material range')
  for k,j in zip(['E1','E2','G12'],range(3)):
   if not np.isclose(vals[j]/mat[j]-1,x['material_delta_fraction'][k],rtol=0,atol=1e-9):raise RuntimeError('Inconsistent material plan')
 return lib,ctx,p,sha(planfile)

def generate(lib,ctx,plan,ph):
 b,c,a,d,q,sc,fs,mat,saved,oldplan,oldsha=ctx
 if JOBS.exists() and any(JOBS.iterdir()):raise RuntimeError('Protected H5-C9H_ODB already exists: '+str(JOBS))
 JOBS.mkdir(parents=True,exist_ok=True);records=[]
 for case in plan['cases']:
  reg=case['region'];src=b.INP_DIR/('B9A3_'+reg+'.inp')
  lines=src.read_text(encoding='utf-8').splitlines(keepends=True)
  # First patch audited boundary values, then patch ONLY E1,E2,G12.
  lines,target=lib.target_and_patch(b,d,sc,reg,case['q_indices_0based'],case['normalized_shifts'],lines)
  lines=patch_material(lines,case['material_MPa'])
  fn=JOBS/(case['job']+'.inp');fn.write_text('** H5-C9H material and q prospective local test\n'+''.join(lines),encoding='utf-8')
  records.append(dict(job=case['job'],source_sha256=sha(src),input_sha256=sha(fn)))
 (JOBS/'H5C9H_generation.json').write_text(json.dumps(dict(plan_sha256=ph,cases=records),indent=2)+'\n')
 print('GENERATED 24 inputs. No .cmd batch files. Run jobs from:',JOBS)
 print('First: cd /d '+str(JOBS))
 commands(plan)

def commands(plan):
 for x in plan['cases']:
  n=x['job'];print('abaqus job='+n+' input='+n+'.inp cpus=4 interactive')

def status(plan):
 success=0
 for x in plan['cases']:
  n=x['job'];odb=JOBS/(n+'.odb');sta=JOBS/(n+'.sta')
  good=odb.is_file() and sta.is_file() and 'COMPLETED SUCCESSFULLY' in sta.read_text(errors='ignore').upper()
  print(n, 'PASS' if good else 'MISSING/FAILED');success+=int(good)
 print(str(success)+'/24 verified')
 return success

def export(lib,ctx,plan,ph):
 b,c,a,d,q,sc,fs,mat,saved,oldplan,oldsha=ctx
 manifest=JOBS/'H5C9H_generation.json'
 if not manifest.is_file():raise FileNotFoundError('Generate jobs and solve first')
 gen=json.loads(manifest.read_text());records={r['job']:r for r in gen['cases']}
 if gen['plan_sha256']!=ph or len(records)!=24:raise RuntimeError('Generated files do not match plan')
 if status(plan)!=24:raise RuntimeError('Do not export incomplete/failed jobs')
 if EXPORT.exists() and any(EXPORT.iterdir()):raise RuntimeError('Protected prior export; will not overwrite')
 for x in plan['cases']:
  job=x['job'];inp=JOBS/(job+'.inp');src=b.INP_DIR/('B9A3_'+x['region']+'.inp')
  if sha(inp)!=records[job]['input_sha256'] or sha(src)!=records[job]['source_sha256']:raise RuntimeError('Source hash changed '+job)
 for reg in PAIR:c.memo_grid[reg]=b.grid(d,reg)
 rows=[];verified=[]
 for x in plan['cases']:
  job=x['job'];reg=x['region'];indices=x['q_indices_0based'];shifts=x['normalized_shifts']
  src=b.INP_DIR/('B9A3_'+reg+'.inp');lines=src.read_text(encoding='utf-8').splitlines(keepends=True)
  lines,target=lib.target_and_patch(b,d,sc,reg,indices,shifts,lines)
  fem,ugap,geogap=c.project_reactions(b,d,target,reg,JOBS/(job+'.odb'))
  qq=q.copy()
  for qi,dqi in zip(indices,shifts):qq[qi]+=dqi
  material=np.asarray(x['material_MPa'],float)
  old=a.evaluate(qq,sc,material)
  m={int(idx):float(g) for face,idx,g in fem}
  if any(idx not in m for idx in indices):raise RuntimeError('Missing projected modes '+job)
  # Export target pair only; force-scale and c-scale are frozen from 65V.
  for idx in indices:
   face=next(f for f,(lo,hi) in lib.SLICES.items() if lo<=idx<hi)
   old_g=float(np.asarray(old[face],float)[idx-lib.SLICES[face][0]])
   val=float(m[idx])
   if not np.isfinite([val,old_g]).all():raise RuntimeError('Nonfinite force: '+job)
   rows.append(dict(job=job,region=reg,split=x['split'],experiment_type=x['experiment_type'],mode_0based=idx,dqa=shifts[0],dqb=shifts[1],
      E1_MPa=material[0],E2_MPa=material[1],G12_MPa=material[2],
      FEM_work_Nmm=val*sc[idx],old_NO_work_Nmm=old_g*sc[idx],
      force_scale_N=fs[idx],c_scale_mm=sc[idx]))
  verified.append(dict(job=job,odb_sha256=sha(JOBS/(job+'.odb')),u_max_gap_mm=ugap,xyz_max_gap_mm=geogap))
 if len(rows)!=48:raise RuntimeError('Expected 48 force observations from 24 jobs')
 EXPORT.mkdir(parents=True,exist_ok=True)
 fn=EXPORT/'H5C9H_material_q_forces.csv'
 with fn.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 meta=dict(stage='H5C9H-C',rows=48,case_count=24,plan_sha256=ph,csv_sha256=sha(fn),anchor_sha256=plan['anchor_sha256'],verified_ODB=verified)
 (EXPORT/'H5C9H_export_summary.json').write_text(json.dumps(meta,indent=2)+'\n')
 print('EXPORT CREATED:',fn,'Transfer entire H5C9H_exports folder to Mac project root.')

def selftest():
 lines=['*MATERIAL, NAME=MAT\n','*ELASTIC, TYPE=ENGINEERING CONSTANTS\n','46500, 12500, 12000, .28, .28, .4, 4750, 4500\n','3500\n','*STEP\n']
 patched=patch_material(lines,[46500*1.05,12500*.95,4750*1.05]);_,v=read_original_material(lines)
 assert np.isclose(float(patched[2].split(',')[0]),48825)
 assert lines[2].startswith('46500') and elastic_spd(v)
 print('SELFTEST PASS: audited orthotropic material editing and source unchanged')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','check','generate','commands','status','export']);a=p.parse_args()
 if a.stage=='selftest':return selftest()
 lib,ctx,plan,ph=get_context()
 print('CHECK PASS: frozen 65V model, material and H5-C9H plan')
 if a.stage=='check':return
 {'generate':lambda:generate(lib,ctx,plan,ph),'commands':lambda:commands(plan),
  'status':lambda:status(plan),'export':lambda:export(lib,ctx,plan,ph)}[a.stage]()
if __name__=='__main__':main()
