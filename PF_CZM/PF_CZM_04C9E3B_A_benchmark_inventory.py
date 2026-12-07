#!/usr/bin/env python3
"""Recover prior numerical benchmark evidence; not a calibration or experiment."""
import argparse, csv, json, re, zipfile, io
from pathlib import Path
import numpy as np
from numpy.lib import format as nf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PF_CZM_04C10A0B_dataset_lock import digest,dump,fresh,table,zipreport,require
PAT=re.compile(r'PF[_-]?CZM[_-]?0[123](?:[A-Z0-9]*)(?:[_/.-]|$)',re.I)
def family(path):
 u=path.upper();
 if '03F' in u or '03E2' in u or '03A' in u:return 'mixed_mode'
 if '03E' in u or 'ENF' in u:return 'ENF'
 if '01' in u or '02' in u or 'DCB' in u:return 'DCB'
 return 'other_prior'
def examine(path,kind,read):
 row=dict(path=path,family=family(path),kind=kind,status='inventory_only',details='')
 if kind=='.json':
  j=json.loads(read().decode('utf-8-sig'));row['details']=';'.join(j.keys()) if isinstance(j,dict) else 'list'
  if isinstance(j,dict):
   gates={k:v for k,v in j.items() if isinstance(v,bool) and ('pass' in k or 'valid' in k or 'present' in k)}
   row['status']='reported_gate_false' if any(not v for v in gates.values()) else 'reported_gate_true' if gates else 'inventory_only'
   return row,dict(path=path,gates=gates,scope=j.get('scope'),parameters=j.get('parameters'),identity=j.get('identity'),summary=j if len(json.dumps(j))<50000 else None)
 elif kind=='.csv':
  f=io.TextIOWrapper(io.BytesIO(read()),encoding='utf-8-sig');head=next(csv.reader(f),[]);row['details']=';'.join(head)
 elif kind=='.npz':
  with zipfile.ZipFile(io.BytesIO(read())) as z:
   headers={}
   for n in z.namelist():
    if n.endswith('.npy'):
     with z.open(n) as f:
      version=nf.read_magic(f)
      if version==(1,0):shape,order,dtype=nf.read_array_header_1_0(f)
      elif version==(2,0):shape,order,dtype=nf.read_array_header_2_0(f)
      else:raise ValueError('Unsupported NPY header version: '+str(version))
      headers[n[:-4]]=list(shape)
   row['details']=json.dumps(headers,separators=(',',':'))
 return row,None

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--e3a',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();s=json.loads((a.e3a/'E3A_summary.json').read_text());require(s['numerical_pass'] and s['study']=='standard' and s['case_count']==60,'Need E3A standard pass');fresh(a.out);(a.out/'plots').mkdir();rows=[];evidence=[];errors=[]
 def add(path,kind,read):
  try:
   r,e=examine(path,kind,read);rows.append(r)
   if e:evidence.append(e)
  except Exception as ex:errors.append(dict(path=path,error=str(ex)))
 for f in sorted(a.results.rglob('*')):
  if not f.is_file():continue
  rel=str(f.relative_to(a.results));kind=f.suffix.lower()
  if PAT.search(rel) and kind in ('.json','.csv','.npz'):
   if f.stat().st_size<=80*1024*1024:add(rel,kind,f.read_bytes)
   else:rows.append(dict(path=rel,family=family(rel),kind=kind,status='large_file_not_opened',details=str(f.stat().st_size)))
  if PAT.search(rel) and kind=='.zip':
   try:
    with zipfile.ZipFile(f) as z:
     for item in z.infolist():
      k=Path(item.filename).suffix.lower()
      if k in ('.json','.csv','.npz') and item.file_size<=80*1024*1024 and not item.filename.startswith('__MACOSX'):
       add(rel+'!'+item.filename,k,lambda:z.read(item))
   except Exception as ex:errors.append(dict(path=rel,error=str(ex)))
 if rows:table(a.out/'benchmark_inventory.csv',rows)
 else:(a.out/'benchmark_inventory.csv').write_text('path,family,kind,status,details\n')
 dump(a.out/'benchmark_evidence.json',evidence);dump(a.out/'errors.json',errors)
 families=['DCB','ENF','mixed_mode','other_prior'];counts={k:sum(r['family']==k for r in rows) for k in families}
 fig,ax=plt.subplots(figsize=(7,4));ax.bar(list(counts),list(counts.values()));ax.set(ylabel='Inventory records (not independent tests)',title='Recovered benchmark evidence');fig.tight_layout();fig.savefig(a.out/'plots'/'01_inventory.png',dpi=150);plt.close(fig)
 dump(a.out/'E3BA_summary.json',dict(stage='04C9E3B-A',e3a_summary_sha256=digest(a.e3a/'E3A_summary.json'),inventory_counts=counts,errors=len(errors),candidate_M2_lengths_mm=[.005,.01,.025,.05],controls=['M0 local','M1 original'],physical_validation=False,calibration_ready=False,scope='Prior numerical evidence only. Match geometry/material/units/mode mix and loading before comparing; no fitted length or external experiment claimed. Inventory records can be duplicates.'))
 zipreport(a.out,'PF_CZM_04C9E3B_A_results.zip');print('INVENTORY COMPLETE',counts,'errors',len(errors))
if __name__=='__main__':main()
