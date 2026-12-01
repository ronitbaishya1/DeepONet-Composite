# -*- coding: utf-8 -*-
"""H5-C6A: re-evaluate actual original four-region NO force heads at shifted q.
Windows: C:\\Users\\rrb225_lehigh\\Pictures\\ODBS\\scripts
Produces no Abaqus jobs; reads original trained force models and saved 65V anchor.
"""
from __future__ import print_function
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
SELECT={6:('left_inner','center_left'),15:('center_right','right_inner')}
OUTPUT=ROOT/'H5C6_original_NO_export'
STEP=0.01
CENTERS=(-.04,.04,0.)

def sha(p):
    h=hashlib.sha256()
    with open(str(p),'rb') as f:
        for s in iter(lambda:f.read(1048576),b''):h.update(s)
    return h.hexdigest()

def rms(x):
    x=np.asarray(x,float)
    return float(np.sqrt(np.mean(x*x)))

def selftest():
    q=np.array([1.,2.]);s=np.array([10.,20.])
    def fun(q):return np.array([3*q[0]+4*q[1]])
    assert abs(((fun(q+np.array([STEP,0.]))-fun(q-np.array([STEP,0.])))/(2*STEP)).item()-3)<1e-10
    assert len(FACES)==len(COUNTS)==6 and sum(COUNTS)==26
    print('H5C6A SELFTEST PASS')

def load():
    if not ROOT.is_dir() or not (ROOT/'scripts').is_dir():raise FileNotFoundError(ROOT)
    af=ROOT/'B9_anchor'/'B9_65V_anchor.npz'
    mf=ROOT/'B9_anchor'/'B9_65V_anchor_manifest.json'
    planpath=ROOT/'H5C5_plan'/'H5C5_plan.json'
    planhash=ROOT/'H5C5_plan'/'H5C5_plan.sha256'
    for f in (af,mf,planpath,planhash):
        if not f.is_file():raise FileNotFoundError(f)
    anchor_hash=sha(af)
    if anchor_hash!=json.loads(mf.read_text())['anchor_sha256']:
        raise RuntimeError('Original Windows anchor checksum mismatch')
    if sha(planpath)!=planhash.read_text().strip():raise RuntimeError('C5 plan hash mismatch')
    plan=json.loads(planpath.read_text())
    if plan.get('anchor_sha256')!=anchor_hash or plan.get('q_columns')!=[6,15] or int(plan.get('jobs_expected',0))!=8:
        raise RuntimeError('C5 plan/anchor not the expected verified source')
    with np.load(str(af),allow_pickle=False) as z:
        q=np.asarray(z['q'],float).reshape(-1)
        scale=np.asarray(z['c_scale'],float).reshape(-1)
        mat=np.asarray(z['material'],float).reshape(-1)
        saved=np.asarray(z['old_NO_g'],float).reshape(-1)
        coeff=np.concatenate([np.asarray(z['c_'+f],float).reshape(-1) for f in FACES])
    if q.shape!=(26,) or scale.shape!=(26,) or saved.shape!=(26,) or np.any(scale<=0):
        raise RuntimeError('Invalid q/scale/anchor vectors')
    if not np.allclose(q*scale,coeff,atol=1.e-8,rtol=1.e-6):
        raise RuntimeError('Anchor normalized q and physical PCA coefficients mismatch')
    if mat.shape!=(3,):raise RuntimeError('Anchor material is not three-component')
    return q,scale,mat,saved,anchor_hash,sha(planpath)

def evaluate(q,scale,mat):
    # The very same force model used to create the protected 65V solver state.
    from hybrid_runtime_7region import evaluate_neural_operators
    d={};pos=0
    for face,n in zip(FACES,COUNTS):
        d[face]=np.asarray(q[pos:pos+n]*scale[pos:pos+n],np.float64)
        pos+=n
    g=evaluate_neural_operators(float(mat[0]),float(mat[1]),float(mat[2]),d)
    if set(g)!=set(FACES):raise RuntimeError('Original NO force outputs changed: '+str(set(g)))
    result={face:np.asarray(g[face],float).reshape(-1) for face in FACES}
    if any(len(result[face])!=n for face,n in zip(FACES,COUNTS)):
        raise RuntimeError('Original NO output PCA shape mismatch')
    return result

def run(check_only=False):
    q,scale,mat,saved,anchor_hash,planhash=load()
    if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))
    # Absolute, independently saved reference to detect wrong sign/model/layout.
    anchor=evaluate(q,scale,mat)
    flat=np.concatenate([anchor[f] for f in FACES])
    maxgap=float(np.max(abs(flat-saved)))
    if rms((flat-saved)/np.maximum(1.,abs(saved)))>2.e-4:
        raise RuntimeError('STOP: original NO does not reproduce saved 65V original NO values; maximum difference N %.6g'%maxgap)
    print('Original NO anchor force verified; max diff in N:',maxgap)
    if check_only:return
    if OUTPUT.exists() and any(OUTPUT.iterdir()):raise RuntimeError('Output exists; refusing overwrite: '+str(OUTPUT))
    records=[]
    start={};offset=0
    for face,n in zip(FACES,COUNTS):start[face]=offset;offset+=n
    for qi in (6,15):
        for c in CENTERS:
            values={}
            for sign in (-1,1):
                x=q.copy();x[qi]+=c+sign*STEP
                values[sign]=evaluate(x,scale,mat)
            for face in SELECT[qi]:
                for k in range(COUNTS[FACES.index(face)]):
                    outidx=start[face]+k
                    val=float((values[1][face][k]-values[-1][face][k])/(2.*STEP))
                    records.append(dict(input_q_index_0based=qi,center_normalized_q_shift=c,
                                        face=face,output_q_index_0based=outidx,
                                        fresh_old_NO_dg_dq_N_per_q=val))
    if len(records)!=54:raise RuntimeError('Expected 54 original NO derivative records')
    OUTPUT.mkdir(parents=True)
    fn=OUTPUT/'H5C6_original_NO_fresh_derivatives.csv'
    with fn.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    meta=dict(stage='H5-C6-A',anchor_sha256=anchor_hash,plan_sha256=planhash,
              csv_sha256=sha(fn),derivative_rows=len(records),
              original_65V_force_max_abs_gap_N=maxgap,
              q_step=STEP,centers=list(CENTERS),fresh_network_evaluations=True,
              seven_region_solver_updated=False)
    (OUTPUT/'H5C6_original_NO_summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('H5C6A EXPORT PASS:',str(fn))
    print('Transfer BOTH files in H5C6_original_NO_export to Mac project/H5C6_original_NO_export')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','run'))
    a=p.parse_args()
    if a.stage=='selftest':return selftest()
    run(a.stage=='check')
if __name__=='__main__':main()
