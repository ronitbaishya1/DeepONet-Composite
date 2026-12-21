"""K11 POSTUR. Read-only D4 replay, then conditional exterior force baselines.
Requires NumPy only. Run from ODBS using abaqus python scripts/EC04A3D5A_K11.py
The inputs to the regression are prescribed cut trials from the reference.
The test is a temporal holdout within a single trajectory.
"""
import argparse,csv,datetime,json,zipfile,traceback
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
D4=ROOT/'results'/'EC04A3D4_K11'
D5=ROOT/'results'/'EC04A3D5A_K11'
POLICIES=['archive__GRAPH','xy__fixed','xy1080__graph_ec','xy1080__point',
          'xy1080__lag','xy1512__lag','xy1512__graph','xy1512__fixed']
FIXED=['xy__fixed','xy1512__fixed','archive__GRAPH']

def require(ok,msg):
    if not ok: raise ValueError(msg)

def table(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def choose(folder):
    if folder is not None:
        options=[folder.resolve()]
    else:
        options=sorted((D4/'exports').glob('POSTUR_*'),reverse=True)
    for path in options:
        if all((path/f).is_file() for f in ['summary.json','cut_metrics.csv','U_full_mm.npy','damage.npz']):
            info=json.loads((path/'summary.json').read_text())
            if info.get('frames')==229 and set(info.get('policies',[]))==set(POLICIES):
                if all(len(list((path/p).glob('step_*.npz')))==228 for p in POLICIES):
                    return path
    raise FileNotFoundError('Need the expanded D4 POSTUR run in '+str(D4/'exports')+
       '. The compact ZIP lacks step arrays. Use --source with the expanded run if relocated.')

def geometry():
    ref=D4/'models'/'reference'
    with np.load(str(ref/'mesh.npz'),allow_pickle=False) as z:
        conn=z['conn']
        xyz=z['xyz']
    with np.load(str(ref/'POSTUR.npz'),allow_pickle=False) as z:
        t=z['times']
        d=np.concatenate([z['current'][:1,:,1],z['truth'][:,:,1]])
    with np.load(str(ref/'solid_masks.npz'),allow_pickle=False) as z:
        masks={k:np.unpackbits(z['POSTUR__'+k],axis=1).astype(bool) for k in POLICIES}
    require(conn.shape==(9792,8) and d.shape==(229,576) and np.max(abs(t-np.arange(229)*.0005))<2e-6,'K11 schema')
    faces={tuple(sorted(face)):e for e,c in enumerate(conn[:9216]) for face in (c[:4],c[4:])}
    pair=np.array([[faces[tuple(sorted(f))] for f in c.reshape(2,4)] for c in conn[9216:]])
    return conn,xyz,t,d,masks,pair

def cut_from_mask(conn,pair,mask):
    both=mask[pair]
    require(np.array_equal(both[:,0],both[:,1]),'Cohesive pair split')
    local=np.r_[mask,both[:,0]]
    a=np.bincount(conn[local].ravel(),minlength=13051)
    b=np.bincount(conn[~local].ravel(),minlength=13051)
    return np.flatnonzero(local)+1,np.flatnonzero((a>0)&(b>0))

def rms(x):
    return float(np.sqrt(np.mean(x*x)))

def rel(error,reference):
    den=float(np.linalg.norm(reference))
    return float(np.linalg.norm(error)/den) if den>1.e-14 else None

def phase(i):
    return 'load' if i<=78 else 'unload' if i<=138 else 'reload' if i<=216 else 'hold'

def check_run(src):
    conn,xyz,t,d,masks,pair=geometry()
    u=np.load(str(src/'U_full_mm.npy'),mmap_mode='r',allow_pickle=False)
    require(u.shape==(229,13050,3),'Full displacement shape')
    with np.load(str(src/'damage.npz'),allow_pickle=False) as z:
        require(np.array_equal(z['element_labels'],np.arange(9217,9793)),'Cohesive labels')
        ip=z['SDEG_ip']
        require(ip.shape==(229,576,4) and np.allclose(z['times_s'],t,atol=2e-6,rtol=0),'Damage time grid')
        require(np.isfinite(ip).all() and ip.min()>=-1e-7 and ip.max()<=1+1e-7,'SDEG bounds')
        require(np.min(np.diff(ip,axis=0))>=-1e-6,'IP damage decreased')
        drift=float(np.max(abs(ip.max(2)-d)))
        require(drift<1e-6,'Reference Dmax mismatch '+str(drift))
    with (src/'cut_metrics.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    saved={(r['policy'],int(r['step'])):r for r in rows}
    require(len(saved)==len(rows)==1824,'Expected 8 x 228 unique D4 records')
    audit=[]
    fixed={}
    cache={}
    for policy in POLICIES:
        print('Processing',policy,flush=True)
        history=[]
        prev=None
        for i,mask in enumerate(masks[policy],1):
            key=mask.tobytes()
            if key not in cache: cache[key]=cut_from_mask(conn,pair,mask)
            elements,ids=cache[key]
            p=src/policy/('step_%03d.npz'%i)
            with np.load(str(p),allow_pickle=False) as z:
                require(np.array_equal(z['cut_labels'],ids) and np.array_equal(z['fe_elements'],elements),
                        'Cut labels or FE ownership differ at '+str(p))
                require(np.allclose(z['times_s'],t[i-1:i+1],rtol=0,atol=2e-6),'Time mismatch '+str(p))
                disp,a,b=[np.asarray(z[k],dtype=float) for k in ('U','NFORC_FE_N','NFORC_other_N')]
            require(all(v.shape==(2,len(ids),3) and np.isfinite(v).all() for v in (a,b,disp)),
                    'Missing nodal components '+str(p))
            mismatch=np.max(abs(disp-u[i-1:i+1,ids-1,:]))
            require(mismatch<=1.e-7,'Full U discrepancy '+str(p))
            db=b[1]-b[0]
            du=disp[1]-disp[0]
            r=saved[policy,i]
            require(int(r['cut_nodes'])==len(ids) and abs(float(r['time_s'])-t[i])<2e-6,'CSV index')
            for k,v in [('NFORC_FE_rms_N',a[1]),('NFORC_other_rms_N',b[1]),('delta_other_rms_N',db),
                        ('sum_NFORC_rms_N',a[1]+b[1])]:
                require(np.isclose(rms(v),float(r[k]),rtol=2.e-6,atol=1.e-10),'Mismatch '+k+' '+str(p))
            if prev is not None and key==prev[0]:
                require(np.allclose(prev[1],b[0],atol=1.e-9,rtol=1.e-7),'Force discontinuity on unchanged cut')
            switched=prev is not None and key!=prev[0]
            if policy in FIXED:
                require(not switched,'Moving labels in fixed experiment')
                history.append((du.ravel(),db.ravel(),b[0].ravel(),a[1].ravel()))
            prev=(key,b[1])
            work=lambda f:float(np.sum(0.5*(f[0]+f[1])*du))
            audit.append(dict(policy=policy,step=i,phase=phase(i),time_s=float(t[i]),nodes=len(ids),
                         mask_changed=int(switched),U_check_mm=float(mismatch),
                         FE_work_Nmm=work(a),other_work_Nmm=work(b),sum_work_Nmm=work(a)+work(b),
                         ref_sum_rms_N=rms(a[1]+b[1]),delta_other_rms_N=rms(db),
                         other_rms_N=rms(b[1])))
        if history: fixed[policy]=(ids.copy(),)+tuple(np.stack(x) for x in zip(*history))
    return audit,fixed,t,drift

def command(t):
    # D4 POSTUR deck: nominal smooth-step ramp, unloading, reload, hold.
    knots=np.array([0.,.039,.069,.108,.114])
    values=np.array([0.,-.065,-.015,-.08,-.08])
    i=np.clip(np.searchsorted(knots,t,side='right')-1,0,3)
    s=np.clip((t-knots[i])/(knots[i+1]-knots[i]),0.,1.)
    return values[i]+(values[i+1]-values[i])*s**3*(10.-15.*s+6.*s*s)

def fit_predict(blocks,y,n,stop,alpha):
    # Dual ridge with zero intercept. Scale each block using only fitting rows.
    train=[]
    query=[]
    for x in blocks:
        scale=max(float(np.linalg.norm(x[:n]))/np.sqrt(n),1e-14)
        train.append(x[:n]/scale)
        query.append(x[n:stop]/scale)
    x=np.hstack(train)
    z=np.hstack(query)
    gram=x@x.T
    a=np.linalg.solve(gram+alpha*np.eye(n),x@z.T).T
    return a@y[:n],a

def baseline(policy,arrays,t,out):
    ids,du,y,start,fe=arrays
    cmd=np.diff(command(t))[:,None]
    train=138
    grid=[1e-8,1e-6,1e-4,1e-2,1.,100.]
    # Tune with past-only growing windows, then refit through the unloading valley.
    models={'zero_increment':np.zeros_like(y[train:]),'last_increment':y[train-1:-1]}
    choices={}
    scores=[]
    saved={}
    for name,x in [('command_only',[cmd]),('cut_du',[du]),('cut_du_command',[du,cmd])]:
        errors=[]
        for alpha in grid:
            val=0.
            for lo,hi in [(54,78),(78,108),(108,138)]:
                pred,_=fit_predict(x,y,lo,hi,alpha)
                val+=float(np.sum((pred-y[lo:hi])**2))
            errors.append(val)
        best=grid[int(np.argmin(errors))]
        choices[name]=best
        models[name],saved[name+'_weights']=fit_predict(x,y,train,len(y),best)
    for name,pred in models.items():
        require(np.isfinite(pred).all(),'Nonfinite baseline')
        saved[name+'_dF_N']=pred
        for label,lo,hi in [('reload',138,216),('hold',216,228),('reload_and_hold',138,228)]:
            sl=slice(lo,hi)
            pp=pred[lo-train:hi-train]
            err=pp-y[sl]
            end=start[sl]+y[sl]
            work_ref=np.sum((start[sl]+.5*y[sl])*du[sl],axis=1)
            work_err=np.sum(.5*err*du[sl],axis=1)
            scores.append(dict(policy=policy,model=name,phase=label,alpha=choices.get(name),
                 steps=hi-lo,increment_relative_L2=rel(err,y[sl]),increment_rms_error_N=rms(err),
                 endpoint_relative_L2=rel(err,end),work_relative_L2=rel(work_err,work_ref),
                 reference_sum_rms_N=rms(fe[sl]+end),substituted_sum_rms_N=rms(fe[sl]+end+err)))
    # Retain predicted fields and labels locally. No adaptive-label concatenation.
    np.savez_compressed(str(out/(policy+'.npz')),cut_labels=ids,trial_dU_mm=du[train:],true_dF_N=y[train:],
                       initial_force_N=start[train:],steps=np.arange(139,229),**saved)
    return scores

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,help='Optional expanded POSTUR run')
    args=ap.parse_args()
    out=D5/'exports'/datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    try:
        src=choose(args.source)
        print('D4 source',src)
        audit,fixed,t,drift=check_run(src)
        table(out/'signed_work.csv',audit)
        scores=[]
        for key,arr in fixed.items():scores.extend(baseline(key,arr,t,out))
        table(out/'baselines.csv',scores)
        summary=dict(source_run=src.name,policies=POLICIES,fixed=FIXED,records=len(audit),
            max_Dmax_drift=drift,max_U_discrepancy_mm=max(r['U_check_mm'] for r in audit),
            scope='Reference cut replay. One POSTUR history. No independent equilibrium, rollout, PF-CZM propagation or speedup test.',
            train_steps='1-138',test_steps='139-216 reload, 217-228 hold',
            convention='Signed Explicit NFORC in global axes. Force sum is diagnostic only. Work uses trapezoidal force on one transition mask.',
            metrics='Relative errors are fractions. Blank means zero reference norm. Endpoint and work use true start force. Tests use reference trial displacements.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        destination=D5/'EC04A3D5A_exports.zip'
        if destination.exists():destination=D5/('EC04A3D5A_'+out.name+'.zip')
        with zipfile.ZipFile(str(destination),'x',zipfile.ZIP_DEFLATED) as z:
            for k in ['summary.json','signed_work.csv','baselines.csv']:z.write(str(out/k),k)
        print('PASS: 1824 cut checks and 3 fixed-cut experiments')
        print('Send this ZIP:',destination)
    except Exception:
        p=out/'D5_error.txt'
        p.write_text(traceback.format_exc(),encoding='utf8')
        print('Diagnostic:',p)
        raise

if __name__=='__main__':
    main()
