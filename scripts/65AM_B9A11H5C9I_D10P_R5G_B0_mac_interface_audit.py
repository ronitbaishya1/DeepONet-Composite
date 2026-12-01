#!/usr/bin/env python3
"""R5G-B0 diagnostic ONLY: prescribed FE cut reactions, moments, work, energy.
No external tractions are available. Do NOT interpret cut reactions alone as
mutual FE--surrogate equilibrium or as full beam load balance.
"""
import argparse,csv,json,math,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
TAG='H5C9I_D10P_R5G_A'; OUT='H5C9I_D10P_R5G_B0'
CUTS=['X_LEFT','X_RIGHT','Y_UPPER']

def need(c,msg):
    if not c:raise RuntimeError(msg)
def readcsv(path):
    need(path.is_file(),'Missing '+str(path))
    with path.open(newline='') as f:return list(csv.DictReader(f))
def emit(path,rows):
    need(rows,'No rows for '+str(path));path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_case(root,case):
    base=root/'results'/TAG;pre='R5G_A_'+case
    rows=readcsv(base/'csv'/(pre+'_cut_RF_U_history.csv'))
    hand=readcsv(base/'handoff'/(pre+'_XY_AFFINE_U.csv'))
    ener=readcsv(base/'csv'/(pre+'_energy.csv'))
    dec=base/'summaries'/(pre+'_decision.json')
    need(dec.exists(),'Run previous Mac R5G-A validator for '+case)
    decision=json.loads(dec.read_text())
    need(decision['scope'].startswith('ONE-WAY'),'Unexpected source audit')
    cut={};h={};times={};byframe=defaultdict(list)
    for r in rows:
        k=int(r['frame']);i=int(r['node_label']);key=k,i
        need(key not in cut,'Duplicate cut record: '+str(key))
        f=np.array([float(r['RF%d_N'%j]) for j in [1,2,3]],float)
        u=np.array([float(r['U%d_mm'%j]) for j in [1,2,3]],float)
        pos=np.array([float(r[s]) for s in ['x_mm','y_mm','z_mm']],float)
        t=float(r['time_s']);group=r['cut'];need(group in CUTS,'Unexpected cut name')
        need(np.isfinite(f).all() and np.isfinite(u).all(),'Non-finite cut data')
        cut[key]=dict(f=f,u=u,pos=pos,cut=group,time=t)
        byframe[k].append(i)
        if k in times:need(abs(times[k]-t)<1e-8,'Time inconsistency')
        else:times[k]=t
    for r in hand:
        key=int(r['frame']),int(r['node_label']);need(key not in h,'Duplicate handoff record')
        h[key]=np.array([float(r['U%d_mm'%j]) for j in [1,2,3]],float)
    frames=sorted(byframe)
    need(frames==list(range(len(frames))) and len(frames)>=45,'Expected contiguous frames 0..N')
    for k in frames:
        need(len(byframe[k])==300 and len(set(byframe[k]))==300,'Missing 300 cut nodes at frame '+str(k))
        need(all((k,i) in h for i in byframe[k]),'Handoff mismatch at frame '+str(k))
    need(np.all(np.diff([times[k] for k in frames])>0),'Non-increasing frame times')
    e={float(r['time_s']):r for r in ener};need(len(e)>=45,'Missing energy history')
    mismatch=np.array([cut[key]['u']-h[key] for key in cut]);need(np.isfinite(mismatch).all(),'Invalid BC error')
    maxbc=float(np.abs(mismatch).max());rmsbc=float(np.sqrt((mismatch*mismatch).mean()))
    need(maxbc<.001,'Abaqus boundary motion departs from imposed surrogate: %.5g mm'%maxbc)
    return dict(cut=cut,frames=frames,byframe=byframe,times=times,ener=e,decision=decision,bc_max=maxbc,bc_rms=rmsbc)

def audit(root,cases,stage):
    data={c:load_case(root,c) for c in cases}
    for name,d in data.items():print('CHECK PASS',name,len(d['frames']),'frames, BC max',d['bc_max'],'mm')
    if stage=='check':return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=root/'results'/OUT;(dest/'csv').mkdir(parents=True,exist_ok=True)
    (dest/'summaries').mkdir(parents=True,exist_ok=True);(dest/'plots').mkdir(parents=True,exist_ok=True)
    force=[];work=[];quality=[]
    moment_origin=np.array([6.25,1.5,4.],float)
    for case,d in data.items():
        cumulative={cut:0. for cut in CUTS}; previous=None
        for k in d['frames']:
            fields={cut:[] for cut in CUTS}
            for i in d['byframe'][k]:
                r=d['cut'][(k,i)];fields[r['cut']].append(r)
                if previous is not None:
                    old=d['cut'][(previous,i)]
                    need(old['cut']==r['cut'],'Cut ownership changed')
                    cumulative[r['cut']]+=float(.5*np.dot(old['f']+r['f'],r['u']-old['u']))
            for g in CUTS:
                rs=fields[g];need(rs,'Empty group '+g)
                f=np.sum([r['f'] for r in rs],axis=0)
                m=np.sum([np.cross(r['pos']-moment_origin,r['f']) for r in rs],axis=0)
                force.append(dict(case=case,frame=k,time_s=d['times'][k],cut=g,nodes=len(rs),
                                  F1_N=f[0],F2_N=f[1],F3_N=f[2],
                                  M1_Nmm=m[0],M2_Nmm=m[1],M3_Nmm=m[2],
                                  reaction_norm_N=np.linalg.norm(f)))
                work.append(dict(case=case,frame=k,time_s=d['times'][k],cut=g,
                                 accumulated_cut_reaction_work_Nmm=cumulative[g]))
            previous=k
        end=d['frames'][-1];t=d['times'][end]
        energy=min(d['ener'],key=lambda x:abs(x-t));need(abs(energy-t)<.0003,'Final energy missing')
        E=d['ener'][energy];ie=float(E['ALLIE_Nmm']);ke=float(E['ALLKE_Nmm']); wk=float(E['ALLWK_Nmm']);total=float(E['ETOTAL_Nmm'])
        q=d['decision']['stage_results'][-1]
        quality.append(dict(case=case,frames=len(d['frames']),end_time_s=t,cut_nodes=300,
                            prescribed_BC_max_error_mm=d['bc_max'],prescribed_BC_rms_error_mm=d['bc_rms'],
                            final_ALLIE_Nmm=ie,final_ALLKE_Nmm=ke,final_ALLWK_Nmm=wk,final_ETOTAL_Nmm=total,
                            final_KE_over_IE_pct=100*ke/max(abs(ie),1.e-12),
                            final_ETOTAL_over_WK_pct=100*abs(total)/max(abs(wk),1.e-12),
                            summed_cut_reaction_work_Nmm=sum(cumulative.values()),
                            cut_work_minus_ALLWK_Nmm=sum(cumulative.values())-wk,
                            interior_U2_relL2_pct=q['U2_relL2_pct'],
                            S33_MAE_MPa=q['S33_MAE_MPa'],S13_MAE_MPa=q['S13_MAE_MPa'],
                            Qmax_ref=q['Qref_max'],Qmax_local=q['Qsub_max'],
                            Qmax_abs_error=q['Qmax_abs_error']))
    emit(dest/'csv'/'R5G_B0_cut_resultants.csv',force)
    emit(dest/'csv'/'R5G_B0_cut_work.csv',work)
    emit(dest/'csv'/'R5G_B0_quality.csv',quality)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for case in cases:
        for g in CUTS:
            r=[z for z in force if z['case']==case and z['cut']==g]
            axs[0].plot([z['time_s'] for z in r],[z['F1_N'] for z in r],label=case+' '+g)
            axs[1].plot([z['time_s'] for z in r],[z['F2_N'] for z in r],label=case+' '+g)
    axs[0].set(xlabel='Time (s)',ylabel='Cut reaction F1 (N)',title='R5G-B0 | Cut reaction F1')
    axs[1].set(xlabel='Time (s)',ylabel='Cut reaction F2 (N)',title='R5G-B0 | Cut reaction F2')
    axs[1].legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(dest/'plots'/'R5G_B0_01_cut_forces.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for case in cases:
        for g in CUTS:
            r=[z for z in force if z['case']==case and z['cut']==g]
            axs[0].plot([z['time_s'] for z in r],[z['M3_Nmm'] for z in r],label=case+' '+g)
            w=[z for z in work if z['case']==case and z['cut']==g]
            axs[1].plot([z['time_s'] for z in w],[z['accumulated_cut_reaction_work_Nmm'] for z in w],label=case+' '+g)
    axs[0].set(xlabel='Time (s)',ylabel='Cut reaction moment M3 (N mm)',title='Moment about (6.25,1.5,4) mm')
    axs[1].set(xlabel='Time (s)',ylabel='Sampled cut reaction work (N mm)',title='Not exterior-interface work')
    axs[1].legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(dest/'plots'/'R5G_B0_02_moment_work.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    xs=np.arange(len(quality));wid=.28
    for i,(field,label) in enumerate([('interior_U2_relL2_pct','U2 rel L2 (%)'),('Qmax_abs_error','Max Q absolute error')]):
        ax=axs[i];vals=[float(q[field]) for q in quality];ax.bar(xs,vals,width=.6)
        ax.set_xticks(xs,[q['case'] for q in quality]);ax.set_ylabel(label);ax.set_title('Reduced FEM vs full FEM')
    fig.tight_layout();fig.savefig(dest/'plots'/'R5G_B0_03_local_accuracy.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for q in quality:
        axs[0].bar(q['case'],q['final_KE_over_IE_pct']);axs[1].bar(q['case'],q['final_ETOTAL_over_WK_pct'])
    axs[0].set(ylabel='Final 100 KE / |IE| (%)',title='Quasi-static diagnostic')
    axs[1].set(ylabel='Final 100 |ETOTAL| / |WK| (%)',title='Abaqus energy residual diagnostic')
    fig.tight_layout();fig.savefig(dest/'plots'/'R5G_B0_04_energy.png',dpi=160);plt.close(fig)
    complete=len(cases)==2
    report={'stage':'R5G-B0 first non-oracle mechanics readiness audit','cases':cases,
            'case_quality':quality,'all_required_outputs_present':True,
            'complete_K11_K12_comparison':complete,
            'outer_DtN_traction_model_available':False,
            'two_way_traction_equilibrium_verified':False,
            'exact_interface_virtual_work_equality_verified':False,
            'cut_reaction_work_only':True,
            'force_balance_caveat':'Summed local cut RF is not an FE/exterior force residual. Exterior face tractions unavailable.',
            'next_step':'Assemble exterior Dirichlet-to-Neumann/ROM force model, pair faces with R5G-B0 Windows preflight, then iterate.'}
    (dest/'summaries'/'R5G_B0_decision.json').write_text(json.dumps(report,indent=2))
    print('R5G-B0 DIAGNOSTIC FINISHED',str(dest));print('NO exterior force balance proven')

def selftest():
    f=np.array([1.,2.,3.]);u=np.array([2.,0.,0.]);assert abs(.5*np.dot(f+f,u)-2)<1.e-12
    assert set(CUTS)=={'X_LEFT','X_RIGHT','Y_UPPER'}
    print('R5G-B0 MAC SELFTEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--project',default='.');p.add_argument('--cases',default='K11,K12')
    a=p.parse_args();cases=[x.strip() for x in a.cases.split(',') if x.strip()]
    need(len(cases)==len(set(cases)) and set(cases)<=set(['K11','K12']) and cases,'Only K11,K12 are supported')
    if a.stage=='selftest':selftest()
    else:audit(Path(a.project).resolve(),cases,a.stage)
