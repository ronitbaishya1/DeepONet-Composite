#!/usr/bin/env python3
"""03F1 audit raw ODB E/S against nodal jumps; rerun 03F comparisons with constitutive jumps."""
import argparse,csv,io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_03F_compare as C

def dump(path,x):path.write_text(json.dumps(x,indent=2,allow_nan=False))
def csvbytes(keys,cols):
    f=io.StringIO();w=csv.writer(f);w.writerow(keys);w.writerows(zip(*cols));return f.getvalue()
def diff(a,b):return float(np.max(np.abs(a-b)))
def normalize(bundle,old,out,inferred=False):
    records={};audit={};plan=None
    with zipfile.ZipFile(bundle) as z,zipfile.ZipFile(old) as oldz,zipfile.ZipFile(out/'constitutive_exports.zip','w',zipfile.ZIP_DEFLATED) as dest:
        rawplan=z.read('plan.json');plan=json.loads(rawplan);assert plan==json.loads(oldz.read('plan.json')),'Plan changed';dest.writestr('plan.json',rawplan)
        for job,j in plan['jobs'].items():
            h=C.read(z,job+'_history.csv');a=C.read(z,job+'_ip.csv');oh=C.read(oldz,job+'_history.csv');oa=C.read(oldz,job+'_ip.csv');ni=2*len(j['coh']);nt=len(h)
            assert len(a)==nt*ni and len(oa)==len(a) and len(oh)==nt
            for key in ('segment','time','load0','load1','force0','force1','bc_error','max_D'):assert np.array_equal(h[key],oh[key]),'Export history changed: '+job+' '+key
            for key in ('segment','time','element','ip','x','normal','shear','D'):assert np.array_equal(a[key],oa[key]),'Export field changed: '+job+' '+key
            assert np.all(a['element'].reshape(nt,ni)==np.repeat(j['coh'],2));assert np.all(a['ip'].reshape(nt,ni)==np.tile([1,2],ni//2));assert np.isfinite(np.column_stack([a[k] for k in a.dtype.names])).all()
            n=a['normal'].reshape(nt,ni);s=a['shear'].reshape(nt,ni);D=a['D'].reshape(nt,ni);avg=np.repeat(s.reshape(nt,-1,2).mean(axis=2),2,axis=1);weight=np.repeat(np.diff(j['x'][j.get('ia',0):])/2,2)
            t=h['segment']-1+h['time'];assert np.all(np.diff(t)>0);k=int(np.argmin(abs(t-(len(j['vertices'])-1)))) if len(j['vertices'])>1 else nt-1
            if inferred:
                en=n;es=avg;sign=1;traction=None;err=None;tn=24000*(np.minimum(n,0)+(1-D)*np.maximum(n,0));ts=18000*(1-D)*avg
            else:
                en=a['E22'].reshape(nt,ni);raw_es=a['E12'].reshape(nt,ni);tn=a['S22'].reshape(nt,ni);ts=a['S12'].reshape(nt,ni)
                # One orientation convention per job, never per frame/point. Compare signed stresses in native axes.
                sign=1 if np.linalg.norm(raw_es-avg)<=np.linalg.norm(raw_es+avg) else -1;es=sign*raw_es
                en_err=abs(tn-24000*(np.minimum(en,0)+(1-D)*np.maximum(en,0)));es_err=abs(ts-18000*(1-D)*raw_es);err=np.maximum(en_err,es_err).max(axis=1);traction=float(err.max())
            dd=C.dissipation(en,es,D,weight);old_d=C.dissipation(n,s,D,weight)
            arow=dict(measured_nominal_strain=not inferred,shear_axis_sign=sign,normal_jump_max_error_mm=diff(en,n) if not inferred else None,shear_mean_max_error_mm=diff(es,avg) if not inferred else None,shear_raw_max_error_mm=diff(es,s) if not inferred else None,raw_vs_averaged_shear_max_difference_mm=diff(s,avg),traction_max_error_MPa=traction,old_traction_max_error_MPa=float(oh['traction_check_MPa'].max()),old_dissipation=float(old_d[k]),corrected_dissipation=float(dd[k]),min_diss_increment=float(np.diff(dd).min()))
            arow['direct_audit_pass']=bool(not inferred and traction<.02 and arow['normal_jump_max_error_mm']<.02/24000 and arow['shear_mean_max_error_mm']<.02/18000 and arow['min_diss_increment']>=-1e-8)
            audit[job]=arow;records[job]=(a['x'][:ni],s[k],avg[k],es[k],t,old_d,dd)
            # Preserve measured data separately. In inferred mode preserve original failure, never invent a passing traction check.
            cols=[h[key] if key!='traction_check_MPa' or inferred else err for key in h.dtype.names];dest.writestr(job+'_history.csv',csvbytes(h.dtype.names,cols))
            keys=('segment','time','element','ip','x','normal','shear','D');dest.writestr(job+'_ip.csv',csvbytes(keys,[en.ravel() if key=='normal' else es.ravel() if key=='shear' else a[key] for key in keys]))
    dump(out/'strain_audit.json',audit)
    fig,ax=plt.subplots(1,2,figsize=(10,4));x,s,avg,es,t,old_d,dd=records['PF03F_BEND'];ax[0].plot(x,s,label='Nodal jump');ax[0].plot(x,avg,'--',label='Element mean');
    if not inferred:ax[0].plot(x,es,':',label='ODB E12 (aligned)')
    ax[0].set(xlim=(4,4.25),xlabel='Interface x (mm)',ylabel='Shear separation (mm)');ax[0].legend(fontsize=8)
    names=[n for n in audit if plan['jobs'][n]['kind']=='structure'];xx=np.arange(len(names));ax[1].bar(xx-.18,[audit[n]['old_traction_max_error_MPa'] for n in names],.36,label='Original');
    if not inferred:ax[1].bar(xx+.18,[audit[n]['traction_max_error_MPa'] for n in names],.36,label='Nominal strain');
    ax[1].axhline(.02,ls='--',color='k',label='Tolerance');ax[1].set(xticks=xx,xticklabels=[n.replace('PF03F_','') for n in names],ylabel='Maximum traction error (MPa)');ax[1].tick_params(axis='x',rotation=20);ax[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'07_shear_averaging.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4));names=[n for n in names if n!='PF03F_ELASTIC'];xx=np.arange(len(names));ax[0].bar(xx-.18,[audit[n]['old_dissipation'] for n in names],.36,label='Raw nodal jumps');ax[0].bar(xx+.18,[audit[n]['corrected_dissipation'] for n in names],.36,label='Inferred mean' if inferred else 'ODB nominal strain');ax[0].set(xticks=xx,xticklabels=[n.replace('PF03F_','') for n in names],ylabel='Peak dissipation (N mm)');ax[0].legend(fontsize=8)
    for n in names:
        _,_,_,_,t,od,dd=records[n];ax[1].plot(t,dd-od,label=n.replace('PF03F_',''))
    ax[1].set(xlabel='Segment progress',ylabel='Dissipation correction (N mm)');ax[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'08_dissipation_correction.png',dpi=160);plt.close(fig)
    return audit,hashlib.sha256(rawplan).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--old-bundle',required=True);p.add_argument('--reference',required=True);p.add_argument('--old',required=True);p.add_argument('--out',required=True);p.add_argument('--inferred-only',action='store_true',help='Diagnostic using old exports only; cannot pass direct audit');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ref=Path(a.reference)
    au,digest=normalize(Path(a.bundle),Path(a.old_bundle),out,a.inferred_only);assert json.loads((ref/'03F1_reference_manifest.json').read_text())['plan_sha256']==digest,'Reference plan mismatch'
    C.compare([out/'constitutive_exports.zip'],ref,Path(a.old),out/'cross_solver');r=json.loads((out/'cross_solver/summary.json').read_text());cases=r['cases'];jobs=['PF03F_BEND','PF03F_BEND_OPEN','PF03F_BEND_SHEAR'];refs_ok=all(json.loads((ref/n/'summary.json').read_text())['passed'] for n in jobs);force_ok=all(cases[n]['force_relative_l2']<.01 for n in jobs);local_ok=all(cases[n]['local_agreement_screen'] for n in jobs);direct=all(v['direct_audit_pass'] for v in au.values());history_ok=all(cases[n]['basic_checks_pass'] for n in ['PF03F_OPEN_FIRST','PF03F_SHEAR_FIRST']);s=dict(mode='inferred diagnostic only' if a.inferred_only else 'direct ODB nominal strain audit',direct_strain_and_traction_pass=direct,all_jobs_present=r['all_jobs_present'],reference_numerics_pass=refs_ok,proportional_and_elastic_gate=r['strict_gate_pass'],changing_mode_basic_checks_pass=history_ok,structural_force_screen_pass=force_ok,structural_local_damage_screen_pass=local_ok,strict_gate_pass=bool(not a.inferred_only and direct and r['all_jobs_present'] and refs_ok and r['strict_gate_pass'] and history_ok and force_ok and local_ok and all(cases[n]['basic_checks_pass'] for n in jobs)),scope='Conventional CZM numerical verification only; no physical validation of spatial PF-CZM.')
    dump(out/'summary.json',s);print(json.dumps(s,indent=2));
if __name__=='__main__':main()
