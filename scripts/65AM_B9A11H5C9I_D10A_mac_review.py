#!/usr/bin/env python3
"""D10A: plot verified donor audit, D9B baseline, and optional roller ODB curve.
Writes ONLY to project/results/H5C9I_D10A/{plots,csv,summaries}.
"""
import argparse,csv,json,math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

STEP='H5C9I_D10A'
PARAMS=['E1','E2','E3','nu12','nu13','nu23','G12','G13','G23']
D9B=[22620.,10810.,10810.,.3,.3,.4,6130.,3100.,3100.]

def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def save(fig,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180,bbox_inches='tight');plt.close(fig)
    print('PLOT:',out)

def figures(root,strict=True):
    out=root/'results'/STEP;plots=out/'plots';plots.mkdir(parents=True,exist_ok=True)
    d9b=out/'csv'/'D9B_reference_summary.csv'
    donor=out/'summaries'/'D10A_donor_audit.json'
    if not d9b.is_file():raise RuntimeError('Missing D9B reference summary: '+str(d9b))
    rows=read_csv(d9b)
    fig,ax=plt.subplots(figsize=(8,5))
    for r in rows:
        nz=int(r['nz_per_ply'])
        ax.plot([48,96],[float(r['K_nx48_N_per_mm']),float(r['K_nx96_N_per_mm'])],marker='o',label='nz=%d per ply'%nz)
    ax.set(title='D10A reference: D9B undamaged stiffness',xlabel='Axial divisions nx',ylabel='Stiffness (N/mm)')
    ax.legend();ax.grid(alpha=.25)
    save(fig,plots/'D10A_01_D9B_baseline.png')
    # Explicit schematic, not a claim about 3Point donor geometry.
    fig,ax=plt.subplots(figsize=(9,3))
    import matplotlib.patches as pat
    ax.add_patch(pat.Rectangle((0,0),24,8,fill=False,linewidth=2))
    ax.plot([0,24],[4,4],ls='--',lw=1,label='two-ply cohesive interface')
    for x in [1.8,22.2]:ax.add_patch(pat.Circle((x,-1.5),1.3,fill=False,linewidth=1.8))
    ax.add_patch(pat.Circle((12,9.5),1.3,fill=False,linewidth=1.8))
    ax.annotate('Prescribed RP motion',(12,11.9),(13,14),arrowprops=dict(arrowstyle='->'))
    ax.annotate('Contact, not fixed beam nodes',(1.8,-2.9),(4,-4.5),arrowprops=dict(arrowstyle='->'))
    ax.text(12,6.4,'Elastic glass–epoxy plies',ha='center',fontsize=10)
    ax.text(12,-5.7,'ILLUSTRATIVE ONLY — positions/radii NOT imported from 3Point.inp',ha='center',fontsize=9)
    ax.set(xlim=(-1,25),ylim=(-6.5,16),aspect='equal');ax.axis('off')
    save(fig,plots/'D10A_02_contact_goal_SCHEMATIC.png')
    if not donor.is_file():
        if strict:raise RuntimeError('Missing donor audit JSON: '+str(donor)+'\nCopy Windows ODBS/results/H5C9I_D10A/summaries here.')
        print('NO DONOR YET: baseline and schematic generated only.');return
    d=json.loads(donor.read_text(encoding='utf-8'))
    kinds=['SURFACE','RIGID BODY','CONTACT PAIR','CONTACT','SURFACE INTERACTION','BOUNDARY','STEP']
    vals=[int(d.get('keyword_counts',{}).get(k,0)) for k in kinds]
    fig,ax=plt.subplots(figsize=(10,4))
    ax.bar(kinds,vals)
    ax.set(title='D10A: 3Point.inp actual modeling feature inventory',ylabel='Keyword block count')
    ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.25)
    for i,v in enumerate(vals):ax.text(i,v+.05,str(v),ha='center',fontsize=9)
    save(fig,plots/'D10A_03_donor_keyword_audit.png')
    materials=d.get('materials',[])
    glass=[m for m in materials if 'glass' in m.get('name','').lower() and 'epoxy' in m.get('name','').lower()]
    if len(glass)==1 and len(glass[0].get('elastic_values',[]))>=9:
        cur=glass[0]['elastic_values'][:9];outcsv=out/'csv'/'D10A_donor_vs_D9B_materials.csv'
        with outcsv.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['parameter','3Point_donor','D9B_model','relative_difference_percent'])
            for label,x,y in zip(PARAMS,cur,D9B):w.writerow([label,x,y,100*(x-y)/y if y else ''])
        print('MATERIAL AUDIT:',outcsv)
        fig,ax=plt.subplots(figsize=(9,4))
        ks=[0,1,2,6,7,8];ls=[PARAMS[k] for k in ks]
        xx=np.arange(len(ks));w=.36
        ax.bar(xx-w/2,[cur[k] for k in ks],width=w,label='3Point donor')
        ax.bar(xx+w/2,[D9B[k] for k in ks],width=w,label='D9B two-ply')
        ax.set(xticks=xx,xticklabels=ls,ylabel='MPa',title='Material properties are NOT automatically transferred')
        ax.legend();ax.grid(axis='y',alpha=.2)
        save(fig,plots/'D10A_04_donor_material_differences.png')
    curve=out/'csv'/'D10A_donor_roller_force.csv'
    if curve.is_file():
        pts=read_csv(curve)
        fig,ax=plt.subplots(figsize=(8,5))
        steps={r['step'] for r in pts}
        for step in sorted(steps):
            rr=[r for r in pts if r['step']==step]
            ax.plot([float(r['deflection_mm']) for r in rr],[float(r['reaction_N']) for r in rr],marker='.',label=step)
        ax.set(title='3Point donor roller RP: force versus displacement',xlabel='RP downward deflection (mm)',ylabel='Reaction force magnitude sign convention (N)')
        ax.legend();ax.grid(alpha=.25)
        save(fig,plots/'D10A_05_actual_roller_force.png')
    print('D10A REVIEW PASS. Contact transfer must be verified before solver generation.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--project',default='.')
    a=p.parse_args();root=Path(a.project).resolve()
    d=root/'results'/STEP
    if a.stage=='selftest':
        assert len(PARAMS)==9 and len(D9B)==9
        print('SELFTEST PASS')
    elif a.stage=='check':
        for pth in [d/'csv'/'D9B_reference_summary.csv',d/'summaries'/'D10A_donor_audit.json']:
            print(('OK: ' if pth.is_file() else 'MISSING: ')+str(pth))
        if not (d/'summaries'/'D10A_donor_audit.json').is_file():raise SystemExit('Donor audit must be copied first')
    else:figures(root)
if __name__=='__main__':main()
