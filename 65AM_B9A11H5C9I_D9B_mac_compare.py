#!/usr/bin/env python3
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
file_a=root/'H5C9I_D9A_elastic_audit.csv'
file_b=root/'H5C9I_D9B_elastic_audit.csv'
if not file_b.is_file():
    raise FileNotFoundError('Copy H5C9I_D9B_elastic_audit.csv into Mac project root before plotting')
items={}
for filename in (file_a,file_b):
    if not filename.exists():continue
    with filename.open(newline='') as f:
        for r in csv.DictReader(f):
            name=r['job']
            if 'C3D8I' not in name:continue
            nx=int(name.split('nx')[1].split('_')[0]); nz=int(name.split('_nz')[1].split('_')[0]) if '_nz' in name else 2
            items[(nx,nz)]=dict(k=float(r['stiffness_N_per_mm']),energy=(float(r['ALLAE_over_ALLIE']) if r.get('ALLAE_over_ALLIE') not in ('',None) else float('nan')))
if len({k for k in items if k[1]>2})!=4:
    raise ValueError('D9B exporter did not return all 4 jobs; found %s'%list(items))
for nz in sorted({k[1] for k in items}):
    vals=[(nx,items[(nx,nz)]['k']) for nx in (48,96) if (nx,nz) in items]
    print('nz_per_ply', nz, 'stiffnesses', vals)
    if len(vals)==2:
        gap=100*abs(vals[1][1]-vals[0][1])/abs(vals[0][1])
        print('nx48 vs nx96 gap using nx48 as reference: %.3f%%'%gap)
fig,ax=plt.subplots(figsize=(8.5,5.4))
for nz in sorted({key[1] for key in items}):
    xs=[nx for nx in (48,96) if (nx,nz) in items];ys=[items[(nx,nz)]['k'] for nx in xs]
    ax.plot(xs,ys,'o-',linewidth=2,label='%d solid elements / ply thickness'%nz)
ax.set(xlabel='Axial divisions nx',ylabel='Undamaged stiffness (N/mm)',title='D9B | Glass-epoxy C3D8I: two-direction mesh sensitivity')
ax.grid(alpha=.3);ax.legend()
fig.tight_layout();fig.savefig(root/'H5C9I_D9B_01_stiffness_convergence.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
nzs=[];gaps=[]
for nz in sorted({nz for (nx,nz) in items}):
    if all((nx,nz) in items for nx in (48,96)):
        gaps.append(100*abs(items[(96,nz)]['k']-items[(48,nz)]['k'])/abs(items[(48,nz)]['k']))
        nzs.append(nz)
ax.bar([str(k) for k in nzs],gaps)
ax.axhline(3,ls='--',color='gray',label='Exploratory 3% diagnostic target')
ax.set(xlabel='Solid elements per ply thickness', ylabel='Axial stiffness difference (%)',title='D9B | Convergence gap; not full verification')
ax.legend();ax.grid(axis='y',alpha=.3)
fig.tight_layout();fig.savefig(root/'H5C9I_D9B_02_relative_gap.png',dpi=200);plt.close(fig)
valid=[(nx,nz,v['energy']) for (nx,nz),v in items.items() if np.isfinite(v['energy'])]
if valid:
    fig,ax=plt.subplots(figsize=(8,4.5))
    for nz in sorted(set(n for _,n,_ in valid)):
        pts=sorted((nx,ratio*100) for nx,n,ratio in valid if n==nz)
        ax.plot([p[0] for p in pts],[p[1] for p in pts],'o-',label='nz=%d'%nz)
    ax.set(xlabel='Axial divisions nx',ylabel='ALLAE/ALLIE (%)',title='D9B | Artificial energy (only reported values)')
    ax.legend();ax.grid(alpha=.3);fig.tight_layout()
    fig.savefig(root/'H5C9I_D9B_03_artificial_energy.png',dpi=200);plt.close(fig)
else:
    print('ALLAE not reported: no artificial-energy plot; missing is not zero')
with (root/'H5C9I_D9B_convergence_summary.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['nz_per_ply','K_nx48_N_per_mm','K_nx96_N_per_mm','relative_gap_percent'])
    for nz in nzs:
        writer.writerow([nz,items[(48,nz)]['k'],items[(96,nz)]['k'],100*abs(items[(96,nz)]['k']-items[(48,nz)]['k'])/abs(items[(48,nz)]['k'])])
print('Saved D9B comparison plots and summary in Mac project root')
