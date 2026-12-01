from __future__ import print_function
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=('H5C9I_D10D_nx48_noadjust','H5C9I_D10D_nx48_adjust003','H5C9I_D10D_nx96_adjust003')

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def get(rows,key):return np.array([float(v[key]) for v in rows],dtype=float)

def save(fig,p):
    fig.tight_layout();fig.savefig(p,dpi=170);plt.close(fig);print('PLOT:',p)

def run(root):
    base=root/'results'/'H5C9I_D10D';csvdir=base/'csv';out=base/'plots';summ=base/'summaries'
    for p in (out,summ,csvdir):p.mkdir(parents=True,exist_ok=True)
    datasets={}
    for name in NAMES:
        p=csvdir/(name+'_all_RP.csv')
        if p.exists():
            rows=read(p)
            if len(rows)>1:datasets[name]=rows
        else:print('OPTIONAL NOT AVAILABLE:',p.name)
    if not datasets:
        print('No D10D ODB CSVs yet. Copy Windows exports into:',csvdir)
        return
    fig,ax=plt.subplots(figsize=(9,5));infos=[]
    for name,rows in datasets.items():
        d=-get(rows,'RP_LOAD_U2_mm');f=np.abs(get(rows,'RP_LOAD_RF2_N'))
        ax.plot(d,f,'-o',ms=2,label=name.split('D10D_')[-1]);info={'job':name,
            'final_U2_mm':float(get(rows,'RP_LOAD_U2_mm')[-1]),'final_abs_RF2_N':float(f[-1]),
            'peak_RF2_N':float(np.max(f)), 'final_CPRESS_MPa':float(get(rows,'max_CPRESS_MPa')[-1])}
        if d[-1]>1e-10 and f[-1]>0.1:info['final_secant_stiffness_N_per_mm']=float(f[-1]/d[-1])
        else:info['final_secant_stiffness_N_per_mm']=None
        infos.append(info)
    ax.set(xlabel='Loading roller downward displacement (mm)',ylabel='|RP LOAD RF2| (N)',title='D10D: bending-direction and contact-initialization pilot')
    ax.grid(alpha=.25);ax.legend(fontsize=8);save(fig,out/'D10D_01_load_deflection.png')
    fig,ax=plt.subplots(figsize=(9,5))
    for name,rows in datasets.items():
        ax.plot(get(rows,'RP_LOAD_U2_mm')*-1,get(rows,'max_CPRESS_MPa'),'-o',ms=2,label=name.split('D10D_')[-1])
    ax.set(xlabel='Loading roller downward displacement (mm)',ylabel='Maximum reported CPRESS (MPa)',title='D10D: contact pressure engagement')
    ax.legend(fontsize=8);ax.grid(alpha=.25);save(fig,out/'D10D_02_contact_pressure.png')
    fig,ax=plt.subplots(figsize=(9,5))
    for name,rows in datasets.items():
        ax.plot(get(rows,'RP_LOAD_U2_mm')*-1,np.abs(get(rows,'RF2_sum_N')),'-o',ms=2,label=name.split('D10D_')[-1])
    ax.set(xlabel='Loading roller downward displacement (mm)',ylabel='|Sum of three RP RF2| (N)',title='D10D: global roller force balance')
    ax.legend(fontsize=8);ax.grid(alpha=.25);save(fig,out/'D10D_03_force_balance.png')
    (summ/'D10D_summary.json').write_text(json.dumps(infos,indent=2))
    print('SUMMARY:',summ/'D10D_summary.json')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','run'],default='run');p.add_argument('--project',default='.')
    a=p.parse_args()
    if a.stage=='selftest':
        assert len(NAMES)==3;print('SELFTEST PASS');return
    run(Path(a.project).expanduser().resolve())
if __name__=='__main__':main()
