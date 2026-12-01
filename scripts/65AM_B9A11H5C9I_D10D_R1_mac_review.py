import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=('H5C9I_D10D_R1_facet_s2s_probe','H5C9I_D10D_R1_facet_n2s_probe','H5C9I_D10D_R1_facet_n2s_full')

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    base=Path(a.project).expanduser().resolve()/'results'/'H5C9I_D10D_R1'
    csvdir=base/'csv';plots=base/'plots';summ=base/'summaries'
    for f in (csvdir,plots,summ):f.mkdir(parents=True,exist_ok=True)
    dataset=[];report=[]
    for name in NAMES:
        fn=csvdir/(name+'_all_RP.csv')
        if not fn.exists():print('Not yet available:',fn.name);continue
        with fn.open(newline='') as f: rows=list(csv.DictReader(f))
        if len(rows)<2:print('Too few rows:',fn.name);continue
        def arr(k):return np.asarray([float(r[k]) for r in rows])
        d=-arr('RP_LOAD_U2_mm');f=arr('RP_LOAD_RF2_N')
        fl=arr('RP_LEFT_RF2_N');fr=arr('RP_RIGHT_RF2_N')
        pmax=arr('max_CPRESS_MPa')
        if not all(np.isfinite(q).all() for q in (d,f,fl,fr,pmax)):raise RuntimeError('Nonfinite CSV: '+str(fn))
        label=name.split('R1_')[-1]
        dataset.append((label,d,f,fl,fr,pmax))
        report.append({'job':name,'n_frames':len(d),'final_displacement_mm':float(d[-1]),'peak_load_abs_N':float(np.abs(f).max()),'final_load_abs_N':float(abs(f[-1])),'max_contact_pressure_MPa':float(pmax.max()),'final_contact_pressure_MPa':float(pmax[-1]),'final_force_balance_abs_N':float(abs(f[-1]+fl[-1]+fr[-1]))})
    if dataset:
        fig,ax=plt.subplots(figsize=(8.5,5))
        for label,d,f,*rest in dataset:ax.plot(d,abs(f),'-o',markersize=2.5,label=label)
        ax.set(xlabel='Prescribed midspan displacement (mm)',ylabel='Loading roller |RF2| (N)',title='D10D R1: contact-geometry pilot')
        ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(plots/'D10D_R1_01_load_reaction.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.5,5))
        for label,d,f,fl,fr,pmax in dataset:ax.plot(d,np.abs(f+fl+fr),'-o',markersize=2.5,label=label)
        ax.set(xlabel='Prescribed midspan displacement (mm)',ylabel='|RF load + RF supports| (N)',title='D10D R1: roller force balance')
        ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(plots/'D10D_R1_02_force_balance.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8.5,5))
        for label,d,f,fl,fr,pmax in dataset:ax.plot(d,pmax,'-o',markersize=2.5,label=label)
        ax.set(xlabel='Prescribed midspan displacement (mm)',ylabel='Maximum CPRESS (MPa)',title='D10D R1: contact engagement')
        ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(plots/'D10D_R1_03_pressure.png',dpi=180);plt.close(fig)
    (summ/'D10D_R1_exported_history_summary.json').write_text(json.dumps(report,indent=2))
    print('RESULTS:',base)
if __name__=='__main__':main()
