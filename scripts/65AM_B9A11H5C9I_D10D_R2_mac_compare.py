import argparse, csv, json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

R1='H5C9I_D10D_R1_facet_n2s_probe_all_RP.csv'
R2='H5C9I_D10D_R2_n2s_gauge_probe_audit.csv'

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def col(rows,name):
    return np.asarray([float(row[name]) for row in rows],dtype=float)

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=180)
    plt.close(fig)
    print('PLOT:',path)

def run(root):
    r1=root/'results'/'H5C9I_D10D_R1'/'csv'/R1
    r2root=root/'results'/'H5C9I_D10D_R2'
    r2=r2root/'csv'/R2
    plots=r2root/'plots'
    summaries=r2root/'summaries'
    plots.mkdir(parents=True,exist_ok=True)
    summaries.mkdir(parents=True,exist_ok=True)
    if not r1.exists() or not r2.exists():
        raise FileNotFoundError('Copy both R1 and R2 exported histories into their results/.../csv/ folders: %s, %s'%(r1,r2))
    rows={'Original N2S':read(r1),'N2S + U3 gauge':read(r2)}
    stats={}
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for label,data in rows.items():
        x=-col(data,'RP_LOAD_U2_mm')
        y=np.abs(col(data,'RP_LOAD_RF2_N'))
        ax.plot(x,y,'-o',ms=2.5,label=label)
        if abs(x[-1])<1e-12: raise RuntimeError('Zero final displacement in '+label)
        stats[label]={'final_U2_mm':float(x[-1]),'final_load_N':float(y[-1]),'K_secant_N_per_mm':float(y[-1]/x[-1]),
                      'contact_pressure_max_MPa':float(col(data,'max_CPRESS_MPa')[-1]),
                      'max_abs_force_imbalance_N':float(np.max(np.abs(col(data,'RF2_sum_N'))))}
    ax.set(xlabel='Loading displacement magnitude (mm)',ylabel='Loading reaction magnitude (N)',title='D10D-R2: effect of one out-of-plane gauge')
    ax.legend();ax.grid(alpha=.3)
    save(fig,plots/'D10D_R2_01_load_reaction_compare.png')

    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for label,data in rows.items():
        x=-col(data,'RP_LOAD_U2_mm')
        y=col(data,'max_CPRESS_MPa')
        ax.plot(x,y,'-o',ms=2.5,label=label)
    ax.set(xlabel='Loading displacement magnitude (mm)',ylabel='Maximum CPRESS (MPa)',title='D10D-R2: contact pressure comparison')
    ax.legend();ax.grid(alpha=.3)
    save(fig,plots/'D10D_R2_02_pressure_compare.png')

    data=rows['N2S + U3 gauge']
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    x=-col(data,'RP_LOAD_U2_mm')
    ax.plot(x,col(data,'U3_node25_mm'),'-o',ms=2.5,label='U3 at node 25')
    ax.plot(x,col(data,'max_abs_U3_beam_mm'),'-o',ms=2.5,label='Max |U3| across beam')
    ax.set(xlabel='Loading displacement magnitude (mm)',ylabel='Out-of-plane displacement (mm)',title='D10D-R2: residual out-of-plane drift')
    ax.legend();ax.grid(alpha=.3)
    save(fig,plots/'D10D_R2_03_out_of_plane_motion.png')

    fig,ax=plt.subplots(figsize=(7.5,4.5))
    ax.plot(x,col(data,'RF3_gauge_node49_N'),'-o',ms=2.5,label='RF3 on added gauge at node 49')
    ax.axhline(0,ls='--',color='gray',lw=1)
    ax.set(xlabel='Loading displacement magnitude (mm)',ylabel='Gauge reaction RF3 (N)',title='D10D-R2: force introduced by gauge')
    ax.legend();ax.grid(alpha=.3)
    save(fig,plots/'D10D_R2_04_gauge_reaction.png')

    stats['relative_secant_stiffness_change_percent']=100.0*(stats['N2S + U3 gauge']['K_secant_N_per_mm']/stats['Original N2S']['K_secant_N_per_mm']-1)
    stats['R2_gauge_reaction_final_N']=float(col(data,'RF3_gauge_node49_N')[-1])
    stats['R2_max_abs_U3_beam_final_mm']=float(col(data,'max_abs_U3_beam_mm')[-1])
    (summaries/'D10D_R2_comparison.json').write_text(json.dumps(stats,indent=2))
    print('SUMMARY:',json.dumps(stats,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',default='.')
    a=ap.parse_args()
    run(Path(a.project).expanduser().resolve())
