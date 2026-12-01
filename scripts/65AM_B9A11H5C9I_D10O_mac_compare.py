import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAME='H5C9I_D10O'

def read(p):
    if not p.is_file():raise RuntimeError('Missing '+str(p))
    with p.open(newline='') as f:return list(csv.DictReader(f))

def inputs(root,nx):
    b=root/'results'/NAME
    rows=read(b/'csv'/('D10O_nx%d_cohesive_bins.csv'%nx))
    sums=json.loads((b/'summaries'/('D10O_nx%d_audit.json'%nx)).read_text())
    rs=[r for r in rows if abs(float(r['time_s'])-.034)<1e-8]
    rs.sort(key=lambda r:float(r['x_mm']))
    if len(rs)!=nx:raise RuntimeError('Incomplete nx%d axial bins: %d'%(nx,len(rs)))
    x=np.array([float(r['x_mm']) for r in rs]);
    q=lambda k:np.array([float(r[k]) for r in rs])
    if not np.all(np.isfinite(x)):raise RuntimeError('Nonfinite x')
    return {'x':x,'shear':q('p95_shear_MPa'),'shear_peak':q('max_shear_MPa'),
        'normal':q('p95_abs_normal_MPa'),'normal_peak':q('max_abs_normal_MPa'),
        'summary':sums}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',default='.')
    p.add_argument('--stage',required=True,choices=('selftest','run'))
    a=p.parse_args();root=Path(a.project).resolve();b=root/'results'/NAME
    vals={n:inputs(root,n) for n in (144,192)}
    for n,v in vals.items():
        print('CHECK: nx%d, max cohesive shear %0.5g MPa, p95-profile max %0.5g MPa'%(
            n,float(max(v['shear_peak'])),float(max(v['shear']))))
    if a.stage=='selftest':return
    out=b/'plots';out.mkdir(parents=True,exist_ok=True)
    for label,key,fn in [
        ('Cohesive shear traction [MPa]','shear','D10O_01_interface_shear.png'),
        ('Absolute cohesive normal traction [MPa]','normal','D10O_02_interface_normal.png'),
        ('Max cohesive shear per axial strip [MPa]','shear_peak','D10O_03_shear_hotspots.png')]:
        fig,ax=plt.subplots(figsize=(8.5,4.2))
        for nx,v in vals.items():ax.plot(v['x'],v[key],label='nx%d'%nx,linewidth=1.4)
        ax.set_xlabel('Beam x [mm]');ax.set_ylabel(label)
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/fn,dpi=175);plt.close(fig)
        print('PLOT:',fn)
    v1,v2=vals[144],vals[192]
    grid=np.linspace(.1,23.9,239)
    stats={'scope':'Elastic-only cohesive traction diagnostic, NO damage or strength calibration',
           'mesh_144':{},'mesh_192':{},'profile_comparison':{}}
    for nx,v in vals.items():
        stats['mesh_'+str(nx)]={'max_shear_MPa':float(max(v['shear_peak'])),
           'max_abs_normal_MPa':float(max(v['normal_peak'])),
           'x_at_max_shear_mm':float(v['x'][np.argmax(v['shear_peak'])])}
    for key in ('shear','normal'):
        f1=np.interp(grid,v1['x'],v1[key]);f2=np.interp(grid,v2['x'],v2[key])
        rms=float(100*np.sqrt(np.mean((f1-f2)**2))/max(np.sqrt(np.mean(f2**2)),1e-12))
        stats['profile_comparison'][key+'_RMS_relative_pct']=rms
    stats['interpretation']='Traction peaks are mesh-dependent; compare location and profile, not only maximum. Material damage thresholds are unspecified.'
    directory=b/'summaries';directory.mkdir(parents=True,exist_ok=True)
    (directory/'D10O_cohesive_mesh_comparison.json').write_text(json.dumps(stats,indent=2))
    print('SAVED: D10O_cohesive_mesh_comparison.json')

if __name__=='__main__':main()
