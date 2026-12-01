import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STEP='H5C9I_D10F'


def load_csv(path):
    if not path.is_file():raise FileNotFoundError('Missing '+str(path)+'; export from Windows first')
    with path.open(newline='') as f:return list(csv.DictReader(f))

def series(rows,key):
    try:return np.array([float(row[key]) for row in rows],dtype=float)
    except (ValueError,KeyError) as e:raise RuntimeError('CSV missing numeric '+key+': '+str(e))

def history(project,nx):
    path=project/'results'/STEP/'csv'/('D10F_nx%d_history.csv'%nx)
    if not path.exists() and nx==96:
        path=project/'results'/'H5C9I_D10E'/'csv'/'H5C9I_D10E_nx96_gauge_050_history.csv'
    if not path.exists() and nx==48:
        path=project/'results'/'H5C9I_D10D_R3'/'csv'/'H5C9I_D10D_R3_nx48_gauge_050_history.csv'
    rows=load_csv(path)
    u=np.abs(series(rows,'RP_LOAD_U2_mm'))
    f=np.abs(series(rows,'RP_LOAD_RF2_N'))
    cp=series(rows,'max_CPRESS_MPa')
    z=series(rows,'max_abs_U3_beam_mm')
    balance=np.abs(series(rows,'RF2_sum_N'))
    idx=np.argsort(u)
    u=u[idx];f=f[idx];cp=cp[idx];z=z[idx];balance=balance[idx]
    u,uniqueidx=np.unique(u,return_index=True)
    f=f[uniqueidx];cp=cp[uniqueidx];z=z[uniqueidx];balance=balance[uniqueidx]
    if u[-1]<.0495:raise RuntimeError('Incomplete displacement for nx%d'%nx)
    if f[-1]<=1e-3:raise RuntimeError('Final force not transferred at nx%d'%nx)
    return dict(nx=nx,u=u,f=f,cp=cp,z=z,balance=balance,k=float(f[-1]/u[-1]),path=str(path))

def chart(fig,where):
    fig.tight_layout();fig.savefig(where,dpi=180);plt.close(fig)
    print('PLOT:',where)

def contact_profile(project,nx,roller):
    path=project/'results'/STEP/'csv'/('D10F_nx%d_contact_nodes.csv'%nx)
    if not path.exists():return None
    rows=[r for r in load_csv(path) if r['roller']==roller]
    if not rows:return None
    groups={}
    for r in rows:
        x=float(r['x_mm']);groups.setdefault(x,[]).append(float(r['CPRESS_MPa']))
    xs=np.array(sorted(groups))
    ps=np.array([np.mean(groups[x]) for x in xs])
    return xs,ps

def stress_profile(project,nx,side,component):
    path=project/'results'/STEP/'csv'/('D10F_nx%d_interface_stress_bins.csv'%nx)
    if not path.exists():return None
    rows=[r for r in load_csv(path) if r['ply_side']==side]
    if not rows:return None
    rows.sort(key=lambda r:float(r['x_bin_center_mm']))
    return np.array([float(r['x_bin_center_mm']) for r in rows]),np.array([float(r[component+'_p95_abs_MPa']) for r in rows])

def rms_curve_gap(a,b):
    lo=max(.005,float(a['u'][0]),float(b['u'][0]));hi=min(.05,float(a['u'][-1]),float(b['u'][-1]))
    if hi<=lo:raise RuntimeError('No shared displacement range')
    xi=np.linspace(lo,hi,90)
    aa=np.interp(xi,a['u'],a['f']);bb=np.interp(xi,b['u'],b['f'])
    return float(100*np.sqrt(np.mean((aa-bb)**2))/max(np.sqrt(np.mean(bb**2)),1e-12))

def pressure_gap(project,a,b):
    ans={}
    # Interpolate mean-across-width nodal pressures on the same physical x domain.
    # This is a profile metric, not a pressure quadrature or a contact force integral.
    for role,loc in (('left_support',4),('upper_load',12),('right_support',20)):
        p=contact_profile(project,a,role);q=contact_profile(project,b,role)
        if p is None or q is None:continue
        x=np.linspace(loc-1,loc+1,161)
        v=np.interp(x,p[0],p[1]);w=np.interp(x,q[0],q[1])
        ans[role]=float(100*np.sqrt(np.mean((v-w)**2))/max(np.sqrt(np.mean(w**2)),1e-12))
    return ans

def run(project):
    output=project/'results'/STEP
    plots=output/'plots';sums=output/'summaries'
    plots.mkdir(parents=True,exist_ok=True);sums.mkdir(parents=True,exist_ok=True)
    cases={}
    for nx in (48,96,144,192):
        try:cases[nx]=history(project,nx)
        except FileNotFoundError as ex:
            print('OPTIONAL:',ex)
        except RuntimeError:
            raise
    if not all(n in cases for n in (96,144)):
        raise RuntimeError('D10F requires completed nx96 and nx144 histories before comparing')
    colors={48:'#64748b',96:'#2563eb',144:'#f97316',192:'#16a34a'}
    fig,ax=plt.subplots(figsize=(8,5))
    for nx,c in cases.items():ax.plot(c['u'],c['f'],label='nx%d'%nx,color=colors[nx],lw=1.9)
    ax.set(xlabel='Prescribed roller displacement (mm)',ylabel='Loading |RF2| (N)',title='D10F: actual Abaqus load–deflection histories');ax.grid(alpha=.2);ax.legend()
    chart(fig,plots/'D10F_01_load_deflection.png')
    fig,ax=plt.subplots(figsize=(7,4))
    nxs=sorted(cases);ax.plot(nxs,[cases[n]['k'] for n in nxs],'-o');ax.set(xticks=nxs,xlabel='Axial divisions nx',ylabel='Final secant stiffness (N/mm)',title='D10F: axial mesh refinement');ax.grid(alpha=.25)
    chart(fig,plots/'D10F_02_stiffness_vs_mesh.png')
    metrics=[]
    for a,b in zip(nxs[:-1],nxs[1:]):
        c1=cases[a];c2=cases[b]
        metrics.append({'comparison':'nx%d->nx%d'%(a,b),'coarse_nx':a,'fine_nx':b,
                        'endpoint_stiffness_gap_percent':float(100*abs(c1['k']-c2['k'])/c2['k']),
                        'full_curve_RMS_gap_percent':rms_curve_gap(c1,c2),
                        'contact_mean_width_profile_gap_percent_by_roller':pressure_gap(project,a,b)})
    fig,ax=plt.subplots(figsize=(8,4))
    labels=[r['comparison'] for r in metrics];w=.36;ind=np.arange(len(labels))
    ax.bar(ind-w/2,[r['endpoint_stiffness_gap_percent'] for r in metrics],w,label='Endpoint stiffness')
    ax.bar(ind+w/2,[r['full_curve_RMS_gap_percent'] for r in metrics],w,label='Force curve RMS')
    ax.axhline(3,color='gray',ls='--',label='Exploratory 3% marker (not certification)')
    ax.set(xticks=ind,xticklabels=labels,ylabel='Difference (%)',title='D10F: mesh-to-mesh global gaps');ax.legend();ax.grid(axis='y',alpha=.2)
    chart(fig,plots/'D10F_03_global_convergence_gaps.png')
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(nxs,[cases[n]['cp'][-1] for n in nxs],'-o')
    ax.set(xticks=nxs,xlabel='Axial divisions nx',ylabel='Reported maximum CPRESS (MPa)',title='D10F: max CPRESS is mesh-sensitive');ax.grid(alpha=.2)
    chart(fig,plots/'D10F_04_peak_CPRESS_diagnostic.png')
    fig,axes=plt.subplots(3,1,figsize=(9,9),sharex=True)
    for ax,(role,center) in zip(axes,[('left_support',4),('upper_load',12),('right_support',20)]):
        available=False
        for nx in (96,144,192):
            p=contact_profile(project,nx,role)
            if p is not None:
                x,y=p;inds=(x>=center-1)&(x<=center+1)
                ax.plot(x[inds]-center,y[inds],'-o',ms=2,label='nx%d'%nx,color=colors[nx]);available=True
        if not available:ax.text(.5,.5,'Export D10F spatial CPRESS from Windows ODB',ha='center',transform=ax.transAxes)
        ax.set_ylabel('Mean CPRESS over z (MPa)');ax.set_title(role.replace('_',' '));ax.grid(alpha=.2);ax.legend(loc='upper right') if available else None
    axes[-1].set_xlabel('Axial distance from roller centre (mm)')
    fig.suptitle('D10F: beam-surface nodal pressure profiles (not integrated force)')
    chart(fig,plots/'D10F_05_contact_pressure_profiles.png')
    fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
    for ax,side in zip(axes,('below_interface','above_interface')):
        available=False
        for nx in (96,144,192):
            p=stress_profile(project,nx,side,'S23')
            if p is not None:
                ax.plot(p[0],p[1],'-o',ms=3,color=colors[nx],label='nx%d'%nx);available=True
        if not available:ax.text(.5,.5,'Export D10F interface stress from Windows ODB',ha='center',transform=ax.transAxes)
        ax.set(ylabel='Element-mean |S23| p95 (MPa)',title=side.replace('_',' '));ax.grid(alpha=.2)
        if available:ax.legend()
    axes[-1].set_xlabel('Beam x (mm); 1 mm-wide bins')
    fig.suptitle('D10F: local material-axis S23 near ply interface; not a failure criterion')
    chart(fig,plots/'D10F_06_interface_shear_profile.png')
    fig,ax=plt.subplots(figsize=(8,4))
    for nx,c in cases.items():ax.plot(c['u'],c['z'],label='nx%d'%nx,color=colors[nx])
    ax.set(xlabel='Prescribed displacement (mm)',ylabel='max |U3| in beam (mm)',title='D10F: out-of-plane motion');ax.grid(alpha=.2);ax.legend()
    chart(fig,plots/'D10F_07_out_of_plane_motion.png')
    for n,c in cases.items():
        ratio=float(c['balance'][-1]/c['f'][-1])
        if ratio>.001:print('WARNING: force imbalance fraction at nx%d: %.4g'%(n,ratio))
    summary={'source':'Actual Abaqus-generated CSV; no synthetic scientific results',
             'scope':'Elastic three-point roller contact, axial refinement only; no damage',
             'cases':[{'nx':n,'final_displacement_mm':float(cases[n]['u'][-1]),
                        'final_load_N':float(cases[n]['f'][-1]),
                        'final_stiffness_N_per_mm':cases[n]['k'],
                        'final_max_CPRESS_MPa':float(cases[n]['cp'][-1]),
                        'max_abs_U3_mm':float(cases[n]['z'][-1])} for n in nxs],
             'pairwise':metrics,
             'limitations':['3% target is exploratory, not mesh-verification standard',
                            'Axial convergence alone does not establish contact-pressure or thickness/width convergence',
                            'CPRESS nodal profiles are not contact-force integrals',
                            'Stress S23 is in output material/local axes and cannot alone establish interlaminar strength']}
    (sums/'D10F_axial_spatial_comparison.json').write_text(json.dumps(summary,indent=2))
    print('SAVED:',sums/'D10F_axial_spatial_comparison.json')
    for row in metrics:print('PAIR:',row)

def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for nx in (96,144):
            folder=root/'results'/STEP/'csv';folder.mkdir(parents=True,exist_ok=True)
            p=folder/('D10F_nx%d_history.csv'%nx)
            header=['step_time','RP_LOAD_U2_mm','RP_LOAD_RF2_N','max_CPRESS_MPa','max_abs_U3_beam_mm','RF2_sum_N']
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=header);w.writeheader()
                for i in range(11):
                    u=.005*i
                    w.writerow(dict(step_time=.1*i,RP_LOAD_U2_mm=-u,
                                    RP_LOAD_RF2_N=-u*6000*(1-0.01*(nx==96)),
                                    max_CPRESS_MPa=300*u,max_abs_U3_beam_mm=.087*u,RF2_sum_N=0))
        run(root)
        if not (root/'results'/STEP/'plots'/'D10F_07_out_of_plane_motion.png').exists():
            raise RuntimeError('Selftest plots missing')
    print('SELFTEST PASS: diagnostic synthetic data used only in temporary directory')

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','run'],required=True);p.add_argument('--project',default='.')
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:run(Path(a.project).expanduser().resolve())

if __name__=='__main__':main()
