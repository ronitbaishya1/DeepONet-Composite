#!/usr/bin/env python3
"""Plot only actual FEM delamination ODB results; no fake hybrid data. Produces GIF if possible."""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

REQUIRED=('load_step','load_N','deflection_mm','strain_11','stress_11_MPa','tau_interlaminar_MPa','failure_index','delamination_area_mm2')

def validate(root):
    infile=root/'H5C9I_FEM_failure_history.csv'
    if not infile.is_file():
        raise FileNotFoundError('NO real FEM history yet. On Windows run the Abaqus job and extract its ODB; copy H5C9I_FEM_failure_history.csv to '+str(root))
    df=pd.read_csv(infile)
    absent=[k for k in REQUIRED if k not in df.columns]
    if absent:raise ValueError('Missing CSV columns: '+', '.join(absent))
    if len(df)<3:raise ValueError('Too few real load increments')
    if not np.isfinite(df[list(REQUIRED)].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite actual Abaqus data; inspect export')
    return df

def plotpair(x,y,xlabel,ylabel,heading,p):
    fig,ax=plt.subplots(figsize=(7.3,4.5))
    ax.plot(x,y,'o-',markersize=3)
    ax.set(xlabel=xlabel,ylabel=ylabel,title=heading)
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(p,dpi=180);plt.close(fig)

def make_gif(root,out):
    framepath=root/'H5C9I_FEM_profile_frames.csv'
    if not framepath.is_file():
        print('ANIMATION SKIPPED: actual H5C9I_FEM_profile_frames.csv not present');return
    df=pd.read_csv(framepath)
    keys=('load_step','node_id','x_mm','z_mm','u1_mm','u3_mm')
    if any(x not in df.columns for x in keys):
        print('ANIMATION SKIPPED: incomplete real profile CSV');return
    from matplotlib.animation import FuncAnimation,PillowWriter
    frames=sorted(df.load_step.unique());first=df[df.load_step==frames[0]].sort_values('x_mm');
    fig,ax=plt.subplots(figsize=(9,3.8));ax.plot(first.x_mm,first.z_mm,'--',linewidth=1.2,label='Reference upper surface')
    line,=ax.plot([],[],'o-',markersize=2,label='FEM deformed')
    allx=df.x_mm+df.u1_mm;allz=df.z_mm+df.u3_mm
    dx=max(float(allx.max()-allx.min()),1.);dz=max(float(allz.max()-allz.min()),.1)
    ax.set_xlim(allx.min()-.05*dx,allx.max()+.05*dx)
    ax.set_ylim(min(df.z_mm.min(),allz.min())-.25*max(dz,1),max(df.z_mm.max(),allz.max())+.25*max(dz,1))
    ax.set(xlabel='x (mm)',ylabel='z (mm)',title='Actual Abaqus upper-surface deformation (not damage contours)')
    ax.legend(loc='best');ax.grid(alpha=.2)
    def update(i):
        sub=df[df.load_step==frames[i]].sort_values('x_mm')
        line.set_data(sub.x_mm+sub.u1_mm,sub.z_mm+sub.u3_mm)
        ax.set_title('Actual Abaqus upper-surface deformation | load frame %s'%str(frames[i]));return (line,)
    anim=FuncAnimation(fig,update,frames=len(frames),interval=100,blit=False)
    try:
        anim.save(str(out/'H5C9I_D1_FEM_deformation.gif'),writer=PillowWriter(fps=8))
        print('ANIMATION:',out/'H5C9I_D1_FEM_deformation.gif')
    except Exception as e:print('ANIMATION SKIPPED (Pillow/Matplotlib support):',e)
    plt.close(fig)

def make_damage_gif(root,out):
    f=root/'H5C9I_FEM_damage_frames.csv'
    if not f.is_file():
        print('DAMAGE ANIMATION SKIPPED: real H5C9I_FEM_damage_frames.csv missing');return
    data=pd.read_csv(f)
    required=('load_step','element_id','x_mm','y_mm','SDEG')
    if any(k not in data.columns for k in required):
        print('DAMAGE ANIMATION SKIPPED: incomplete spatial damage file');return
    from matplotlib.animation import FuncAnimation,PillowWriter
    frames=sorted(data.load_step.unique());fig,ax=plt.subplots(figsize=(9,4))
    ax.set(xlabel='x (mm)',ylabel='y (mm)',title='Actual Abaqus cohesive damage evolution (SDEG)')
    xmin,xmax=data.x_mm.min(),data.x_mm.max();ymin,ymax=data.y_mm.min(),data.y_mm.max()
    ax.set_xlim(xmin-.03*(xmax-xmin),xmax+.03*(xmax-xmin))
    ax.set_ylim(ymin-.15*max(ymax-ymin,1),ymax+.15*max(ymax-ymin,1))
    sc=ax.scatter([],[],c=[],vmin=0,vmax=1,s=100,marker='s')
    fig.colorbar(sc,ax=ax,label='Cohesive damage SDEG (0–1)')
    def update(i):
        d=data[data.load_step==frames[i]].sort_values('element_id')
        sc.set_offsets(d[['x_mm','y_mm']].to_numpy())
        sc.set_array(d['SDEG'].to_numpy())
        ax.set_title('Actual Abaqus cohesive damage (SDEG) | load frame '+str(frames[i]))
        return (sc,)
    ani=FuncAnimation(fig,update,frames=len(frames),interval=100,blit=False)
    try:
        ani.save(str(out/'H5C9I_D1_FEM_delamination_growth.gif'),writer=PillowWriter(fps=8))
        print('DAMAGE ANIMATION:',out/'H5C9I_D1_FEM_delamination_growth.gif')
    except Exception as e:print('DAMAGE ANIMATION SKIPPED:',e)
    plt.close(fig)

def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['selftest','check','run'],required=True);a.add_argument('--project',default='.')
    args=a.parse_args();root=Path(args.project).resolve()
    if args.stage=='selftest':
        assert len(REQUIRED)==8
        print('SELFTEST PASS: required-column schema; no scientific results generated');return
    df=validate(root);print('SCHEMA PASS: %d FEM history rows loaded; verify against Abaqus ODB provenance'%len(df))
    if args.stage=='check':return
    out=root/'results'/'65AM_B9_coupled_feasibility'/'B9A11H5C9I'/'delamination_FEM_reference01'
    out.mkdir(parents=True,exist_ok=True)
    plotpair(df.strain_11,df.stress_11_MPa,'LE11 (dimensionless)','S11 (MPa)','FEM: local stress–strain (selected ply element)',out/'01_FEM_stress_strain.png')
    plotpair(df.deflection_mm,df.load_N,'midspan deflection (mm)','load reaction (N)','FEM: load–deflection',out/'02_FEM_load_deflection.png')
    plotpair(df.deflection_mm,df.tau_interlaminar_MPa,'deflection (mm)','|S13| from lower ply (MPa)','FEM: local shear-stress proxy (not ILSS)',out/'03_FEM_interlaminar_shear_proxy.png')
    fig,axs=plt.subplots(2,1,figsize=(7.3,6.3),sharex=True)
    axs[0].plot(df.deflection_mm,df.failure_index,'o-',markersize=3)
    axs[0].axhline(1,linestyle='--',linewidth=1,label='initiation threshold')
    axs[0].set(ylabel='cohesive QUADS criterion',title='FEM: initiation and delamination')
    axs[0].legend();axs[0].grid(alpha=.2)
    axs[1].plot(df.deflection_mm,df.delamination_area_mm2,'o-',markersize=3)
    axs[1].set(xlabel='deflection (mm)',ylabel='cohesive area SDEG≥0.95 (mm²)');axs[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'04_FEM_initiation_delamination.png',dpi=180);plt.close(fig)
    make_gif(root,out)
    make_damage_gif(root,out)
    print('PLOTS:',out)
    if not (root/'H5C9I_HYBRID_failure_history.csv').is_file():
        print('HYBRID NOT READY: comparison script remains blocked until REAL hybrid failure history exists.')
if __name__=='__main__':main()
