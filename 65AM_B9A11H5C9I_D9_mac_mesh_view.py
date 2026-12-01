#!/usr/bin/env python3
"""Render actual D9 input mesh as an x-z cross-section and interface plan."""
import argparse
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def parse(inp):
    nodes={};elements={}; section=''
    for raw in Path(inp).read_text().splitlines():
        x=raw.strip()
        if x.startswith('**') or not x:continue
        if x.startswith('*'):
            section='N' if x.upper()=='*NODE' else ('C' if x.upper().startswith('*ELEMENT, TYPE=COH3D8') else '')
            continue
        a=[p.strip() for p in x.split(',') if p.strip()]
        if section=='N':nodes[int(a[0])]=tuple(map(float,a[1:4]))
        if section=='C':elements[int(a[0])]=[int(t) for t in a[1:9]]
    if not nodes or not elements:raise RuntimeError('Missing mesh in input')
    xs=sorted(set(round(c[0],8) for c in nodes.values()))
    ys=sorted(set(round(c[1],8) for c in nodes.values()))
    return xs,ys,nodes,elements


def run(root,save):
    decks=root/'Windows_ODBS'/'H5C9I_D9_MESH'
    if not decks.exists():decks=root/'H5C9I_D9_MESH'
    fig,axs=plt.subplots(2,1,figsize=(12,6.6),sharex=True)
    for ax,nx in zip(axs,(48,96)):
        xvals,yvals,_,coh=parse(decks/('H5C9I_D9_nx%d_1e-5.inp'%nx))
        ax.add_patch(Rectangle((0,0),24,4,facecolor='lightskyblue',alpha=.22,zorder=0))
        ax.add_patch(Rectangle((0,4),24,4,facecolor='sandybrown',alpha=.22,zorder=0))
        for x in xvals:ax.plot([x,x],[0,8],color='#64748b',lw=.30,alpha=.45)
        for z in (0,2,4,6,8):ax.plot([0,24],[z,z],color='#64748b',lw=.7,alpha=.6)
        ax.axhline(4,color='firebrick',lw=2.0,ls='--',label='COH3D8 interface (z=4 mm)')
        ax.annotate('Prescribed displacement',xy=(12,8),xytext=(9,9.2),arrowprops={'arrowstyle':'->','color':'black'},fontsize=9)
        ax.plot([0,24],[0,0],marker='^',ls='None',color='black',markersize=9)
        ax.set(ylim=(-.9,10),xlim=(-.5,24.5),ylabel='Thickness z (mm)',title='nx=%d: %d cohesive elements (across 4 width divisions)'%(nx,len(coh)))
        ax.text(.7,1.1,'Bottom solid ply',size=9)
        ax.text(.7,6.7,'Top solid ply',size=9)
    axs[-1].set_xlabel('Beam length x (mm)')
    axs[0].legend(loc='upper right',fontsize=8)
    fig.suptitle('Actual input-file mesh: two elastic C3D8R plies + one cohesive COH3D8 layer',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(save,dpi=165);plt.close(fig)
    print('MESH PREVIEW',save)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',default='.')
    p.add_argument('--output',default='H5C9I_D9_mesh_preview.png');a=p.parse_args()
    run(Path(a.folder),Path(a.output))
