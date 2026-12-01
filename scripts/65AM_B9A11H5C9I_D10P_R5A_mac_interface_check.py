#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

XS=np.array([3.5,9.,11.5,12.5,15.,20.5])

def run(root,stage):
    inp=root/'results'/'H5C9I_D10P_R5A'/'csv'
    c=root/'results'/'H5C9I_D10P_R4C'/'csv'/'D10P_R4C_interfaces.csv'
    pts=pd.read_csv(inp/'R5A_interface_node_map.csv')
    tr=pd.read_csv(inp/'R5A_interface_U_history.csv')
    h=pd.read_csv(inp/'R5A_reference_force_history.csv')
    cb=pd.read_csv(c)
    compact=cb[(cb.method=='compact_50percent_cap')&(np.isclose(cb.displacement_mm,.045))].sort_values('boundary_id')
    assert len(compact)==6 and np.allclose(compact.x_mm.to_numpy(),XS,atol=1.e-6)
    assert pts.boundary_id.nunique()==6 and len(pts)==540 and pts.node_label.nunique()==540
    assert np.allclose(pts.groupby('boundary_id').x_mm.first().to_numpy(),XS,atol=1.e-6)
    for k,g in pts.groupby('boundary_id'):
        assert len(g)==90 and len(g[['y_mm','z_mm']].drop_duplicates())==85
        assert min(g.y_mm)==0 and max(g.y_mm)==4 and min(g.z_mm)==0 and max(g.z_mm)==8
    nframe=h.frame.nunique()
    assert nframe>20 and tr.frame.nunique()==nframe and len(tr)==nframe*540
    assert np.allclose(h.sort_values('frame').imposed_displacement_mm.to_numpy(),
                       tr.groupby('frame').imposed_displacement_mm.first().sort_index().to_numpy(),atol=1.e-8)
    for f,g in tr.groupby('frame'):
        assert len(g)==540 and g.node_label.nunique()==540
    assert tr[['U1_mm','U2_mm','U3_mm']].notna().all().all()
    assert h.imposed_displacement_mm.max()>=0.049
    print('R5A CHECK PASS: 6 interfaces, 90 distinct node labels per cut, %d complete frames'%nframe)
    if stage=='selftest':return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target=.045
    i=int((h.imposed_displacement_mm-target).abs().idxmin());f=int(h.loc[i,'frame'])
    sub=tr[tr.frame==f].copy()
    out=root/'results'/'H5C9I_D10P_R5A'
    (out/'plots').mkdir(parents=True,exist_ok=True)
    (out/'summaries').mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for ax,(bid,g) in zip(axes.flat,sub.groupby('boundary_id')):
        sc=ax.scatter(g.z_mm,g.y_mm,c=g.U2_mm,s=36)
        ax.set_title('Cut x=%.2f mm'%float(g.x_mm.iloc[0]));ax.set_xlabel('Width Z (mm)');ax.set_ylabel('Height Y (mm)')
        fig.colorbar(sc,ax=ax,label='U2 (mm)',fraction=.045,pad=.02)
    fig.suptitle('Full-FEM oracle boundary displacements near %.4f mm loading'%float(h.loc[i,'imposed_displacement_mm']))
    fig.tight_layout();fig.savefig(out/'plots'/'R5A_01_oracle_U2_cross_sections.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.2,4.3))
    for bid,g in tr.groupby('boundary_id'):
        avg=g.groupby('frame').U2_mm.mean()
        ax.plot(h.sort_values('frame').imposed_displacement_mm.to_numpy(),avg.to_numpy(),label='x=%.1f'%float(g.x_mm.iloc[0]))
    ax.set_xlabel('Imposed displacement (mm)');ax.set_ylabel('Mean cross-section U2 (mm)')
    ax.set_title('Oracle interface displacement histories');ax.legend(fontsize=8,ncol=3)
    fig.tight_layout();fig.savefig(out/'plots'/'R5A_02_oracle_U2_histories.png',dpi=170);plt.close(fig)
    result={'stage':'H5C9I_D10P_R5A','scope':'Full-FEM oracle traces; no trained NO, FE subdomain solve, or speedup yet',
      'source_boundary_stage':'R4C compact_50percent_cap','frame_near_0.045_mm':f,
      'nearest_loading_mm':float(h.loc[i,'imposed_displacement_mm']),
      'nodes_per_cut':90,'unique_yz_per_cut':85,'cohesive_duplicate_coordinates_preserved':True,
      'cut_x_mm':XS.tolist(),'nframes':int(nframe),'n_U_entries':int(len(tr)),
      'next_gate':'Obtain FE subdomain solve with oracle Dirichlet cut motion; then train and couple NO, measure residual/energy and runtime'}
    (out/'summaries'/'R5A_mac_check_audit.json').write_text(json.dumps(result,indent=2))
    print('R5A ANALYSIS PASS:',json.dumps({k:result[k] for k in ('nframes','n_U_entries','nearest_loading_mm')}))

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','run'));p.add_argument('--project',default='.')
    a=p.parse_args();run(Path(a.project).resolve(),a.stage)
if __name__=='__main__':main()
