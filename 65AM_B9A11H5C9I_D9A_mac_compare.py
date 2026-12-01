from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
p=root/'H5C9I_D9A_elastic_audit.csv'
if not p.is_file():
    raise FileNotFoundError('Copy H5C9I_D9A_elastic_audit.csv from Windows to Mac project root.')
d=pd.read_csv(p)
fig,ax=plt.subplots(figsize=(8,4.5))
labels=[];vals=[]
for nx in [48,96]:
    for typ in ['C3D8R','C3D8I']:
        r=d[d.job.str.contains('nx%d_%s_'%(nx,typ))]
        if r.empty: raise ValueError('Missing %s nx%d'%(typ,nx))
        labels.append('nx%d / %s'%(nx,typ));vals.append(float(r.stiffness_N_per_mm.iloc[0]))
ax.bar(labels,vals)
ax.set_ylabel('Undamaged stiffness (N/mm)')
ax.set_title('D9A | Element formulation comparison before delamination')
ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.25)
fig.tight_layout();fig.savefig(root/'H5C9I_D9A_element_stiffness.png',dpi=180)
print(d[['job','stiffness_N_per_mm','ALLAE_over_ALLIE']].to_string(index=False))
