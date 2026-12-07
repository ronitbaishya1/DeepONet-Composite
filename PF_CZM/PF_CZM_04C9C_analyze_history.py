"""Postprocess 04C9C export ZIP; supports either direct exports or enclosing ZIP."""
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_cases(path):
    with zipfile.ZipFile(path) as z:
        nested=[n for n in z.namelist() if n.endswith('/PF_CZM_04C9C_exports.zip') and not n.startswith('__MACOSX/')]
        if nested:
            with zipfile.ZipFile(io.BytesIO(z.read(nested[0]))) as inner:
                return read(inner)
        return read(z)


def read(z):
    out={}
    for name in ('PREUR','POSTUR'):
        candidates=[n for n in z.namelist() if n.split('/')[-1]=='PF04C_'+name+'.npz' and not n.startswith('__MACOSX/')]
        if len(candidates)!=1: raise ValueError('Expected one export for '+name)
        with np.load(io.BytesIO(z.read(candidates[0])),allow_pickle=False) as a:
            out[name]={k:a[k] for k in a.files}
    return out


def crossing(t,u,f,dm_t,dm,p,level):
    ans=[]
    for k in range(3):
        js=np.flatnonzero((t[:-1]>=p[k,0]-1e-7)&(t[1:]<=p[k+1,0]+1e-7)&((u[:-1]-level)*(u[1:]-level)<=0)&(u[:-1]!=u[1:]))
        if len(js)!=1: raise ValueError('Ambiguous matched displacement crossing, branch '+str(k))
        j=js[0];r=(level-u[j])/(u[j+1]-u[j]);tc=t[j]+r*(t[j+1]-t[j]);fc=f[j]+r*(f[j+1]-f[j]);ans.append(dict(time_ms=float(tc*1000),reaction_magnitude_N=float(fc),mean_D=float(np.interp(tc,dm_t,dm))))
    return ans


def main():
    p=argparse.ArgumentParser();p.add_argument('--exports',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cases=load_cases(a.exports);summary={}
    for name,s in cases.items():
        t=s['times_s'];D=s['reference_D_ip'];dm=D.mean((1,2));mx=D.max((1,2));p=s['reference_command_points_s_mm'];U=s['reference_hist_U2'];F=s['reference_hist_RF2'];ht=U[:,0];u=-U[:,1];f=-np.interp(ht,F[:,0],F[:,1]);cmd=-np.interp(ht,t,s['reference_commanded_U2_mm'])
        # Smooth-step loading reconstructed at the history time grid (not linearly interpolated).
        i=np.clip(np.searchsorted(p[:,0],ht,side='right')-1,0,len(p)-2);r=np.clip((ht-p[i,0])/(p[i+1,0]-p[i,0]),0,1);cmd=p[i,1]+(p[i+1,1]-p[i,1])*r**3*(10-15*r+6*r*r)
        peak,valley=[int(np.argmin(abs(t-x))) for x in p[1:3,0]];on=int(np.flatnonzero(mx>0)[0]);E=s['reference_hist_ALLDMD']
        summary[name]=dict(first_damage_bracket_ms=(t[on-1:on+1]*1000).tolist(),first_peak_mean_D=float(dm[peak]),unload_valley_mean_D=float(dm[valley]),unload_max_IP_increment=float((D[valley]-D[peak]).max()),min_IP_increment=float(np.diff(D,axis=0).min()),final_mean_D=float(dm[-1]),final_measured_displacement_mm=float(u[-1]),max_abs_command_tracking_error_mm=float(abs(u-cmd).max()),final_dissipation_Nmm=float(E[-1,1]),matched_0p03mm=crossing(ht,u,f,t,dm,p,.03),peak_KE_over_peak_IE=float(s['reference_hist_ALLKE'][:,1].max()/s['reference_hist_ALLIE'][:,1].max()),peak_abs_ETOTAL_over_peak_abs_ALLWK=float(abs(s['reference_hist_ETOTAL'][:,1]).max()/abs(s['reference_hist_ALLWK'][:,1]).max()))
        plots=[('force_displacement',u,f,'Measured displacement magnitude (mm)','Reaction magnitude (N)'),('damage_history',t*1000,dm,'Time (ms)','Mean SDEG'),('tracking',ht*1000,u-cmd,'Time (ms)','Measured minus commanded magnitude (mm)'),('dissipation',E[:,0]*1000,E[:,1],'Time (ms)','Damage dissipation (N mm)')]
        for title,x,y,xlab,ylab in plots:
            fig=plt.figure(title,figsize=(8,4.7));ax=fig.gca();ax.plot(x,y,label=name);ax.set_xlabel(xlab);ax.set_ylabel(ylab);ax.grid(alpha=.25);ax.legend();
            if title in ('damage_history','tracking','dissipation'): ax.axvspan(p[1,0]*1000,p[2,0]*1000,alpha=.045)
        # Actual damage maps at peak and valley for POSTUR, same scale.
        if name=='POSTUR':
            coords=s['coords_xz_mm'];xs=np.unique(coords[:,0]);zs=np.unique(coords[:,1]);grid=np.zeros((len(zs),len(xs)),int);grid[np.searchsorted(zs,coords[:,1]),np.searchsorted(xs,coords[:,0])]=np.arange(len(coords));
            for ix,stage in [(peak,'first_peak'),(valley,'unload_valley')]:
                fig,ax=plt.subplots(figsize=(9,3.4));q=ax.imshow(D[ix].mean(1)[grid],extent=[0,24,0,8],origin='lower',vmin=0,vmax=1,aspect='equal');fig.colorbar(q,ax=ax,label='Element mean SDEG');ax.set(xlabel='X (mm)',ylabel='Z (mm)',title=f'POSTUR {stage.replace("_"," ")} | {t[ix]*1000:.1f} ms');fig.tight_layout();fig.savefig(a.out/f'POSTUR_{stage}.png',dpi=180);plt.close(fig)
    for name in ('force_displacement','damage_history','tracking','dissipation'):
        fig=plt.figure(name);fig.tight_layout();fig.savefig(a.out/(name+'.png'),dpi=180);plt.close(fig)
    (a.out/'04C9C_analysis.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
