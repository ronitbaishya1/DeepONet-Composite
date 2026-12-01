#!/usr/bin/env python3
"""Matched NC normal and element-averaged shear operator; conventional CZM only."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, kron, eye
import PF_CZM_03F_build as F
original_nc=F.nc_setup

def averaged_setup(h):
    m,V,fix,free=original_nc(h)
    A=kron(eye(m['n'],format='csr'),csr_matrix(np.full((2,2),.5)),format='csr')
    m['Bs_raw']=m['Bs'];m['Bs']=(A@m['Bs']).tocsr()
    return m,V,fix,free

def audit():
    m,V,fix,free=averaged_setup(.0078125); rng=np.random.default_rng(41); u=rng.normal(size=m['nr'])*.001; v=rng.normal(size=m['nr']); B=m['Bs']; s=B@u; raw=m['Bs_raw']@u; assert np.max(abs(s-np.repeat(raw.reshape(-1,2).mean(1),2)))<1e-14
    w=m['wt']*18000*(1-rng.uniform(0,.5,len(s))); grad=B.T@(w*s); eps=1e-7; energy=lambda a:.5*np.dot(w,(B@a)**2); fd=(energy(u+eps*v)-energy(u-eps*v))/(2*eps); exact=grad@v; err=abs(fd-exact)/max(abs(exact),1e-12); assert err<1e-7
    return dict(averaging_error=float(np.max(abs(s-np.repeat(raw.reshape(-1,2).mean(1),2)))),virtual_work_relative_error=float(err),passed=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--out',required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);plan=Path(a.plan);digest=hashlib.sha256(plan.read_bytes()).hexdigest();tag=out/'03F1_reference_manifest.json'; meta=dict(plan_sha256=digest,formulation='NC normal; mean shear in B and transpose',audit=audit());print(meta,flush=True)
    if tag.exists():assert json.loads(tag.read_text())['plan_sha256']==digest,'Reference plan changed; use new output directory'
    elif any(out.iterdir()):raise RuntimeError('Use a fresh reference output directory')
    tag.write_text(json.dumps(meta,indent=2));
    if not a.check_only:
        F.nc_setup=averaged_setup
        try:F.reference(out,plan)
        finally:F.nc_setup=original_nc
if __name__=='__main__':main()
