from __future__ import print_function
import argparse, math, json
from pathlib import Path

ROLES=('LEFT','LOAD','RIGHT')
CASES=(('facet_s2s_probe','s2s',-0.005),('facet_n2s_probe','n2s',-0.005),('facet_n2s_full','n2s',-0.05))

def patch(raw, mode, displacement):
    lines=raw.splitlines()
    for role,cx,cy in (('LEFT',4.,-3.),('LOAD',12.,7.),('RIGHT',20.,-3.)):
        cue='** D10D '+role+' analytical-size'
        ix=next(i for i,l in enumerate(lines) if l.startswith(cue))
        if lines[ix+1].strip().upper()!='*NODE':raise RuntimeError('Unexpected rigid model layout')
        a=ix+2;b=next(i for i in range(a,len(lines)) if lines[i].startswith('*'))
        if b-a!=97:raise RuntimeError('Expected 96 rigid circumference nodes and one RP for '+role)
        dtheta=math.pi/48.;adjust=3.*(1.-math.cos(dtheta))
        cy_new=cy+adjust if role!='LOAD' else cy-adjust
        for k,j in enumerate(range(a,b)):
            toks=[s.strip() for s in lines[j].split(',')]
            if len(toks)!=4:raise RuntimeError('Invalid node row in '+role)
            label=int(toks[0]);x,y,z=map(float,toks[1:])
            if k<96:
                theta=math.atan2(y-cy,x-cx)+dtheta
                xx=cx+3.*math.cos(theta);yy=cy_new+3.*math.sin(theta)
            else:
                if abs(x-cx)>1e-6 or abs(y-cy)>1e-6:raise RuntimeError('Unexpected RP center')
                xx=cx;yy=cy_new
            lines[j]='%d, %.12g, %.12g, %.12g'%(label,xx,yy,z)
    found=False
    for i,s in enumerate(lines):
        if s.upper().startswith('*CONTACT PAIR'):
            if found:raise RuntimeError('Multiple contact-pair cards')
            lines[i]='*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE='+('NODE TO SURFACE' if mode=='n2s' else 'SURFACE TO SURFACE')
            found=True
    if not found:raise RuntimeError('CONTACT PAIR missing')
    key='RP_LOAD, 2, 2, -0.05'
    if lines.count(key)!=1:raise RuntimeError('Loading DOF/target changed; inspect first')
    lines[lines.index(key)]='RP_LOAD, 2, 2, %.7g'%displacement
    return ('** R1: tangent facet rather than single contact vertex; no material changes\n'+'\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','build'],required=True)
    p.add_argument('--root',default='.')
    args=p.parse_args();root=Path(args.root).resolve()
    src=root/'H5C9I_D10D_MODELS'/'H5C9I_D10D_nx48_noadjust.inp'
    if not src.exists():raise RuntimeError('Source missing: '+str(src))
    data=src.read_text(errors='replace')
    if not ('*ELEMENT, TYPE=C3D8I' in data and '*ELEMENT, TYPE=COH3D8' in data):
        raise RuntimeError('Original glass-epoxy/cohesive elements not found')
    target=root/'H5C9I_D10D_R1_MODELS'
    for suffix,mode,displacement in CASES:
        content=patch(data,mode,displacement)
        assert 'RP_LOAD, 2, 2, %.7g'%displacement in content
        assert '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=' in content
        if args.stage=='build':
            target.mkdir(parents=True,exist_ok=True)
            dest=target/('H5C9I_D10D_R1_'+suffix+'.inp')
            if dest.exists():raise RuntimeError('Protected existing input: '+str(dest))
            dest.write_text(content)
            print('BUILT:',dest)
    print('PASS: '+args.stage+' (no original model changed)')
if __name__=='__main__':main()
