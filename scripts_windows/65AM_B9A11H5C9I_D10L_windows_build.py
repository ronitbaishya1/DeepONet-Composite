from __future__ import print_function
import argparse, hashlib, json
from pathlib import Path

TAG = 'H5C9I_D10L'
CASES = {
    'nx144_T010': (144, 0.010),
    'nx192_T010': (192, 0.010),
    'nx192_T030': (192, 0.030),
}

def digest(data):
    return hashlib.sha256(data.encode('utf-8')).hexdigest()

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def get_between(lines, start, end):
    try: a = next(i for i,s in enumerate(lines) if s.strip().upper()==start)
    except StopIteration: raise RuntimeError('Missing '+start)
    try: b = next(i for i in range(a+1,len(lines)) if lines[i].strip().upper()==end)
    except StopIteration: raise RuntimeError('Missing '+end)
    return lines[a+1:b]

def parse_model(source, nx):
    lines = source.splitlines()
    require(source.count('*STEP, NAME=D10D_ELASTIC_CONTACT')==1, 'Not original D10K source')
    require(source.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE')==1, 'Contact mismatch')
    require(source.count('*ELEMENT, TYPE=C3D8I')==1, 'C3D8I mismatch')
    require(source.count('*ELEMENT, TYPE=COH3D8')==1, 'COH3D8 mismatch')
    require('*DAMAGE' not in source.upper(), 'Damage is active; stop')
    require('*DENSITY' not in source.upper(), 'Source already has density; review manually')
    require('RP_LOAD, 2, 2, -0.05' in source, 'Load mismatch')
    require('BEAM_BOTTOM, SURF_LEFT' in source and 'BEAM_TOP, SURF_LOAD' in source, 'Rollers mismatch')
    require('*SURFACE, TYPE=CYLINDER, NAME=SURF_LOAD' in source, 'Not analytical rollers')
    # Preserve original centered lateral gauges and boundary conditions exactly.
    bcs = get_between(lines, '*BOUNDARY', '*OUTPUT, FIELD, FREQUENCY=1')
    bcs = [s for s in bcs if s.strip() and not s.lstrip().startswith('**')]
    loading = [s for s in bcs if s.strip().upper().startswith('RP_LOAD, 2, 2,')]
    require(len(loading)==1 and loading[0].split(',')[-1].strip()=='-0.05', 'Expected 0.05 mm load')
    hold = [s for s in bcs if s not in loading]
    require('RP_LEFT, 1, 6, 0.' in hold and 'RP_RIGHT, 1, 6, 0.' in hold, 'Fixture BCs missing')
    require(any(', 3, 3, 0.' in s for s in hold if s[:1].isdigit()), 'U3 gauges absent')
    require(len(hold)>=7, 'Unexpected BC count')
    return lines,hold,loading[0]

def make_case(source, nx, period, rho_ply, rho_coh):
    lines, hold, loading = parse_model(source,nx)
    i = next(i for i,s in enumerate(lines) if s.startswith('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS'))
    # In Explicit, CONTACT PAIR is history data, not model data. Remove the Standard card here.
    model = lines[:i]
    model_text = '\n'.join(model)+'\n'
    for mat,rho in [('PLY_MAT',rho_ply),('COH_MAT',rho_coh)]:
        token='*MATERIAL, NAME='+mat+'\n'
        require(model_text.count(token)==1,'Missing or repeated material '+mat)
        model_text=model_text.replace(token,token+'*DENSITY\n%.12g\n'%rho)
    # These two materials are unchanged elastically; density is the only new material property.
    new = [
      '** D10L: Elastic three-point contact in Abaqus/Explicit, no damage, no mass scaling',
      '** Derived from D10K centered-gauge Standard model; physical density assumptions must be validated',
      '** Beam 24x4x8 mm; R=3 mm analytical rollers; imposed U2=-0.05 mm',
      '*AMPLITUDE, NAME=D10L_RAMP, DEFINITION=SMOOTH STEP',
      '0., 0.', '%.12g, 1.'%period,
      '*STEP, NAME=D10L_EXPLICIT_CONTACT, NLGEOM=YES',
      '*DYNAMIC, EXPLICIT',
      ', %.12g'%period,
      '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, MECHANICAL CONSTRAINT=KINEMATIC',
      'SURF_LEFT, BEAM_BOTTOM', 'SURF_LOAD, BEAM_TOP', 'SURF_RIGHT, BEAM_BOTTOM',
      '*BOUNDARY',
    ]
    new.extend(hold)
    new.extend([
      '*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=D10L_RAMP',
      loading,
      '*OUTPUT, FIELD, NUMBER INTERVAL=40',
      '*NODE OUTPUT', 'U, V, RF',
      '*ELEMENT OUTPUT, ELSET=PLY_ALL', 'S, LE',
      '*ELEMENT OUTPUT, ELSET=COH_ALL', 'S',
      '*CONTACT OUTPUT', 'CSTRESS, CDISP',
      '*OUTPUT, HISTORY, TIME INTERVAL=%.12g'%(period/200.),
      '*NODE OUTPUT, NSET=RP_LOAD', 'U2, RF2',
      '*ENERGY OUTPUT',
      'ALLIE, ALLKE, ALLAE, ALLSE, ALLWK, ALLVD, ALLFD, ALLPW, ALLCW, ALLMW, ETOTAL',
      '*END STEP',
    ])
    out=model_text+'\n'.join(new)+'\n'
    require(out.count('*DYNAMIC, EXPLICIT')==1 and '*STATIC' not in out, 'Incorrect procedure conversion')
    require(out.count('*CONTACT PAIR')==1 and out.index('*CONTACT PAIR')>out.index('*STEP, NAME=D10L'), 'Contact card location incorrect')
    require('*DAMAGE' not in out.upper() and '*MASS SCALING' not in out.upper(), 'Unexpected damage or mass scaling')
    require(out.count('*DENSITY')==2 and out.count('*ELEMENT, TYPE=C3D8I')==1, 'Constitutive mismatch')
    require(out.count('*SURFACE, TYPE=CYLINDER')==3, 'Rollers missing')
    require(out.count('*RIGID BODY, ANALYTICAL SURFACE=')==3, 'Rigid bodies missing')
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['build','selftest'])
    p.add_argument('--root',default='.')
    p.add_argument('--rho-ply',type=float,default=1.9e-9)
    p.add_argument('--rho-coh',type=float,default=1.2e-9)
    a=p.parse_args()
    require(0<a.rho_ply<1e-6 and 0<a.rho_coh<1e-6, 'Density must be positive tonne/mm^3')
    root=Path(a.root).resolve()
    records=[]
    for name,(nx,period) in CASES.items():
        src=root/'H5C9I_D10L_SOURCE'/('H5C9I_D10K_nx%d_center_gauge_050.inp'%nx)
        require(src.is_file(), 'Missing source '+str(src))
        source=src.read_text()
        result=make_case(source,nx,period,a.rho_ply,a.rho_coh)
        job=TAG+'_'+name+'_050'
        dest=root/'H5C9I_D10L_MODELS'/(job+'.inp')
        if a.stage=='build':
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(result)
        else:
            require(dest.is_file(), 'Missing model: '+str(dest)+'; use --stage build')
            require(dest.read_text()==result, 'Model differs from generated case '+name+'; use --stage build')
        info={'case':name,'job':job,'source':src.name,'nx':nx,'period_s':period,
              'rho_ply_tonne_per_mm3':a.rho_ply,'rho_coh_tonne_per_mm3':a.rho_coh,
              'source_sha256':digest(source),'model_sha256':digest(result),
              'no_mass_scaling':True,'no_damage':True,'centered_gauges':True,
              'status':'input generation checked; Abaqus data check still required'}
        records.append(info)
        print('PASS',a.stage,job,'nx',nx,'period',period,'bytes',len(result))
    if a.stage=='build':
        dest=root/'results'/TAG/'summaries'/'D10L_build_audit.json'
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(records,indent=2))
        print('AUDIT',dest)

if __name__=='__main__': main()
