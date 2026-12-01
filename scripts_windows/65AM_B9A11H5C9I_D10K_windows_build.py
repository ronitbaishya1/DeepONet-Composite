from __future__ import print_function
import argparse
import hashlib
import json
from pathlib import Path

STEP = 'H5C9I_D10K'
CASE_SPECS = {
 'nx192_original_energy': (192,'original',False),
 'nx192_center_gauge': (192,'center',False),
 'nx144_center_gauge': (144,'center',False),
 'nx192_fine_step': (192,'original',True),
}
SOURCES = {144: 'H5C9I_D10G_nx144_analytic_050_SOURCE.inp',
           192: 'H5C9I_D10H_nx192_analytic_050_SOURCE.inp'}
ENERGY = 'ALLIE, ALLAE, ALLSE, ALLWK, ALLCD, ALLCCDW, ALLCCE, ALLCCSD, ALLFD, ALLSD, ETOTAL'

def sha256(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def transform(source, nx, gauge, fine):
    txt = source
    assert txt.count('*ENERGY OUTPUT\nALLIE, ALLAE, ALLSE, ALLWK, ALLCD') == 1, 'Unexpected reference energy request'
    assert txt.count('RP_LOAD, 2, 2, -0.05') == 1, 'Unexpected loading'
    assert txt.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE') == 1
    assert txt.count('*SURFACE, TYPE=CYLINDER') == 3
    assert '*DAMAGE' not in txt.upper()
    assert txt.count('1, 3, 3, 0.') == 1
    assert txt.count('%d, 3, 3, 0.'%(nx+1)) == 1
    if gauge == 'center':
        # Only change two U3 gauge nodes. Preserve the one U1 anchor and all contact conditions.
        nmid0=2*(nx+1)+1
        nmid24=3*(nx+1)
        txt=txt.replace('\n1, 3, 3, 0.\n', '\n%d, 3, 3, 0.\n'%nmid0, 1)
        txt=txt.replace('\n%d, 3, 3, 0.\n'%(nx+1), '\n%d, 3, 3, 0.\n'%nmid24,1)
    txt=txt.replace('ALLIE, ALLAE, ALLSE, ALLWK, ALLCD\n',ENERGY+'\n',1)
    if fine:
        # Same solver physics. Reduce maximum time increment by a factor of 10.
        assert txt.count('0.0001, 1., 1e-09, 0.01') == 1
        txt=txt.replace('0.0001, 1., 1e-09, 0.01','0.0001, 1., 1e-09, 0.001',1)
        assert txt.count('*OUTPUT, FIELD, FREQUENCY=1') == 1
        txt=txt.replace('*OUTPUT, FIELD, FREQUENCY=1','*OUTPUT, FIELD, FREQUENCY=2',1)
    return ('** D10K controlled elastic contact-energy and lateral-gauge audit\n'
            '** Source original analytical roller. No damage or material changes.\n'
            '** Changes: extra energy history; '+('centered U3 gauges; ' if gauge=='center' else 'original U3 gauges; ')+
            ('max static increment 0.001; ' if fine else 'original increment; ')+
            'field frequency '+('2' if fine else '1')+'.\n'+txt)

def audit(txt, nx, case):
    lines=txt.splitlines()
    start=lines.index('*NODE')+1
    beam=0
    for line in lines[start:]:
        if line.startswith('*'):break
        if line.strip() and not line.startswith('**'):beam+=1
    if beam!=(nx+1)*90:raise RuntimeError('Wrong beam node count %s: %d'%(case,beam))
    for q in ('ALLCCDW','ALLCCE','ETOTAL'):
        if txt.count(q)!=1:raise RuntimeError('Missing or duplicate '+q)
    if txt.count('*END STEP')!=1:raise RuntimeError('Incorrect number of Abaqus steps')
    if txt.count('RP_LOAD, 2, 2, -0.05')!=1:raise RuntimeError('Load changed')
    if txt.count('BEAM_TOP, SURF_LOAD')!=1:raise RuntimeError('Contact changed')
    return dict(case=case, nx=nx, beam_nodes=beam, input_sha256=sha256(txt),
                energy_outputs=ENERGY.split(', '),elastic_only=True)

def run(root,stage,cases):
    out=root/(STEP+'_MODELS')
    auditrows=[]
    for case in cases:
        nx,gauge,fine=CASE_SPECS[case]
        sourcepath=root/(STEP+'_SOURCE')/SOURCES[nx]
        if not sourcepath.is_file():raise FileNotFoundError('Missing source: '+str(sourcepath))
        source=sourcepath.read_text()
        generated=transform(source,nx,gauge,fine)
        job='H5C9I_D10K_'+case+'_050'
        details=audit(generated,nx,job)
        details['source_sha256']=sha256(source)
        details['gauge']=gauge
        details['reduced_step']=fine
        filename=out/(job+'.inp')
        if stage=='build':
            out.mkdir(parents=True,exist_ok=True)
            filename.write_text(generated)
        elif stage=='selftest':
            if not filename.is_file():raise FileNotFoundError('Missing model: '+str(filename))
            if filename.read_text()!=generated:raise RuntimeError('Input differs from reproducible source: '+str(filename))
        print(stage.upper(),'PASS',job,'beam nodes',details['beam_nodes'],'sha256',details['input_sha256'][:12])
        auditrows.append(details)
    if stage=='build':
        target=root/'results'/STEP/'summaries'/'D10K_build_audit.json'
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(auditrows,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='.')
    p.add_argument('--stage',choices=['build','selftest'],required=True)
    p.add_argument('--cases',default=','.join(CASE_SPECS.keys()))
    a=p.parse_args()
    cases=[x.strip() for x in a.cases.split(',') if x.strip()]
    if not cases or any(x not in CASE_SPECS for x in cases):raise RuntimeError('Unknown case. Available: '+','.join(CASE_SPECS.keys()))
    run(Path(a.root).resolve(),a.stage,cases)

if __name__=='__main__':main()
