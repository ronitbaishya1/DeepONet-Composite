from __future__ import print_function
import argparse
import hashlib
import json
from pathlib import Path

TAG='H5C9I_D10P_R1'
BASE={'E1':22620.0,'E2':10810.0,'G12':6130.0}
CASES={'nx144_CENTER':(144,None,0.0),'nx192_CENTER':(192,None,0.0)}
for prop in ('E1','E2','G12'):
    for sign,delta in [('LOW',-.05),('HIGH',.05)]:
        CASES['nx144_'+prop+'_'+sign]=(144,prop,delta)

def fail(s):raise RuntimeError(s)

def generate(source,nx,prop,delta):
    # Construct a genuinely healthy Abaqus/Explicit model.  QUADS is evaluated
    # AFTER the analysis from simultaneous cohesive S integration-point values.
    # The original source is retained unchanged for audit/regeneration.
    s=source.splitlines()
    evo='*DAMAGE EVOLUTION, TYPE=ENERGY, SOFTENING=LINEAR, MIXED MODE BEHAVIOR=BK, POWER=1.5'
    init='*DAMAGE INITIATION, CRITERION=QUADS'
    elastic='*ELASTIC, TYPE=TRACTION'
    req='S, SDEG, QUADSCRT, STATUS'
    if any(s.count(k)!=1 for k in (evo,init,elastic,req)):
        fail('Unexpected source: original CZM material and field output blocks missing/duplicated')
    if s.count('*STEP, NAME=D10P_EXPLICIT_CZM, NLGEOM=YES')!=1:
        fail('Source lacks matching Explicit step')

    # Remove material damage keywords + their single data lines (no softening).
    for key in (evo,init):
        i=s.index(key)
        if i+1>=len(s) or s[i+1].lstrip().startswith('*') or not s[i+1].strip():
            fail('Damage data row missing after '+key)
        del s[i:i+2]

    # Source contained a blank row immediately following the three positive
    # cohesive traction elastic constants. Abaqus 2025 rejects that empty row.
    k=s.index(elastic)
    vals=[float(v.strip()) for v in s[k+1].split(',')]
    if len(vals)!=3 or any(v<=0 for v in vals):
        fail('Cohesive stiffness requires three positive constants')
    s[k+1]=', '.join('%.10g'%v for v in vals)
    while k+2<len(s) and not s[k+2].strip():
        del s[k+2]

    idx=s.index('*ELASTIC, TYPE=ENGINEERING CONSTANTS')+1
    values=[float(x.strip()) for x in s[idx].split(',')]+[float(x.strip()) for x in s[idx+1].split(',')]
    if len(values)!=9 or any(abs(values[i]-v)>0.1 for i,v in ((0,BASE['E1']),(1,BASE['E2']),(6,BASE['G12']))):
        fail('Unexpected orthotropic elastic constants in source')
    if prop is not None:
        values[{'E1':0,'E2':1,'G12':6}[prop]]*=1+delta
    s[idx]=', '.join('%.10g'%v for v in values[:8]);s[idx+1]='%.10g'%values[8]
    s=[l.replace('*STEP, NAME=D10P_EXPLICIT_CZM, NLGEOM=YES',
                 '*STEP, NAME=D10P_R1_HEALTHY, NLGEOM=YES').replace(
                 req,'S') for l in s]
    output='\n'.join(s)+'\n'
    up=output.upper()
    if '*DAMAGE INITIATION' in up or '*DAMAGE EVOLUTION' in up or any(k in up for k in ('SDEG','QUADSCRT')):
        fail('Healthy input still contains damage or unsupported output keyword')
    if '*ELEMENT OUTPUT, ELSET=COH_ALL\nS\n' not in output:
        fail('Healthy model must request cohesive S output alone')
    if '*ELASTIC, TYPE=TRACTION\n162150, 162150, 162150\n*' not in output:
        fail('Invalid cohesive material data block')
    if 'RP_LOAD, 2, 2, -0.08' not in output:fail('Wrong imposed displacement')
    if '*DYNAMIC, EXPLICIT' not in output:fail('Wrong solver')
    return output,dict(nx=nx,property=prop,variation=delta,
                       E1=values[0],E2=values[1],G12=values[6],
                       cohesive_K_MPa_per_mm=vals,
                       damage_initiation_in_Abaqus=False,damage_evolution=False,
                       offline_quadratic_stress_screening=True,
                       trial_cohesive_strengths_MPa=[20.,8.,8.],
                       sha256=hashlib.sha256(output.encode()).hexdigest())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('selftest','build'),required=True)
    p.add_argument('--root',default='.')
    p.add_argument('--cases',default='nx144_CENTER,nx192_CENTER')
    a=p.parse_args();root=Path(a.root).resolve()
    cases=[q.strip() for q in a.cases.split(',') if q.strip()]
    if not cases or any(q not in CASES for q in cases):fail('Invalid cases; choose '+','.join(CASES))
    report=[]
    for q in cases:
        nx,prop,delta=CASES[q]
        source=root/(TAG+'_SOURCE')/('nx%d_CZM_source.inp'%nx)
        out=root/(TAG+'_MODELS')/(TAG+'_'+q+'_080.inp')
        if not source.is_file():fail('Missing source '+str(source))
        text,info=generate(source.read_text(),nx,prop,delta)
        info['case']=q
        if a.stage=='selftest':
            if not out.is_file() or out.read_text()!=text:fail('Mismatch or missing input '+str(out))
        else:
            out.parent.mkdir(parents=True,exist_ok=True);out.write_text(text)
        print('PASS:',q,'E1 E2 G12',info['E1'],info['E2'],info['G12'])
        report.append(info)
    if a.stage=='build':
        dest=root/'results'/TAG/'summaries'
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'D10P_R1_build_audit.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
