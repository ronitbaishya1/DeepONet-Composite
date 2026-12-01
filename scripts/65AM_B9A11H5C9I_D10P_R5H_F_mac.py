"""Audit fixed-cut K11 repeatability, tracking and mixed-response scaling."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIDES = ("LOCAL","EXTERIOR")
LEVEL2 = ("A2","B2","MIX2")


def get(z,key):
    return json.loads(z.read(key+".json"))


def tensor(rows,nodes,nframes):
    array = np.asarray([[field[str(n)] for n in nodes] for field in rows],dtype=float)
    if array.shape!=(nframes,len(nodes),3) or not np.isfinite(array).all():
        raise ValueError("Wrong K11 nodal field shape or nonfinite value.")
    return array


def pair(z,job,nodes,nframes):
    return {side: pack(get(z,job+"_"+side),nodes,nframes) for side in SIDES}


def pack(fields,nodes,nframes):
    return {k:tensor(fields[k],nodes,nframes) for k in ("u","rf")}


def rms(a,axis=None):
    return np.sqrt(np.mean(np.sum(a*a,axis=-1),axis=axis))


def ratio(a,b):
    return float(a/b) if b>0 else None


def resultant(pair_data):
    return pair_data["LOCAL"]["rf"]+pair_data["EXTERIOR"]["rf"]


def discrepancy(mixed,a,b,base,side):
    return mixed[side]["rf"]-a[side]["rf"]-b[side]["rf"]+base[side]["rf"]


def ramp(t):
    x = np.clip((t-.0065)/(t[-1]-.0065),0,1)
    return x**3*(10.-15.*x+6.*x*x)


def track(trial,baseline,command,window,active):
    rows = {}
    for side in SIDES:
        measured = (trial[side]["u"]-baseline[side]["u"])[window][:,active]
        expected = command[window][:,active]
        d = float(rms(expected))
        rows[side] = dict(measured_increment_rms_mm=float(rms(measured)),
                         command_increment_rms_mm=d,
                         relative_tracking_error=ratio(rms(measured-expected),d),
                         cosine=ratio(np.vdot(measured,expected),
                                      np.linalg.norm(measured)*np.linalg.norm(expected)))
    return rows


def save(fig,dirpath,name):
    fig.savefig(dirpath/name,dpi=180,facecolor="white")
    plt.close(fig)


def plot_all(plots,t,window,active,groups,terms,command_f,base,base_r):
    color = {"Original":"#345d78","Repeat":"#936121","2×":"#087d78"}
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,key in zip(axes,("Baseline","Mixed")):
        for name,field in groups[key].items():
            ax.plot(t*1000,rms(resultant(field),axis=1),
                    color=color[name],ls="--" if name=="Repeat" else "-",
                    label=name,lw=1.7)
        ax.set(title=key+" force balance",xlabel="Time (ms)",
               ylabel="Nodal force mismatch RMS (N)")
        ax.grid(axis="y",alpha=.24)
        ax.legend(frameon=False)
    save(fig,plots,"01_repeat_force_balance.png")

    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,side in zip(axes,SIDES):
        for name,values in terms[side].items():
            ax.plot(t*1000,rms(values,axis=1),label=name,lw=1.55)
        ax.set(title=side.title()+" exterior-force terms" if side=="EXTERIOR" else "Local force terms",
               xlabel="Time (ms)",ylabel="Nodal reaction difference RMS (N)")
        ax.grid(axis="y",alpha=.24)
    axes[-1].legend(frameon=False,fontsize=7)
    save(fig,plots,"02_repeatability_vs_mixed_difference.png")

    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    trial = "2×" if "2×" in groups["Mixed"] else "Repeat"
    zero = base_r
    command = command_f["MIX2" if trial=="2×" else "MIX_R"]
    for ax,side in zip(axes,SIDES):
        original = groups["Mixed"]["Original"][side]["u"]-base[side]["u"]
        current = groups["Mixed"][trial][side]["u"]-zero[side]["u"]
        ax.plot(t[window]*1000,rms(command[window][:,active],axis=1),
                color="#252f40",label="Prescribed · selected run",lw=2)
        ax.plot(t[window]*1000,rms(current[window][:,active],axis=1),
                color=color[trial],ls="--",label="Abaqus · "+trial,lw=1.65)
        ax.plot(t[window]*1000,rms(original[window][:,active],axis=1),
                color=color["Original"],label="Abaqus · original",lw=1.5)
        ax.set(title=side.title()+" mixed displacement increment",
               xlabel="Time (ms)",ylabel="Active-node RMS (mm)")
        ax.grid(axis="y",alpha=.24)
    axes[-1].legend(frameon=False,fontsize=8)
    save(fig,plots,"03_displacement_increment_tracking.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r5hc",type=Path,required=True)
    parser.add_argument("--r5he",type=Path,required=True)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()

    with ZipFile(args.r5hc) as c, ZipFile(args.r5he) as e, ZipFile(args.bundle) as f:
        cp,ep,fp = (get(z,name) for z,name in (
            (c,"R5HC_K11_plan"),(e,"R5HE_K11_plan"),(f,"R5HF_K11_plan")))
        nodes = fp["nodes"]
        t = np.asarray(fp["times_s"])
        if (any(p["case"]!="K11" or p["variant"]!="FIXED" for p in (cp,ep,fp))
            or cp["cut"]!=nodes or ep["cut"]!=nodes or cp["times_s"]!=fp["times_s"]
            or ep["times_s"]!=fp["times_s"] or cp["frozen"]!=fp["frozen"]
            or ep["frozen"]!=fp["frozen"]
            or cp["cut_xyz_mm"]!=fp["xyz_mm"] or ep["cut_xyz_mm"]!=fp["xyz_mm"]
            or cp["reference_command_u"]!=ep["reference_command_u"]
            or ep["probe_coefficients_mm"]["MIX"]!=fp["original_coefficients_mm"]):
            raise ValueError("R5H-C, R5H-E and R5H-F archives do not describe the same fixed K11 case.")
        window = t>=.0065-2e-7
        active = ~np.isin(nodes,fp["frozen"])
        base = {side: pack(cp["baseline"][side],nodes,len(t)) for side in SIDES}
        a = pair(c,"R5HC_SM",nodes,len(t))
        b = pair(e,"R5HE_BP",nodes,len(t))
        mix = pair(e,"R5HE_MIX",nodes,len(t))
        base_r = pair(f,"R5HF_BASE_R",nodes,len(t))
        mix_r = pair(f,"R5HF_MIX_R",nodes,len(t))
        present = {trial for trial in LEVEL2 if any(
            "R5HF_{}_{}.json".format(trial,side) in f.namelist() for side in SIDES)}
        if present and present!=set(LEVEL2):
            raise ValueError("The amplitude batch export is incomplete.")
        large = {k:pair(f,"R5HF_"+k,nodes,len(t)) for k in LEVEL2} if present else {}

    amp = fp["original_coefficients_mm"]
    a_dir = np.asarray([cp["direction"][str(n)] for n in nodes])
    b_dir = np.asarray([ep["b_direction"][str(n)] for n in nodes])
    shape = {"MIX_R":amp[0]*a_dir+amp[1]*b_dir,
             "A2":2*amp[0]*a_dir,"B2":2*amp[1]*b_dir,
             "MIX2":2*(amp[0]*a_dir+amp[1]*b_dir)}
    for label,expected in shape.items():
        observed = [fp["command_terminal_mm"][label][str(n)] for n in nodes]
        if not np.allclose(expected,observed,rtol=0,atol=1e-15):
            raise ValueError("Unexpected prescribed R5H-F command: "+label)
    command = {key:ramp(t)[:,None,None]*delta[None] for key,delta in shape.items()}
    groups = {"Baseline":{"Original":base,"Repeat":base_r},
              "Mixed":{"Original":mix,"Repeat":mix_r}}
    if large:
        groups["Mixed"]["2×"] = large["MIX2"]
    terms, stats = {}, {}
    for side in SIDES:
        dr0 = base_r[side]["rf"]-base[side]["rf"]
        drm = mix_r[side]["rf"]-mix[side]["rf"]
        d = discrepancy(mix,a,b,base,side)
        d_r = discrepancy(mix_r,a,b,base_r,side)
        ref = float(rms(d[window]))
        shift = float(rms((d_r-d)[window]))
        stats[side] = {
            "baseline_repeat_RF_difference_RMS_N":float(rms(dr0[window])),
            "mixed_repeat_RF_difference_RMS_N":float(rms(drm[window])),
            "original_mixed_nonadditivity_RMS_N":ref,
            "repeat_nonadditivity_RMS_N":float(rms(d_r[window])),
            "repeat_shift_in_nonadditivity_RMS_N":shift,
            "repeat_shift_over_original_nonadditivity":ratio(shift,ref),
        }
        terms[side] = {"Original mixed difference":d,"Repeat mixed difference":d_r,
                       "Baseline repeat shift":dr0,"Mixed repeat shift":drm}
        if large:
            d2 = discrepancy(large["MIX2"],large["A2"],large["B2"],base_r,side)
            stats[side]["larger_probe"] = {
                "nonadditivity_RMS_N":float(rms(d2[window])),
                "ratio_to_repeat_small":ratio(rms(d2[window]),rms(d_r[window])),
                "relative_deviation_from_4x_repeat_small":ratio(rms((d2-4*d_r)[window]),
                                                                  4*rms(d_r[window])),
                "cosine_with_repeat_small":ratio(np.vdot(d2[window],d_r[window]),
                                                np.linalg.norm(d2[window])*np.linalg.norm(d_r[window])),
            }
            terms[side]["2× mixed difference"] = d2
            terms[side]["4 × small difference"] = 4*d_r

    results = dict(case="K11",variant="FIXED",phase="all" if large else "repeat",
                   window_force_balance_RMS_N={key:{name:float(rms(resultant(field)[window]))
                         for name,field in grp.items()} for key,grp in groups.items()},
                   force_repeatability_and_scaling=stats,
                   tracking={"Original mix":track(mix,base,command["MIX_R"],window,active),
                             "Repeat mix":track(mix_r,base_r,command["MIX_R"],window,active)})
    if large:
        results["tracking"].update({trial:track(large[trial],base_r,command[trial],window,active)
                                    for trial in LEVEL2})
    plots = args.out/"plots"
    plots.mkdir(parents=True,exist_ok=True)
    (args.out/"R5HF_K11_summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    plot_all(plots,t,window,active,groups,terms,command,base,base_r)
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
