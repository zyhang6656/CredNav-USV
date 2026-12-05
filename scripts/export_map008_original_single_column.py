"""Export the original map008 case as a double-column trajectory figure and single-column time histories."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from scripts import plot_corecbf_cbf_vo_paper_figures as original


def main(trajectory_path=None, history_path=None):
    base = Path("case")
    dest = base / "map008_single_column"
    dest.mkdir(exist_ok=True)
    manifest = json.loads((base/"figure2_case_manifest.json").read_bytes())
    source = Path(manifest["map"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["map_sha256"]
    with np.load(source) as archive:
        grid, targets, start, goal = [archive[k] for k in ("grid","dyn_traj","init_pos","goal")]
    with (base/"figure2_case_timeseries.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    groups = [[r for r in rows if r["method"] == m] for m in manifest["methods"]]
    assert [len(g) for g in groups] == [90,98,270]
    colors = [original.CWVL_COLOR,original.CBF_COLOR,original.CORE_COLOR]
    labels = ["CWVL","CWVL+CBF-VO","CWVL+CoReCBF-QP"]
    plt.rcParams.update({"font.family":"Times New Roman","font.size":8,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    width = 89/25.4

    def save(fig, stem):
        for ext in ("pdf","png"):
            fig.savefig(stem.with_suffix(f".{ext}"),dpi=300)
        plt.close(fig)

    vessels = [Patch(facecolor=c,edgecolor=".15",linewidth=.4,label=name)
               for name,c in zip(["OS",*[f"TS{i}" for i in range(1,11)]],
                                 [original.OWNSHIP_COLOR,*original.OBSTACLE_COLORS[:10]])]
    fig = plt.figure(figsize=(183/25.4, 111/25.4))
    layout = fig.add_gridspec(2,6,left=.065,right=.985,bottom=.095,top=.95,
                              hspace=.30,wspace=.80)
    panels = [(0,90,0,1),(1,98,0,3),(2,70,1,0),(2,170,1,2),(2,270,1,4)]
    for letter, (method,step,row,col) in zip("abcde", panels):
        ax = fig.add_subplot(layout[row,col:col+2])
        outcome = "collision, " if method<2 else "goal reached, " if step==270 else ""
        original._plot_case_trajectory(ax,grid=grid,obstacle_traj=targets,init_pos=start,goal=goal,
            steps=groups[method][:step],limits=(0,grid.shape[1],0,grid.shape[0]),
            obstacle_horizon_steps=270 if method<2 else step,dt=.1,color=colors[method],
            title=f"{labels[method]} ({outcome}{step/10:g} s)",collision=method<2)
        ax.set_xlabel(f"({letter})   East (m)", labelpad=1)
    fig.legend(handles=vessels,ncol=1,loc="center right",bbox_to_anchor=(.975,.70),frameon=False,
               fontsize=7,handlelength=1,columnspacing=.85,handletextpad=.35)
    save(fig, trajectory_path or base / "map008_trajectories_double_column")

    fig,axes=plt.subplots(3,1,sharex=True,figsize=(width,3.86))
    fig.subplots_adjust(left=.18,right=.98,bottom=.11,top=.91,hspace=.18)
    for group,col,label in zip(groups,colors,labels):
        time=np.array([float(r["time_s"]) for r in group])
        for ax,key in zip(axes,["min_actual_distance","ship_u","tau_r_cmd"]):
            ax.plot(time,[float(r[key]) for r in group],color=col,lw=1.05,label=label)
    events=[]
    for group,key,style,label in [(groups[2],"intervened",dict(facecolors="none",edgecolors=original.GAIN_COLOR),"CoReCBF-QP intervention"),
                                  (groups[1],"fallback",dict(marker="x",color="#7B4C9A"),"CBF-VO: no feasible correction")]:
        active=[r for r in group if int(r[key])]
        events.append(axes[0].scatter([float(r["time_s"]) for r in active],
            [float(r["min_actual_distance"]) for r in active],s=10,linewidths=.7,zorder=4,label=label,**style))
    events.append(axes[0].axhline(2,color="#B42318",ls="--",lw=.8,label="2 m threshold"))
    fig.legend(handles=axes[0].lines[:3],loc="upper center",bbox_to_anchor=(.55,1),ncol=3,
               frameon=False,fontsize=7,columnspacing=.9,handlelength=1.5)
    axes[0].legend(handles=events,loc="upper right",bbox_to_anchor=(.83,1.02),
                   frameon=False,fontsize=6.4,handlelength=1.35,handletextpad=.35,
                   labelspacing=.14,borderaxespad=.12)
    for ax,label in zip(axes,["Minimum clearance (m)","Surge speed (m/s)","Yaw moment (N m)"]):
        ax.set_ylabel(label)
    for ax in axes[1:]:
        ax.axhline(0,color=".55",lw=.65,ls="--")
    axes[-1].set(xlabel="Time (s)",xlim=(0,27))
    fig.align_ylabels(axes)
    save(fig, history_path or dest / "map008_clearance_surge_speed_yaw_moment")


if __name__ == "__main__":
    main()
