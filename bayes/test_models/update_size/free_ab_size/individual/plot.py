"""Small multiples of participant-specific curves, with support counts and bootstrap uncertainty."""
import csv
import os
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[6]/"codex/966-final-bayes/update_size/free_ab_size/individual"
os.environ["MPLCONFIGDIR"]=str(WORK)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    records=list(csv.DictReader((HERE/"participant_estimates.csv").open()))
    boot=np.load(HERE/"bootstrap.npz")
    x=np.linspace(0,60,121);f=x/(x+30)
    fig,axs=plt.subplots(6,5,figsize=(14,14),sharex=True,sharey=True,layout="constrained")
    colors=("#006882","#a64818")
    for s,(ax,row) in enumerate(zip(axs.ravel(),records)):
        assert boot["subjects"][s]==row["participant"]
        for j,(base,slope) in enumerate((("A0","a"),("B0","b"))):
            y=float(row[base])*np.exp(float(row[slope])*f)
            bb=boot["log_power_endpoints"][s,:,2*j:2*j+2]
            b=np.exp(bb[:,0,None]*(1-f)+bb[:,1,None]*f)
            lo,hi=np.quantile(b,[.025,.975],axis=0)
            ax.fill_between(x,lo,hi,color=colors[j],alpha=.10,linewidth=0)
            ax.plot(x,y,color=colors[j],lw=1.7)
        ax.axhline(1,color="#333",lw=.65,ls=":")
        ax.set(yscale="log",ylim=(1/17,17),xlim=(0,60),xticks=[0,30,60],
               yticks=[.0625,.25,1,4,16],yticklabels=["1/16","1/4","1","4","16"])
        ax.set_title(f"{s+1:02} · …{row['participant'][-6:]}    {row['over_trials']} / {row['under_trials']}",
                     loc="left",fontsize=9)
        ax.tick_params(labelsize=8,length=2)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("How strongly did each participant weight the next beam?",fontsize=19)
    fig.supxlabel("Previous beam’s distance past the paddle edge (degrees)",fontsize=12)
    fig.supylabel("Likelihood power on next beam (log scale)",fontsize=12)
    fig.legend([Line2D([0],[0],color=x,lw=2) for x in colors],["Overshoot","Undershoot"],
               loc="outside lower right",ncols=2,frameon=False)
    fig.savefig(HERE/"participant_curves.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":main()
