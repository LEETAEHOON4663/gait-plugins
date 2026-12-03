"""Aggregate paired participant errors and render a figure from the direction-bias audit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from validate_nova77_direction_bias_v0_2 import OUT, METHODS, JOINTS, csv


def read(name):
    return pd.read_csv(OUT/(name+"_v0_1.csv"))


def ci(diff):
    rng=np.random.default_rng(20261202)
    return np.percentile(rng.choice(diff,(10000,len(diff)),replace=True).mean(1),[2.5,97.5])


def main():
    pose=read("pose_comparisons")
    summary=[]
    for split,g in pose.groupby("split"):
        people=g.groupby(["subject","method"]).mpjpe.mean().unstack()
        for method,part in g.groupby("method"):
            d=people[method]-people.raw
            v=people[method]-people.gait
            low,high=ci(d)
            vlo,vhi=ci(v)
            summary.append(dict(split=split,method=method,n_subject=len(d),n_clips=len(part),
                mpjpe=people[method].mean(),delta_raw=d.mean(),delta_raw_lo=low,delta_raw_hi=high,
                people_improved=(d < -1e-8).sum(),clips_improved=(part.delta < -1e-8).sum(),
                extra_vs_gait=v.mean(),extra_lo=vlo,extra_hi=vhi,
                shank_deg=part.shank_deg.mean(),forearm_deg=part.forearm_deg.mean()))
    csv("correction_summary",summary)
    means=pose.groupby(["split","view","method"]).agg(n=("mpjpe","size"),mpjpe=("mpjpe","mean"),
        alignment=("bias_alignment","median"),subjects=("subject","nunique")).reset_index()
    csv("view_summary",means)
    components=read("joint_components")
    raw=components[components.method.eq("raw")].copy()
    front_rear=[]
    for (split,trial,joint),g in raw.groupby(["split","trial","joint"]):
        front=g.loc[g.true_yaw.abs().idxmin()]
        rear=g.loc[g.true_yaw.abs().idxmax()]
        front_rear.append(dict(split=split,subject=front.subject,trial=trial,joint=joint,
            front_camera=front.camera,rear_camera=rear.camera,front_yaw=front.true_yaw,rear_yaw=rear.true_yaw,
            front_mm=front.bias_forward,rear_mm=rear.bias_forward,difference=rear.bias_forward-front.bias_forward))
    front_rear=pd.DataFrame(front_rear)
    csv("front_rear_pairs",front_rear)
    fields=["bias_forward","bias_left","bias_up"]
    bysub=raw.groupby(["split","joint","subject"])[fields].mean().reset_index()
    signed=[]
    for (split,joint),g in bysub.groupby(["split","joint"]):
        for f in fields:
            signed.append(dict(split=split,joint=joint,axis=f[5:],mean=g[f].mean(),min=g[f].min(),
                max=g[f].max(),positive=(g[f]>0).sum(),negative=(g[f]<0).sum(),people=len(g)))
    csv("signed_bias_by_joint",signed)
    az=["front","front_left","left","rear_left","rear","rear_right","right","front_right"]
    raw["optical_sector"]=[az[int(np.floor((yaw+22.5)%360/45))] for yaw in raw.true_yaw]
    csv("signed_bias_by_view",raw.groupby(["split","optical_sector","joint"]).agg(
        n=("trial","size"),subjects=("subject","nunique"),forward_mm=("bias_forward","mean"),
        left_mm=("bias_left","mean"),up_mm=("bias_up","mean")).reset_index())
    if (OUT/"model_comparisons_v0_1.csv").is_file():
        comparisons=read("model_comparisons")
        models=[]
        sequence=["raw","gait","view","azimuth","vicon8"]
        for (split,name),g in comparisons.groupby(["split","model"]):
            ix=g.pivot(index=["trial","camera"],columns="method",values="mismatch").dropna(subset=sequence)
            paired=g.set_index(["trial","camera"]).loc[ix.index].reset_index()
            for method,part in paired.groupby("method"):
                models.append(dict(split=split,model=name,method=method,n=len(part),subjects=part.subject.nunique(),
                    mismatches=ix[method].sum(),fixed=(ix.raw & ~ix[method]).sum(),new=(~ix.raw & ix[method]).sum(),
                    mean_score_delta=part.abs_difference.mean(),mean_feature_distance=part.feature_distance.mean()))
        csv("model_summary",models)
    h=pose[pose.split.eq("heldout")]
    fig,ax=plt.subplots(1,3,figsize=(13.3,4),layout="constrained",gridspec_kw={"width_ratios":[1.1,1,1.1]})
    by_person=h.pivot_table(index="subject",columns="method",values="mpjpe")
    chosen=["raw","camera_xyz","gait","view","azimuth"]
    for _,p in by_person.iterrows():
        ax[0].plot(range(len(chosen)),p[chosen],".-",lw=1,color="#91b3bd")
    ax[0].plot(range(len(chosen)),by_person[chosen].mean(),"o-",color="#193f55",lw=2.3)
    ax[0].set(xticks=range(5),xticklabels=["Raw","Camera\nXYZ","Gait\naxes","View\ngroup","Azimuth"],ylabel="Pelvis-relative MPJPE (mm)",title="Eight held-out walkers")
    mat=raw[raw.split.eq("heldout")].groupby("joint")[fields].mean().loc[list(JOINTS)]
    norm=TwoSlopeNorm(vcenter=0,vmin=-max(abs(mat.values).max(),1),vmax=max(abs(mat.values).max(),1))
    im=ax[1].imshow(mat,aspect="auto",cmap="RdBu_r",norm=norm)
    ax[1].set(xticks=range(3),xticklabels=["Forward","Left","Up"],yticks=range(8),
        yticklabels=[j.replace("_"," ") for j in JOINTS],title="Nova minus Vicon (mm)")
    for i in range(8):
        for j in range(3):
            v=mat.iloc[i,j]
            ax[1].text(j,i,f"{v:+.0f}",ha="center",va="center",color="white" if abs(v)>.6*norm.vmax else "#182028")
    t=front_rear[front_rear.split.eq("heldout") & front_rear.joint.eq("L_ankle")]
    for row in t.itertuples():
        ax[2].plot([0,1],[row.front_mm,row.rear_mm],"o-",color="#91b3bd",lw=1,markersize=3)
    ax[2].plot([0,1],[t.front_mm.mean(),t.rear_mm.mean()],"o-",lw=2.5,color="#193f55")
    ax[2].axhline(0,color=".7",lw=1)
    ax[2].set(xlim=(-.22,1.22),xticks=[0,1],xticklabels=["Nearest front","Nearest rear"],
        ylabel="Left ankle forward bias (mm)",title="Same walk, different cameras")
    fig.savefig(OUT/"heldout_bias_v0_1.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
