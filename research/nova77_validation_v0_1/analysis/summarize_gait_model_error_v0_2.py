"""Create trial-level checks and figures from the paired feature-space audit."""
import argparse
from pathlib import Path
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_gait_model_error_v0_2 import MODELS, OUT, ROOT, save

TITLES = ("Sabo 3D", "Sabo AlphaPose 2D", "Sabo Detectron 2D", "KOA logistic")


def check_inference(hub, study, checkpoint, scores):
    os.environ["STGCN_WEIGHTS"] = str(checkpoint.resolve())
    sys.path.insert(0,str(hub.resolve()))
    from core import nova77
    from core.common import prepare
    from core.plugin import discover, run_one
    from scripts.study_code import ENGINES
    from shared import stgcn
    file = "004_NM_01"
    path, = (ROOT/"frame/KOA-PD-NM").rglob(file+".jsonl")
    p = prepare(nova77.load(path,size=(1280,720)))
    checks=[]
    for directory in ("plugins","examples"):
        for plugin in discover(hub/directory)[0]:
            name=plugin.manifest.id
            if name not in MODELS:
                continue
            if hasattr(plugin,"extractor"):
                folder=study/"sample_data/model_zoo"/ENGINES[plugin.extractor][0]
                plugin.models=[stgcn.load(folder/str(k)/"checkpoint_final.pt") for k in range(1,11)]
            result=run_one(plugin,p)
            observed=scores[(scores.model==name)&(scores.trial==file)&(scores.variant=="native")].score.item()
            assert result.status=="ok"
            np.testing.assert_allclose(result.score,observed,atol=2e-4)
            checks.append(dict(model=name,official_score=result.score,audit_score=observed))
    assert len(checks)==4
    save("inference_check",checks)


def diagnose(scores, pairs):
    rows=[]
    boundaries=[]
    clinical=[]
    for model,by_model in pairs.groupby("model"):
        cutoff=by_model.loc[by_model.comparison=="repeat","late_distance"].quantile(.95)
        thresholds=np.array([.4,.6] if model==MODELS[-1] else [.5,1.5])
        for r in by_model[by_model.comparison=="mapped"].itertuples():
            boundary=thresholds[np.abs(thresholds-r.score_a).argmin()]
            boundaries.append(dict(model=model,trial=r.trial,camera=r.camera,eligible=r.both_eligible,
                nova=r.score_a,vicon_8=r.score_b,nova_label=r.label_a,vicon_8_label=r.label_b,
                closest_threshold=boundary,margin=abs(r.score_a-boundary),change=r.score_b-r.score_a,
                late_distance=r.late_distance,repeat_p95=cutoff,inside_repeat=r.late_distance<=cutoff,flip=r.flip))
        health=scores[(scores.model==model)&(scores.dataset=="KOA-PD-NM")&(scores.variant=="native")]
        tests=by_model[by_model.comparison=="clinical_bias"].merge(health[["subject","trial","group"]],
            on=["subject","trial"],validate="many_to_one")
        for diagnosis,group in tests.groupby("group"):
            clinical.append(dict(model=model,diagnosis=diagnosis,people=group.subject.nunique(),
                clips=group[["subject","trial"]].drop_duplicates().shape[0],comparisons=len(group),
                flips=int(group.flip.sum()),people_with_any_flip=group.loc[group.flip,"subject"].nunique(),
                direct_koa_reversals=int(((group.label_a.eq("negative") & group.label_b.eq("positive")) |
                                         (group.label_a.eq("positive") & group.label_b.eq("negative"))).sum())
                    if model==MODELS[-1] else None))
        for kind in ("mapped","dynamic","view_common","view_native","repeat","clinical_bias"):
            data=by_model[by_model.comparison==kind]
            for scope,selection in (("all",data),("eligible",data[data.both_eligible])):
                for subject,group in selection.groupby("subject"):
                    inside=group.late_distance<=cutoff
                    rows.append(dict(model=model,comparison=kind,scope=scope,subject=subject,pairs=len(group),
                        flips=group.flip.sum(),inside_maps=inside.sum(),flips_inside=(inside & group.flip).sum(),
                        abs_score_change=group.abs_change.mean()))
    save("per_subject",rows)
    save("boundary_cases",boundaries)
    save("clinical_groups",clinical)
    fig,axes=plt.subplots(1,4,figsize=(13.2,3.5),layout="constrained")
    for i,(model,ax) in enumerate(zip(MODELS,axes)):
        limits=(-.025,1.025) if model==MODELS[-1] else (-.72,1.85)
        cutoffs=(.4,.6) if model==MODELS[-1] else (.5,1.5)
        data=pairs[(pairs.model==model)&(pairs.comparison=="mapped")]
        ax.plot(limits,limits,ls="--",color=".75",lw=1)
        for t in cutoffs:
            ax.axhline(t,color=".86",lw=.8)
            ax.axvline(t,color=".86",lw=.8)
        for eligible,marker in ((True,"o"),(False,"x")):
            g=data[data.both_eligible==eligible]
            ax.scatter(g.score_a,g.score_b,c=np.where(g.flip,"#c33c30","#207493"),s=25,
                       marker=marker,alpha=.86)
        ax.set(xlim=limits,ylim=limits,aspect="equal",title=TITLES[i],xlabel="Nova-77")
        if not i:
            ax.set_ylabel("Vicon substitution (8 joints)")
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],ls="",marker=m,color=c,label=label) for m,c,label in (
        ("o","#207493","Same output grade"),("o","#c33c30","Grade changed"),
        ("o",".3","Hub accepts view"),("x",".3","Exploratory view"))]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(OUT/"decision_boundaries_v0_1.png",dpi=185,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)

    terms=pd.read_csv(OUT/"attributions_v0_1.csv")
    bars=terms[terms.comparison=="mapped"].copy()
    bars["absolute"]=bars.contribution_delta.abs()
    fig,axes=plt.subplots(1,4,figsize=(14,3.4),layout="constrained")
    for i,(model,ax) in enumerate(zip(MODELS,axes)):
        top=bars[bars.model==model].groupby("term").absolute.mean().nlargest(5).sort_values()
        ax.barh(top.index,top, color="#206881")
        ax.set(title=TITLES[i],xlabel="Mean |change| in log-odds" if i==3 else "Mean |score contribution change|")
        ax.grid(axis="x",alpha=.22)
    fig.savefig(OUT/"feature_contributions_v0_1.png",dpi=185,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("hub","study","checkpoint"):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    outputs=pd.read_csv(OUT/"model_scores_v0_1.csv")
    paired=pd.read_csv(OUT/"paired_v0_1.csv")
    check_inference(args.hub,args.study,args.checkpoint,outputs)
    diagnose(outputs,paired)
