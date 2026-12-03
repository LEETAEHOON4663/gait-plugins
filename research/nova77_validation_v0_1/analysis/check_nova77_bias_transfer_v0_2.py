"""Check the fixed camera-only correction across focal-length settings and prior KOA folds."""
from dataclasses import replace
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from validate_nova77_direction_bias_v0_2 import (
    HUB, MODELS, OUT, PREVIOUS, PILOT, ROOT, SEQUENCES, TARGET, angle, apply_offsets, axes_matrix,
    csv, design, fit_bias, label, mpjpe, nova77, prediction, prepare, read_clips,
)


def correction_for_walk(prepared,coefficients):
    """Predict a signed bias from an unmodified Nova walk. Coefficients and return value use mm."""
    axes=axes_matrix(prepared.world.axes)
    yaw=angle(-prepared.walk.xyz[:,0].mean(0)@axes)
    return np.einsum("i,ijk->jk",design(yaw),coefficients) @ axes.T


def focal_check(original):
    results=[]
    for c in original:
        a,b=c.pose.walk.frame_ids[[0,-1]]
        raw=nova77.load(PILOT/c.seq/c.cam/"default.jsonl",size=(960,540))
        p=prepare(raw.slice(a,b+1))
        if p.world is None:
            continue
        sel=p.walk.frame_ids-a
        original_relative=c.pose.walk.xyz[:,TARGET]-c.pose.walk.xyz[:,:1]
        true_relative=1000*original_relative-c.error
        test=replace(c,pose=p,error=1000*(p.walk.xyz[:,TARGET]-p.walk.xyz[:,:1])-true_relative[sel],
                     root_delta=c.root_delta[sel]+1000*(p.walk.xyz[:,0]-c.pose.walk.xyz[sel,0]))
        table=fit_bias([o for o in original if c.subject!=o.subject])
        for mode,clip in (("calibrated",c),("default",test)):
            for method in ("raw","azimuth"):
                offset=prediction(table,clip,method)
                err=clip.error[sel] if mode=="calibrated" else clip.error
                root=clip.root_delta[sel] if mode=="calibrated" else clip.root_delta
                results.append(dict(trial=c.seq,camera=c.cam,subject=c.subject,focal=mode,
                    frames=len(err),method=method,mpjpe=mpjpe(err-offset),root_z_mm=root[:,2].mean()))
    csv("focal_transfer",results)


def clinical_features():
    from core.plugin import discover
    from scripts.dataset import frame_sizes
    coefs=json.loads((OUT/"bias_coefficients_v0_1.json").read_text())["coefficients"]["azimuth"]
    plugin=next(p for p in discover(HUB/"examples")[0] if p.manifest.id==MODELS[-1])
    feat=sys.modules[type(plugin).__module__].features
    meta=pd.read_csv(ROOT/"frame_reports/video_metadata_v0_1.csv",dtype=str).fillna("")
    sizes=frame_sizes(ROOT)
    records=[]
    for r in meta[meta.dataset=="KOA-PD-NM"].itertuples():
        path=ROOT/"frame"/r.output
        if not path.is_file():
            continue
        p=prepare(nova77.load(path,size=sizes[r.output]))
        if plugin.check(p):
            continue
        bias=correction_for_walk(p,np.asarray(coefs))
        q=apply_offsets(p,-bias[None]/1000)
        for method,w in (("native",p),("azimuth",q)):
            if plugin.check(w):
                continue
            records.append(dict(subject=f"{r.group}_{r.severity}_{r.subject_id}",group=r.group,trial=path.stem,
                                method=method,**plugin.adapt(w)))
    return pd.DataFrame(records),feat


def clinical_check():
    from examples.koa_gait_baseline import train
    data,feat=clinical_features()
    cols=feat.FEATURE_SETS["all"]
    base=data[data.method.eq("native")].groupby(["subject","group"])[cols].mean().reset_index().set_index("subject")
    common=data.groupby("trial").filter(lambda g:len(g)==2)
    grouped=common.groupby(["method","subject"])[cols].mean()
    old=pd.read_csv(PREVIOUS/"koa_oof_scores_v0_1.csv")
    old=old[old.variant.eq("native")].set_index("subject")
    rows=[]
    for (seed,fold),g in old.groupby(["seed","fold"]):
        (fs,c),=g[["feature_set","C"]].drop_duplicates().itertuples(index=False,name=None)
        tr=base.drop(index=g.index)
        selected=feat.FEATURE_SETS[fs]
        model=train.lr(c).fit(tr[selected].to_numpy(),tr.group.eq("KOA"))
        np.testing.assert_allclose(model.predict_proba(base.loc[g.index,selected].to_numpy())[:,1],g.score,atol=1e-9)
        for method,table in grouped.groupby(level="method"):
            table=table.droplevel("method")
            ids=g.index.intersection(table.index)
            y=model.predict_proba(table.loc[ids,selected].to_numpy())[:,1]
            rows.extend(dict(subject=pid,group=base.loc[pid,"group"],seed=seed,fold=fold,method=method,score=s)
                        for pid,s in zip(ids,y))
    csv("clinical_koa_oof_scores",rows)
    byperson=pd.DataFrame(rows).groupby(["subject","group","method"]).score.mean().unstack("method")
    group=byperson.index.get_level_values("group")
    results=[]
    original=label(MODELS[-1],byperson.native.to_numpy())
    for m in byperson:
        y=byperson[m]
        grades=label(MODELS[-1],y.to_numpy())
        row=dict(method=m,eligible_original_clips=len(data[data.method=="native"]),common_clips=common.trial.nunique(),
                 subjects=len(y),flips=(grades!=original).sum(),
                 direct=np.sum(((grades=="positive")&(original=="negative"))|((grades=="negative")&(original=="positive"))))
        for diagnosis in ("NM","PD","KOA"):
            row[diagnosis+"_positive"]=((group==diagnosis)&(grades=="positive")).sum()
            row[diagnosis+"_n"]=(group==diagnosis).sum()
        for other in ("NM","PD"):
            use=group.isin(["KOA",other])
            row["auc_vs_"+other]=roc_auc_score(group[use]=="KOA",y[use])
        results.append(row)
    csv("clinical_koa_transfer",results)


if __name__=="__main__":
    clinical_check()
    focal_check([c for c in read_clips() if c.seq in SEQUENCES])
