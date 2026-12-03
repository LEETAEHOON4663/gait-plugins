"""Test GPJATK systematic pose residuals on participants held out of KOA model selection and fitting."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from audit_gait_model_error_v0_2 import MODELS, OUT, Records, clinical, gpjatk, label, save


def main(hub):
    sys.path.insert(0,str(hub.resolve()))
    from core import nova77
    from core.common import prepare
    from core.plugin import discover
    name=MODELS[-1]
    plugin=next(p for p in discover(hub/"examples")[0] if p.manifest.id==name)
    spec=importlib.util.spec_from_file_location("koa_training",hub/"examples"/name/"train.py")
    train=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    records=Records({name:plugin})
    biases=gpjatk(records,nova77,prepare)
    clinical(records,nova77,prepare,biases)
    features=sys.modules[type(plugin).__module__].features
    columns=features.FEATURE_SETS["all"]
    data=pd.DataFrame([{**r,**{k:f[k] for k in columns}}
                       for r,f in zip(records.rows[name],records.inputs[name]) if r["dataset"]=="KOA-PD-NM"])
    means=data.groupby(["variant","subject","group"],sort=True)[columns].mean().reset_index()
    base=means[means.variant=="native"].set_index("subject").sort_index()
    groups=base.group.to_numpy()
    y=groups=="KOA"
    variants={v:g.set_index("subject").sort_index() for v,g in means.groupby("variant")}
    for g in variants.values():
        assert g.index.equals(base.index)
    # Identical subjects and clips in every perturbed scenario make thresholds comparable.
    assert data.groupby(["subject","trial"]).variant.nunique().eq(len(variants)).all()
    rows=[]
    for seed in (0,1,2):
        for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(y,groups)):
            fs,c=train.pick(base.iloc[tr].to_dict("records"),y[tr],groups[tr],features,seed)
            cols=features.FEATURE_SETS[fs]
            fitted=train.lr(c).fit(base.iloc[tr][cols].to_numpy(),y[tr])
            for variant,g in variants.items():
                preds=fitted.predict_proba(g.iloc[te][cols].to_numpy())[:,1]
                for idx,pred in zip(te,preds):
                    rows.append(dict(seed=seed,fold=fold,feature_set=fs,C=c,subject=base.index[idx],
                                     group=groups[idx],variant=variant,score=pred))
    save("koa_oof_scores",rows)
    df=pd.DataFrame(rows)
    expected=len(variants)*3*len(base)
    assert len(df)==expected and not df.duplicated(["subject","seed","variant"]).any()
    # One prediction per person and condition, averaging only models which held out that person.
    scores=df.groupby(["subject","group","variant"]).score.mean().unstack("variant")
    native=label(name,scores.native.to_numpy())
    summary=[]
    groups=scores.index.get_level_values("group").to_numpy()
    for variant in scores:
        s=scores[variant].to_numpy()
        decisions=label(name,s)
        row=dict(variant=variant,subjects=len(s),flips=int((decisions!=native).sum()),
                 direct_reversals=int(((decisions=="positive")&(native=="negative") |
                                       (decisions=="negative")&(native=="positive")).sum()))
        for neg in ("NM","PD"):
            use=(groups=="KOA")|(groups==neg)
            row["auc_koa_vs_"+neg]=roc_auc_score(groups[use]=="KOA",s[use])
        for group in ("KOA","NM","PD"):
            for value in ("positive","negative","indeterminate"):
                row[group+"_"+value]=int(np.sum((groups==group)&(decisions==value)))
        summary.append(row)
    save("koa_oof_summary",summary)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("hub",type=Path)
    main(p.parse_args().hub)
