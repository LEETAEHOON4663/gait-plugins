"""Measure model-specific effects of camera and pose changes. Run with --help for inputs."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from mocap_reference_v0_2 import ordered_mapping
from mocap_reference_v0_2 import CAMERAS, PILOT, PREVIOUS, ROOT, SEQUENCES, camera, reference

OUT = PREVIOUS
MODELS = ("pd_stgcn_sabo2022", "pd_stgcn_sabo2022_ap2d", "pd_stgcn_sabo2022_dt2d", "koa_gait_baseline")
JOINTS = ("head_or_nose", "Lshoulder", "Rshoulder", "Lelbow", "Relbow", "Lwrist", "Rwrist",
          "Lhip", "Rhip", "Lknee", "Rknee", "Lankle", "Rankle")
TARGET = np.array([13,41,14,42,68,73,69,74])
COLS = ["dataset","subject","trial","camera","variant"]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}_v0_1.csv", index=False, encoding="utf-8-sig")


def axes_matrix(axes):
    return np.column_stack((axes.forward, axes.left, axes.up))


def longest(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return max(zip(bounds[::2], bounds[1::2]), key=lambda pair: pair[1]-pair[0])


def apply_offsets(prepared, offset):
    """Move eight measured joints and their unmeasured distal descendants; freeze the model's view."""
    walk = prepared.walk
    xyz = walk.xyz.copy()
    xyz[:,TARGET] += offset
    for slot, start, stop in ((2,15,39),(3,43,67),(6,70,72),(7,75,77)):
        xyz[:,start:stop] += offset[:,slot:slot+1]
    new_walk = replace(walk, xyz=xyz)
    world = replace(prepared.world, body=new_walk, xyz=xyz @ axes_matrix(prepared.world.axes))
    return replace(prepared, walk=new_walk, world=world)


class Records:
    def __init__(self, plugins):
        self.plugins = plugins
        self.rows = defaultdict(list)
        self.inputs = defaultdict(list)
        self.availability = []

    def add(self, meta, p, allow_other_view=False):
        for name, plugin in self.plugins.items():
            reasons = plugin.check(p)
            native = not reasons
            keep = [r for r in reasons if not (allow_other_view and r.startswith("view:"))]
            if p.world is None:
                keep.append("no walking axes")
            common = dict(**meta, model=name, view=p.axes.view, official_eligible=native,
                          first=int(p.walk.frame_ids[0]) if len(p.walk) else -1, frames=len(p.walk))
            if meta["variant"] in ("native","common"):
                self.availability.append(dict(**common, reasons="|".join(reasons)))
            if keep:
                continue
            x = plugin.adapt(p)
            # The KOA plugin's own check skips its stride check if the view is rejected first.
            if name == MODELS[-1] and min(x["strides_L"], x["strides_R"]) < 1:
                continue
            self.rows[name].append(common)
            self.inputs[name].append(x)


def gpjatk(records, nova77, prepare):
    biases = {}
    rows = []
    mapping = ordered_mapping()[:9]
    assert [p["nova"] for p in mapping[1:]] == TARGET.tolist()
    for seq in SEQUENCES:
        gt = reference(seq, [p["c3d"] for p in mapping]) / 1000
        valid = np.isfinite(gt).all(axis=(1,2))
        views = {}
        for cam in CAMERAS:
            raw = nova77.load(PILOT/seq/cam/"calibrated.jsonl", size=(960,540))
            p = prepare(raw)
            meta = dict(dataset="GPJATK", subject=seq.split("s")[0], trial=seq, camera=cam)
            records.add(dict(**meta,variant="native"),p)
            valid &= np.isin(raw.frame_ids,p.walk.frame_ids)
            valid &= np.isfinite(raw.xyz[:,np.r_[0,TARGET]]).all(axis=(1,2))
            views[cam] = (raw,meta)
        a,b = longest(valid)
        delta = gt[b-1,0]-gt[a,0]
        delta[2]=0
        forward=delta/np.linalg.norm(delta)
        up=np.array([0.,0.,1.])
        gait_axes=np.column_stack((forward,np.cross(up,forward),up))
        for cam,(raw,meta) in views.items():
            p=prepare(raw.slice(a,b))
            assert np.array_equal(p.walk.frame_ids,np.arange(a,b))
            r,t,*_=camera(seq,cam)
            measured=(gt[a:b,1:]-gt[a:b,:1]) @ r.T
            estimate=p.walk.xyz[:,TARGET]-p.walk.xyz[:,:1]
            error=estimate-measured
            biases[seq,cam]=np.mean(error @ r @ gait_axes,axis=0)
            rows.append(dict(**meta, first=a, last=b-1, n=b-a, rms_mm=1000*np.sqrt(np.mean(np.sum(error**2,axis=2)))))
            for variant, fraction in (("common",0.),("half",.5),("mapped",1.),("dynamic",1.),
                                      ("legs",1.),("arms",1.)):
                change=-fraction*error
                if variant=="dynamic":
                    change=change-change.mean(axis=0,keepdims=True)
                elif variant=="legs":
                    change[:,:4]=0
                elif variant=="arms":
                    change[:,4:]=0
                q=apply_offsets(p,change) if fraction else p
                if variant=="mapped":
                    np.testing.assert_allclose(q.walk.xyz[:,TARGET]-q.walk.xyz[:,:1],measured,atol=1e-8)
                records.add(dict(**meta,variant=variant),q,allow_other_view=True)
    save("gpjatk_windows",rows)
    return biases


def clinical(records, nova77, prepare, biases):
    meta=pd.read_csv(ROOT/"frame_reports/video_metadata_v0_1.csv",dtype=str).fillna("")
    meta=meta[meta.dataset=="KOA-PD-NM"].copy()
    meta["person"]=meta.group+"_"+meta.severity+"_"+meta.subject_id
    people=sorted(meta.person.unique(),key=lambda s:hashlib.sha256(s.encode()).digest())
    donors={s:SEQUENCES[i%len(SEQUENCES)] for i,s in enumerate(people)}
    from scripts.dataset import frame_sizes
    sizes=frame_sizes(ROOT)
    missing=[]
    for row in meta.itertuples():
        path=ROOT/"frame"/row.output
        if not path.is_file():
            missing.append(dict(file=row.output, group=row.group, reason="no extracted JSONL"))
            continue
        raw=nova77.load(path,size=sizes[row.output])
        p=prepare(raw)
        key=dict(dataset="KOA-PD-NM",subject=row.person, group=row.group,trial=path.stem,camera=row.direction,
                 donor=donors[row.person])
        records.add(dict(**key,variant="native"),p)
        if p.world is None:
            continue
        for cam in CAMERAS:
            bias=biases[donors[row.person],cam] @ axes_matrix(p.world.axes).T
            for sign in (-1,1):
                q=apply_offsets(p,sign*bias[None])
                records.add(dict(**key,variant=f"bias_{cam}_{sign:+d}"),q)
    save("missing_clinical_files",missing)


def pair_indices(rows):
    df=pd.DataFrame(rows)
    pairs=[]
    def add(a,b,kind):
        pairs.append((int(a),int(b),kind))
    gp=df[df.dataset=="GPJATK"]
    for _,group in gp.groupby(["trial","camera"]):
        ids=dict(zip(group.variant,group.index))
        if "common" in ids:
            for variant in ("half","mapped","dynamic","legs","arms"):
                if variant in ids:
                    add(ids["common"],ids[variant],variant)
    for _,group in gp.groupby("trial"):
        for variant in ("native","common","mapped"):
            for a,b in combinations(group[group.variant==variant].index,2):
                add(a,b,"view_"+variant)
    clinical_rows=df[df.dataset=="KOA-PD-NM"]
    for _,group in clinical_rows.groupby("subject"):
        for a,b in combinations(group[group.variant=="native"].index,2):
            add(a,b,"repeat")
        for _,clip in group.groupby("trial"):
            base=clip[clip.variant=="native"]
            if len(base):
                for i in clip[clip.variant!="native"].index:
                    add(base.index[0],i,"clinical_bias")
    return df,pairs


def fraction_move(a,b,pairs):
    # Symmetric relative L2 of time-averaged channel-by-joint activations.
    values=[]
    for start in range(0,len(pairs),64):
        l,r=pairs[start:start+64].T
        left,right=a[l],b[r]
        scale=(np.linalg.norm(left,axis=1)+np.linalg.norm(right,axis=1))*.5
        values.extend(np.linalg.norm(left-right,axis=1)/np.maximum(scale,1e-8))
    return np.array(values)


def model_outputs(name, plugin, inputs, pairs, study, device):
    if name==MODELS[-1]:
        model=plugin.model
        x=np.array([[f[k] for k in model["features"]] for f in inputs])
        z=(np.where(np.isfinite(x),x,model["median"])-model["mean"])/model["scale"]
        contributions=z*model["coef"]
        scores=expit(contributions.sum(1)+model["intercept"])
        np.testing.assert_allclose(scores,[plugin.predict(f)["score"] for f in inputs])
        dist=fraction_move(z,z,pairs)
        return scores,contributions,model["features"],dist,dist.copy()
    if name==MODELS[0]:
        nets=[plugin.model]
    else:
        from shared import stgcn
        from scripts.study_code import ENGINES
        folder=study/"sample_data/model_zoo"/ENGINES[plugin.extractor][0]
        nets=[stgcn.load(folder/str(fold)/"checkpoint_final.pt") for fold in range(1,11)]
    x=torch.from_numpy(np.ascontiguousarray(np.stack(inputs),dtype=np.float32))
    scores=np.zeros(len(inputs))
    contributions=np.zeros((len(inputs),13))
    distances=np.zeros((2,len(pairs)))
    for net in nets:
        net=net.to(device).eval()
        activations={}
        def capture(k):
            def hook(_module,_inputs,value):
                activations[k]=value
            return hook
        blocks=net.encoder.st_gcn_networks
        hooks=[blocks[i].register_forward_hook(capture(key)) for i,key in ((0,"first"),(-1,"last"))]
        maps=[[],[]]
        with torch.inference_mode():
            for i in range(0,len(x),16):
                y=net(x[i:i+16].to(device)).ravel()
                late=activations["last"].mean(2)
                cam=(late*net.head.weight[0,:,0,0][None,:,None]).sum(1)/13
                torch.testing.assert_close(cam.sum(1)+net.head.bias[0],y,rtol=1e-4,atol=3e-5)
                scores[i:i+len(y)]+=y.cpu().numpy()/len(nets)
                contributions[i:i+len(y)]+=cam.cpu().numpy()/len(nets)
                for layer,key in enumerate(("first","last")):
                    maps[layer].append(activations[key].mean(2).flatten(1).cpu().numpy())
        for h in hooks:
            h.remove()
        for layer,parts in enumerate(maps):
            pooled=np.concatenate(parts)
            distances[layer]+=fraction_move(pooled,pooled,pairs)/len(nets)
        net.cpu()
    return scores,contributions,JOINTS,*distances


def label(name,s):
    if name==MODELS[-1]:
        return np.select([s<=.4,s>=.6],["negative","positive"],default="indeterminate")
    return np.clip(np.round(s),0,2).astype(int).astype(str)


def compare(records, plugins, study, device):
    outputs, comparisons, explanation=[],[],[]
    for name,inputs in records.inputs.items():
        df,pairs=pair_indices(records.rows[name])
        ab=np.asarray([(a,b) for a,b,_ in pairs])
        scores,c,terms,early,late=model_outputs(name,plugins[name],inputs,ab,study,device)
        df["score"]=scores
        df["label"]=label(name,scores)
        outputs.append(df)
        df=df.to_dict("records")
        for i,(a,b,kind) in enumerate(pairs):
            left,right=df[a],df[b]
            delta=c[b]-c[a]
            signed_delta=scores[b]-scores[a]
            if name==MODELS[-1]:
                signed_delta=c[b].sum()-c[a].sum()
            np.testing.assert_allclose(delta.sum(),signed_delta,atol=1e-4)
            row=dict(model=name,comparison=kind,subject=left["subject"],trial=left["trial"],
                     camera=left["camera"],other_trial=right["trial"],other_camera=right["camera"],
                     variant=right["variant"],both_eligible=left["official_eligible"] and right["official_eligible"],
                     view=left["view"],other_view=right["view"],score_a=scores[a],score_b=scores[b],
                     label_a=left["label"],label_b=right["label"],flip=left["label"]!=right["label"],
                     abs_change=abs(scores[b]-scores[a]),early_distance=early[i],late_distance=late[i])
            comparisons.append(row)
            if kind in ("mapped","dynamic","view_common","legs","arms"):
                for term,d in zip(terms,delta):
                    explanation.append({**{k:row[k] for k in ("model","comparison","subject","trial","camera","other_camera")},
                                        "term":term,"contribution_delta":d})
    scores=pd.concat(outputs,ignore_index=True)
    save("model_scores",scores)
    save("paired",comparisons)
    save("attributions",explanation)
    save("eligibility",records.availability)
    return scores,pd.DataFrame(comparisons)


def summarise(scores,pairs):
    metrics=[]
    for name,subset in pairs.groupby("model"):
        repeat=subset[subset.comparison=="repeat"]
        score_limit=repeat.abs_change.quantile(.95)
        map_limit=repeat.late_distance.quantile(.95)
        for (kind,),part in subset.groupby(["comparison"]):
            for scope,group in (("all",part),("eligible",part[part.both_eligible])):
                if group.empty:
                    continue
                metrics.append(dict(model=name,comparison=kind,scope=scope,pairs=len(group),
                    subjects=group.subject.nunique(),flips=int(group.flip.sum()),mae=group.abs_change.mean(),
                    p95=group.abs_change.quantile(.95),first_map_median=group.early_distance.median(),
                    last_map_median=group.late_distance.median(),repeat_score_p95=score_limit,repeat_map_p95=map_limit,
                    inside_score=int((group.abs_change<=score_limit).sum()),inside_map=int((group.late_distance<=map_limit).sum())))
    save("summary",metrics)
    aucs=[]
    clinical_rows=scores[scores.dataset=="KOA-PD-NM"]
    for model,part in clinical_rows.groupby("model"):
        for variant,group in part.groupby("variant"):
            ids=group[["subject","trial"]]
            baseline=part[part.variant=="native"].merge(ids,on=["subject","trial"],validate="one_to_one")
            def by_subject(table):
                return table.groupby(["subject","group"]).score.mean().reset_index()
            x,y=by_subject(baseline),by_subject(group)
            assert list(x.subject)==list(y.subject)
            for positive,negative in ((("KOA","NM"),("KOA","PD")) if model==MODELS[-1] else (("PD","NM"),("PD","KOA"))):
                use=x.group.isin([positive,negative])
                ref=x.group[use]==positive
                aucs.append(dict(model=model,variant=variant,positive=positive,negative=negative,n=int(use.sum()),
                    native_auc=roc_auc_score(ref,x.score[use]),stress_auc=roc_auc_score(ref,y.score[use]),
                    flip_subjects=int(np.sum(label(model,x.score[use])!=label(model,y.score[use])))))
    save("clinical_stress_auc",aucs)


def main():
    # The linear CAM identity is checked against the convolution head in float32.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hub",type=Path)
    parser.add_argument("study",type=Path)
    parser.add_argument("kinect_checkpoint",type=Path)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    os.environ["STGCN_WEIGHTS"]=str(args.kinect_checkpoint.resolve())
    sys.path.insert(0,str(args.hub.resolve()))
    from core import nova77
    from core.common import prepare
    from core.plugin import discover
    plugins,errors={},{}
    for directory in ("plugins","examples"):
        loaded,failed=discover(args.hub/directory)
        plugins.update({p.manifest.id:p for p in loaded if p.manifest.id in MODELS})
        errors.update(failed)
    if set(plugins)!=set(MODELS):
        raise RuntimeError(f"Required models missing: {errors}")
    OUT.mkdir(parents=True,exist_ok=True)
    records=Records(plugins)
    biases=gpjatk(records,nova77,prepare)
    clinical(records,nova77,prepare,biases)
    print("Model inputs", {k:len(v) for k,v in records.inputs.items()}, flush=True)
    scores,pairs=compare(records,plugins,args.study,args.device)
    summarise(scores,pairs)
    print("Saved",len(scores),"scores and",len(pairs),"paired comparisons",flush=True)


if __name__=="__main__":
    main()
