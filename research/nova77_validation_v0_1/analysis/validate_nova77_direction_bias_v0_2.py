"""Audit signed pose error and validate supervised bias estimates on disjoint people."""
import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_gait_model_error_v0_2 import MODELS, TARGET, apply_offsets, axes_matrix, label, longest
from mocap_reference_v0_2 import ordered_mapping
from paths_v0_1 import HOLDOUT, OUT, HOLDOUT_POSES, HUB, STUDY, PREVIOUS, PILOT
from mocap_reference_v0_2 import ROOT, SEQUENCES, CAMERAS, reference, camera, save_json

sys.path.insert(0,str(HUB))
from core import nova77
from core.common import prepare

JOINTS=("L_elbow","R_elbow","L_wrist","R_wrist","L_knee","R_knee","L_ankle","R_ankle")
METHODS=("raw","camera_xyz","gait","view","azimuth","camera_id","azimuth_unseen_camera")


def csv(name,rows):
    pd.DataFrame(rows).to_csv(OUT/(name+"_v0_1.csv"),index=False,encoding="utf-8-sig")


def unit(v):
    return v/np.linalg.norm(v)


def angle(v):
    return np.degrees(np.arctan2(v[1],v[0]))


def circular_distance(x,y):
    return np.abs((x-y+180)%360-180)


def cosine(x,y):
    return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))


def mpjpe(x):
    return np.linalg.norm(x,axis=-1).mean()


def rms(x):
    return np.sqrt(np.square(x).sum(axis=-1).mean())


def segment_angle(x,y):
    dot=(x*y).sum(axis=-1)/(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))
    return np.degrees(np.arccos(np.clip(dot,-1,1))).mean()


@dataclass
class Clip:
    seq: str
    cam: str
    pose: object
    error: np.ndarray          # frame x joint x xyz, mm, camera frame
    optical_axes: np.ndarray   # camera -> true gait frame for historical injection
    true_yaw: float
    root_delta: np.ndarray

    @property
    def axes(self):
        return axes_matrix(self.pose.world.axes)

    @property
    def yaw(self):
        return angle(-self.pose.walk.xyz[:,0].mean(0) @ self.axes)

    @property
    def view(self):
        return self.pose.axes.view

    @property
    def subject(self):
        return self.seq.split("s")[0]

    @property
    def fields(self):
        return dict(trial=self.seq,subject=self.subject,camera=self.cam,view=self.view,
                    yaw=self.yaw,true_yaw=self.true_yaw,frames=len(self.error),
                    split="original" if self.seq in SEQUENCES else "heldout")


def read_clips():
    labels=ordered_mapping()[:9]
    assert [p["nova"] for p in labels]==[0,*TARGET]
    prior_path=PREVIOUS/"gpjatk_windows_v0_1.csv"
    prior=pd.read_csv(prior_path).set_index(["trial","camera"]) if prior_path.is_file() else None
    clips,rows,skipped=[],[],[]
    for seq in (*SEQUENCES,*HOLDOUT):
        source=PILOT if seq in SEQUENCES else HOLDOUT_POSES
        gt=reference(seq,[p["c3d"] for p in labels])
        valid=np.isfinite(gt).all(axis=(1,2))
        videos={}
        for cam in CAMERAS:
            raw=nova77.load(source/seq/cam/"calibrated.jsonl",size=(960,540))
            videos[cam]=raw
            valid &= np.isin(raw.frame_ids,prepare(raw).walk.frame_ids)
            valid &= np.isfinite(raw.xyz[:,[0,*TARGET]]).all(axis=(1,2))
        if not valid.any():
            skipped.append(dict(trial=seq,reason="no common frames"))
            continue
        a,b=longest(valid)
        if b-a<10:
            skipped.append(dict(trial=seq,reason="insufficient common walk"))
            continue
        up=np.array([0.,0.,1.])
        forward=unit((gt[b-1,0]-gt[a,0])*[1,1,0])
        gait=np.stack((forward,np.cross(up,forward),up),axis=1)
        for cam,raw in videos.items():
            p=prepare(raw.slice(a,b))
            if p.world is None:
                skipped.append(dict(trial=seq,camera=cam,reason="walking axes unavailable"))
                continue
            np.testing.assert_array_equal(p.walk.frame_ids,np.arange(a,b))
            rot,t,*_=camera(seq,cam)
            optical_axes=rot @ gait
            predicted=1000*p.walk.xyz[:,[0,*TARGET]]
            truth_cam=gt[a:b] @ rot.T+t
            absolute=predicted-truth_cam
            error=absolute[:,1:]-absolute[:,:1]
            # Independent calculation by converting both positions to the laboratory frame first.
            diff_world=(predicted-t) @ rot-gt[a:b]
            direct=(diff_world[:,1:]-diff_world[:,:1]) @ gait
            np.testing.assert_allclose(error @ optical_axes,direct,atol=1e-8)
            c=Clip(seq,cam,p,error,optical_axes,angle(-truth_cam[:,0].mean(0)@optical_axes),absolute[:,0])
            if seq in SEQUENCES and prior is not None:
                old=prior.loc[seq,cam]
                assert (a,b-1)==(old["first"],old["last"])
                np.testing.assert_allclose(rms(error),old.rms_mm,atol=1e-8)
            clips.append(c)
            mean=error.mean(0)
            rows.append(dict(**c.fields,first=a,last=b-1,raw_mpjpe=mpjpe(error),
                raw_rms=rms(error),mean_bias_rms=rms(mean),fluctuation_rms=rms(error-mean),
                static_energy=(rms(mean)/rms(error))**2,root_depth_bias=c.root_delta[:,2].mean(),
                yaw_error=circular_distance(c.yaw,c.true_yaw),
                transfer_axis_error=rms(mean @ optical_axes @ c.axes.T-mean)))
    assert len([c for c in clips if c.seq in SEQUENCES])==32
    csv("clips",rows)
    save_json(OUT/"exclusions_v0_1.json",skipped)
    return clips


def design(yaw):
    v=np.radians(yaw)
    return np.array([1.,np.cos(v),np.sin(v)])


def fit_bias(clips):
    n_by_subject=pd.Series([c.subject for c in clips]).value_counts()
    weights=np.array([1/n_by_subject[c.subject] for c in clips])
    weights/=weights.sum()
    gait=np.stack([c.error.mean(0) @ c.axes for c in clips])
    cam=np.stack([c.error.mean(0) for c in clips])
    def grouped(values,keys):
        return {key:np.average(values[mask],axis=0,weights=weights[mask]) for key in sorted(set(keys))
                for mask in [np.array(keys)==key]}
    x=np.stack([design(c.yaw) for c in clips])
    lhs=x.T@(weights[:,None]*x)+np.diag([0.,.15,.15])
    coeff=np.linalg.solve(lhs,x.T@(weights[:,None]*gait.reshape(len(gait),24))).reshape(3,8,3)
    return dict(camera_xyz=np.average(cam,axis=0,weights=weights),
                gait=np.average(gait,axis=0,weights=weights),azimuth=coeff,
                view=grouped(gait,[c.view for c in clips]),camera_id=grouped(cam,[c.cam for c in clips]))


def prediction(table,c,method):
    if method=="raw":
        return np.zeros((8,3))
    if method=="camera_xyz":
        return table[method]
    if method=="camera_id":
        return table[method][c.cam]
    if method=="view":
        bias=table[method].get(c.view,table["gait"])
    elif method.startswith("azimuth"):
        bias=np.einsum("i,ijk->jk",design(c.yaw),table["azimuth"])
    else:
        bias=table["gait"]
    return bias @ c.axes.T


def jsonable(value):
    return {key:jsonable(v) for key,v in value.items()} if isinstance(value,dict) else value.tolist()


def evaluate(clips):
    original=[c for c in clips if c.seq in SEQUENCES]
    tables={}
    output,components,transfers,offsets=[],[],[],{}
    for c in clips:
        train=[d for d in original if c.subject!=d.subject]
        for method in METHODS:
            subset=[d for d in train if method!="azimuth_unseen_camera" or d.cam!=c.cam]
            key=tuple((d.seq,d.cam) for d in subset)
            if key not in tables:
                tables[key]=fit_bias(subset)
            pred=prediction(tables[key],c,method)
            offsets[c.seq,c.cam,method]=pred
            corrected=c.error-pred
            mean=c.error.mean(0)
            before=1000*(c.pose.walk.xyz[:,TARGET]-c.pose.walk.xyz[:,:1])
            truth=before-c.error
            after=before-pred
            def angular(proximal,distal):
                return segment_angle(after[:,distal]-after[:,proximal],truth[:,distal]-truth[:,proximal])
            output.append(dict(**c.fields,method=method,mpjpe=mpjpe(corrected),rms=rms(corrected),
                delta=mpjpe(corrected)-mpjpe(c.error),bias_alignment=cosine(mean,pred) if method!="raw" else np.nan,
                mean_vector_error=rms(mean-pred),shank_deg=angular([4,5],[6,7]),forearm_deg=angular([0,1],[2,3])))
            for j,joint in enumerate(JOINTS):
                true_gait=mean[j] @ c.optical_axes
                est_gait=mean[j] @ c.axes
                components.append(dict(**c.fields,method=method,joint=joint,
                    bias_forward=true_gait[0],bias_left=true_gait[1],bias_up=true_gait[2],
                    estimated_axis_forward=est_gait[0],estimated_axis_left=est_gait[1],estimated_axis_up=est_gait[2],
                    camera_x=mean[j,0],camera_y=mean[j,1],camera_z=mean[j,2],
                    mpjpe=mpjpe(corrected[:,j]),bias_cos=cosine(mean[j],pred[j]) if method!="raw" else np.nan))
        if c.seq in SEQUENCES:
            continue
        for donor in original:
            # Reproduce the previous stress recipe on a target with optical measurements.
            b=donor.error.mean(0) @ donor.optical_axes @ c.axes.T
            obs=c.error.mean(0)
            transfers.append(dict(**c.fields,donor_trial=donor.seq,donor_camera=donor.cam,
                same_view=c.view==donor.view,same_camera=c.cam==donor.cam,
                yaw_difference=circular_distance(c.true_yaw,donor.true_yaw),
                cosine=cosine(obs,b),magnitude_ratio=rms(b)/rms(obs),
                rmse_raw=rms(c.error),rmse_minus=rms(c.error-b),rmse_plus=rms(c.error+b),
                minus_mpjpe=mpjpe(c.error-b),plus_mpjpe=mpjpe(c.error+b)))
    csv("pose_comparisons",output)
    csv("joint_components",components)
    csv("donor_replay",transfers)
    centered=[]
    for trial in dict.fromkeys(c.seq for c in clips):
        views=[c for c in clips if c.seq==trial]
        if len(views)!=len(CAMERAS):
            continue
        actual=np.stack([c.error.mean(0) @ c.optical_axes for c in views])
        effect=actual-actual.mean(0)
        for method in METHODS:
            predicted=np.stack([offsets[c.seq,c.cam,method] @ c.optical_axes for c in views])
            effect_hat=predicted-predicted.mean(0)
            centered.append(dict(trial=trial,subject=views[0].subject,split=views[0].fields["split"],method=method,
                observed_view_rms=rms(effect),residual_view_rms=rms(effect-effect_hat),
                view_cosine=cosine(effect,effect_hat) if np.linalg.norm(effect_hat)>1e-8 else np.nan))
    csv("within_walk_view_effect",centered)
    save_json(OUT/"bias_coefficients_v0_1.json",dict(training_trials=list(SEQUENCES),joints=list(JOINTS),
        units="mm",sign="Nova minus Vicon. Subtract the predicted vector.",ridge=.15,
        coefficients=jsonable(fit_bias(original))))
    return offsets


def check_previous_injection(clips):
    from scripts.dataset import frame_sizes
    from core.plugin import discover
    plugin=next(p for p in discover(HUB/"examples")[0] if p.manifest.id==MODELS[-1])
    scores=pd.read_csv(PREVIOUS/"model_scores_v0_1.csv")
    scores=scores[(scores.dataset=="KOA-PD-NM")&(scores.model==MODELS[-1])]
    meta=pd.read_csv(ROOT/"frame_reports/video_metadata_v0_1.csv",dtype=str).fillna("")
    meta=meta[meta.dataset=="KOA-PD-NM"].copy()
    meta["person"]=meta.group+"_"+meta.severity+"_"+meta.subject_id
    people=sorted(meta.person.unique(),key=lambda s:hashlib.sha256(s.encode()).digest())
    assigned={pid:SEQUENCES[i%len(SEQUENCES)] for i,pid in enumerate(people)}
    paths={Path(r.output).stem:r.output for r in meta.itertuples()}
    sizes=frame_sizes(ROOT)
    lookup={(c.seq,c.cam):c for c in clips}
    results=[]
    for trial,group in scores.groupby("trial"):
        p=prepare(nova77.load(ROOT/"frame"/paths[trial],size=sizes[paths[trial]]))
        assert not plugin.check(p)
        for r in group.itertuples():
            if r.variant=="native":
                continue
            _,cam,sign=r.variant.split("_")
            assert assigned[r.subject]==r.donor
            c=lookup[r.donor,cam]
            applied=(c.error @ c.optical_axes).mean(0) @ axes_matrix(p.world.axes).T * int(sign)
            q=apply_offsets(p,applied[None]/1000)
            np.testing.assert_allclose((q.walk.xyz[:,TARGET]-p.walk.xyz[:,TARGET])*1000,
                np.broadcast_to(applied,(len(p.walk),8,3)),atol=1e-9)
            result=plugin.predict(plugin.adapt(q))["score"]
            results.append(dict(trial=trial,source=r.donor,camera=cam,sign=sign,abs_score_diff=abs(r.score-result)))
    csv("prior_injection_replay",results)
    assert len(results)==len(scores[scores.variant!="native"])
    assert max(r["abs_score_diff"] for r in results)<1e-9


def downstream(clips,offsets):
    from core.plugin import discover
    import torch
    from audit_gait_model_error_v0_2 import model_outputs
    ckpt=STUDY/"sample_data/model_zoo/kinect3d_models_to_share/v2/13/0.1/1/all/(0,0,0)/gait_feats_False/checkpoint_final.pt"
    os.environ["STGCN_WEIGHTS"]=str(ckpt)
    torch.set_num_threads(2)
    plugins={p.manifest.id:p for folder in ("plugins","examples") for p in discover(HUB/folder)[0]
             if p.manifest.id in MODELS}
    assert set(plugins)==set(MODELS)
    result=[]
    availability=[]
    for name,plugin in plugins.items():
        inputs,meta=[],[]
        for c in clips:
            for method in ("raw","gait","view","azimuth","vicon8"):
                if method=="raw":
                    p=c.pose
                else:
                    residual=c.error if method=="vicon8" else offsets[c.seq,c.cam,method][None]
                    p=apply_offsets(c.pose,-residual/1000)
                eligible=not plugin.check(p)
                if not eligible:
                    continue
                inputs.append(plugin.adapt(p))
                meta.append(dict(**c.fields,model=name,method=method))
        ix=pd.DataFrame(meta)
        paired=[]
        for _,g in ix.groupby(["trial","camera"]):
            ref=g[g.method=="vicon8"]
            if len(ref):
                paired.extend((idx,ref.index[0]) for idx in g.index)
        y,_,_,_,dist=model_outputs(name,plugin,inputs,np.array(paired),STUDY,"cpu")
        grades=label(name,y)
        for (a,b),d in zip(paired,dist):
            result.append(dict(**meta[a],score=y[a],ref_score=y[b],grade=grades[a],ref_grade=grades[b],
                             abs_difference=abs(y[a]-y[b]),mismatch=grades[a]!=grades[b],feature_distance=d))
        accepted={(r["trial"],r["camera"],r["method"]) for r in meta}
        for c in clips:
            availability.append(dict(**c.fields,model=name,**{
                "eligible_"+m:(c.seq,c.cam,m) in accepted for m in ("raw","gait","view","azimuth","vicon8")}))
    csv("model_eligibility",availability)
    csv("model_comparisons",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-prior-replay",action="store_true")
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    clips=read_clips()
    print("Synchronized clips:",len(clips),flush=True)
    offsets=evaluate(clips)
    if not args.skip_prior_replay:
        check_previous_injection(clips)
    downstream(clips,offsets)
    print("Completed signed error, donor replay and model comparisons.",flush=True)
