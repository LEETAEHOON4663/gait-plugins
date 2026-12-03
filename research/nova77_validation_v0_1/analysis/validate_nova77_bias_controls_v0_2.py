"""Hold-out controls for skeleton shape, camera azimuth and train/test preprocessing."""
from itertools import permutations, combinations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from validate_nova77_direction_bias_v0_2 import (
    HOLDOUT, JOINTS, MODELS, OUT, PREVIOUS, SEQUENCES, TARGET, csv, design, fit_bias,
    label, mpjpe, prediction, read_clips, rms, save_json,
)
from check_nova77_bias_transfer_v0_2 import clinical_features


def optical_controls(clips):
    training=[c for c in clips if c.seq in SEQUENCES]
    table=fit_bias(training)
    rows,pairs,scrambled=[],[],[]
    for trial in HOLDOUT:
        cameras=[c for c in clips if c.seq==trial]
        assert len(cameras)==4
        distances=np.zeros((4,4))
        for i,c in enumerate(cameras):
            native=1000*(c.pose.walk.xyz[:,TARGET]-c.pose.walk.xyz[:,:1])
            truth=native-c.error
            b=prediction(table,c,"azimuth")
            shared=b.mean(0)
            backwards=np.einsum("i,ijk->jk",design(c.yaw+180),table["azimuth"])@c.axes.T
            conditions={"raw":np.zeros_like(b),"shared_only":shared,"joint_only":b-shared,"full":b,
                        "plus_sign":-b,"yaw_plus_180":backwards}
            for method,offset in conditions.items():
                after=native-offset
                err=after-truth
                translation=err.mean(1,keepdims=True)
                shape=err-translation
                np.testing.assert_allclose(rms(err)**2,rms(translation)**2+rms(shape)**2,rtol=1e-10)
                indexed=np.array(list(combinations(range(8),2)))
                a,z=indexed.T
                def lengths(x):
                    return np.linalg.norm(x[:,a]-x[:,z],axis=-1)
                length_delta=np.abs(lengths(after)-lengths(truth))
                rows.append(dict(trial=trial,subject=c.subject,camera=c.cam,method=method,
                    mpjpe=mpjpe(err),centroid_mpjpe=mpjpe(translation),shape_mpjpe=mpjpe(shape),
                    total_mse=rms(err)**2,centroid_mse=rms(translation)**2,shape_mse=rms(shape)**2,
                    distance_matrix_mae=length_delta.mean(),velocity_mae_mm_s=mpjpe(np.diff(err,axis=0))*25))
                if method in ("raw","full"):
                    pairs.extend(dict(trial=trial,subject=c.subject,camera=c.cam,method=method,
                        joint_a=JOINTS[l],joint_b=JOINTS[r],mae_mm=v)
                        for (l,r),v in zip(indexed,length_delta.mean(0)))
            for j,other in enumerate(cameras):
                wrong=np.einsum("i,ijk->jk",design(other.yaw),table["azimuth"])@c.axes.T
                distances[i,j]=mpjpe(c.error-wrong)
            np.testing.assert_allclose(distances[i,i],mpjpe(c.error-b),atol=1e-9)
        costs=[distances[np.arange(4),perm].mean() for perm in permutations(range(4))]
        scrambled.append(costs)
    csv("shape_controls",rows)
    csv("interjoint_pair_errors",pairs)
    rng=np.random.default_rng(20261202)
    random_cost=np.stack([rng.choice(v,50000) for v in scrambled]).mean(0)
    correct=np.mean([v[0] for v in scrambled])
    save_json(OUT/"yaw_permutation_v0_1.json",dict(people=len(scrambled),permutations_per_person=24,
        permutations_sampled=len(random_cost),seed=20261202,matched=correct,random_mean=random_cost.mean(),
        random_quantiles=np.percentile(random_cost,[2.5,50,97.5]).tolist(),
        p_lower=(1+np.sum(random_cost<=correct+1e-10))/(len(random_cost)+1)))


def paired_auc_delta(positive_a,negative_a,positive_b,negative_b):
    # Fixed paired out-of-fold predictions, resampling participants inside their diagnosis stratum.
    def concordance(pos,neg):
        return (pos[:,None]>neg)+.5*(pos[:,None]==neg)
    d=concordance(positive_b,negative_b)-concordance(positive_a,negative_a)
    rng=np.random.default_rng(20261202)
    p,n=d.shape
    w=rng.multinomial(p,np.full(p,1/p),size=4000)/p
    v=rng.multinomial(n,np.full(n,1/n),size=4000)/n
    return np.percentile(((w@d)*v).sum(1),[2.5,97.5])


def clinical_controls():
    from examples.koa_gait_baseline import train
    data,feat=clinical_features()
    methods=("native","azimuth")
    features=feat.FEATURE_SETS["all"]
    wide=data.groupby(["method","subject"])[features].mean()
    assert data.groupby("trial").method.nunique().eq(2).all()
    base=wide.loc["native"]
    groups=data.groupby("subject").group.first().loc[base.index]
    folds=pd.read_csv(PREVIOUS/"koa_oof_scores_v0_1.csv")
    folds=folds[folds.variant=="native"].set_index("subject")
    rows=[]
    for (seed,fold),test in folds.groupby(["seed","fold"]):
        tr=base.index.difference(test.index)
        y=groups[tr].eq("KOA").to_numpy()
        for train_key in methods:
            values=wide.loc[train_key].loc[tr]
            if train_key=="native":
                (fs,c),=test[["feature_set","C"]].drop_duplicates().itertuples(index=False,name=None)
            else:
                fs,c=train.pick(values.to_dict("records"),y,groups.loc[tr].to_numpy(),feat,seed)
            cols=feat.FEATURE_SETS[fs]
            fitted=train.lr(c).fit(values[cols].to_numpy(),y)
            for test_key in methods:
                preds=fitted.predict_proba(wide.loc[test_key].loc[test.index,cols].to_numpy())[:,1]
                if train_key==test_key=="native":
                    np.testing.assert_allclose(preds,test.score,atol=1e-9)
                rows.extend(dict(subject=pid,group=groups[pid],seed=seed,fold=fold,training=train_key,
                    testing=test_key,features=fs,C=c,score=v) for pid,v in zip(test.index,preds))
    csv("clinical_crossed_oof",rows)
    scores=pd.DataFrame(rows).groupby(["subject","group","training","testing"]).score.mean().unstack(["training","testing"])
    group=scores.index.get_level_values("group").to_numpy()
    base=scores["native","native"].to_numpy()
    baseline=label(MODELS[-1],base)
    vals=[]
    for (tr,te),s in scores.items():
        s=s.to_numpy()
        grades=label(MODELS[-1],s)
        row=dict(training=tr,testing=te,people=len(s),flips=(baseline!=grades).sum(),
            direct=((baseline=="negative")&(grades=="positive")|(baseline=="positive")&(grades=="negative")).sum())
        for k in ("KOA","NM","PD"):
            for grade in ("positive","negative","indeterminate"):
                row[k+"_"+grade]=((group==k)&(grades==grade)).sum()
        for other in ("NM","PD"):
            use=np.isin(group,["KOA",other])
            row["auc_"+other]=roc_auc_score(group[use]=="KOA",s[use])
            lo,hi=paired_auc_delta(base[group=="KOA"],base[group==other],s[group=="KOA"],s[group==other])
            row["auc_delta_"+other+"_lo"]=lo
            row["auc_delta_"+other+"_hi"]=hi
        vals.append(row)
    csv("clinical_crossed_summary",vals)


if __name__=="__main__":
    optical_controls(read_clips())
    clinical_controls()
