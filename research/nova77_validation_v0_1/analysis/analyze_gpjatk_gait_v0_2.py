"""Measure paired joint errors, gait waveforms and kinematic event timing on the GPJATK pilot."""
from collections import defaultdict
from itertools import combinations
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import spearmanr

from evaluate_gpjatk_nova77_v0_2 import REPORT, CONDITIONS, load_pose, ordered_mapping, visible, write_csv
from mocap_reference_v0_2 import CAMERAS, GP, PILOT, SEQUENCES, camera, project, save_json, trial

OUT = REPORT / "gait_features_v0_1"
MAP = ordered_mapping()
NAMES = ["Pelvis", "L elbow", "R elbow", "L wrist", "R wrist", "L knee", "R knee",
         "L ankle", "R ankle", "L shoulder", "R shoulder", "L toe", "R toe"]
INDICES = [m["nova"] for m in MAP] + [67, 72]
EXPECTED = [0, 13, 41, 14, 42, 68, 73, 69, 74, 12, 40, 71, 76, 67, 72]
EXTRA = ["LKneeAngles", "RKneeAngles", "LElbowAngles", "RElbowAngles", "LHEE", "RHEE", "LPSI", "RPSI"]
TABLES = defaultdict(list)


def optical(seq):
    import ezc3d
    data = ezc3d.c3d(str(GP / "Sequences" / seq / "MoCap" / f"{seq}.c3d"))
    start, count = trial(seq)
    params = data["parameters"]["POINT"]
    labels = [pt["c3d"] for pt in MAP] + EXTRA
    assert params["UNITS"]["value"] == ["mm"] and params["ANGLE_UNITS"]["value"] == ["deg"]
    assert set(EXTRA[:4]).issubset(params["ANGLES"]["value"]) and data["header"]["points"]["frame_rate"] == 100
    assert data["parameters"]["EVENT"]["USED"]["value"][0] == 0
    idx = [params["LABELS"]["value"].index(key) for key in labels]
    first = 4*start - data["header"]["points"]["first_frame"]
    stop = first + 4*(count-1) + 1
    xyz = data["data"]["points"][:3, idx, first:stop].transpose(2, 1, 0).copy()
    invalid = data["data"]["meta_points"]["residuals"][0, idx, first:stop].T < 0
    xyz[invalid] = np.nan
    return xyz


def heading(pelvis):
    size = max(len(pelvis)//5, 1)
    delta = np.nanmedian(pelvis[-size:, :2], axis=0) - np.nanmedian(pelvis[:size, :2], axis=0)
    if not np.isfinite(delta).all() or np.linalg.norm(delta) < 250:
        raise ValueError("Insufficient horizontal progression to determine heading")
    return np.r_[delta / np.linalg.norm(delta), 0.]


def vector_r(a, b):
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return np.sum(a*b)/denom if denom > 1e-9 else np.nan


def norm(a):
    return np.linalg.norm(a, axis=-1)


def joint_errors(meta, p, g):
    error = p[:, :len(MAP)] - g[:, :len(MAP)]
    for i, name in enumerate(NAMES):
        a = error[:, i]
        mask = np.isfinite(a).all(axis=1)
        rel = (a - error[:, 0])[mask]
        TABLES["joints"].append(dict(**meta, joint=name, n=int(mask.sum()),
                                     mpjpe_mm=norm(a[mask]).mean(), pelvis_mpjpe_mm=norm(rel).mean(),
                                     pelvis_temporally_centered_mm=norm(rel-rel.mean(axis=0)).mean()))
    for i, j in combinations(range(len(MAP)), 2):
        good = np.isfinite(error[:, [i,j]]).all(axis=(1,2))
        if good.sum() < 3:
            continue
        a, b = error[good,i], error[good,j]
        root = error[good,0]
        displacement = a-b
        length_delta = norm(p[good,i]-p[good,j]) - norm(g[good,i]-g[good,j])
        TABLES["joint_pairs"].append(dict(**meta, a=NAMES[i], b=NAMES[j], n=int(good.sum()),
            world_vector_r=vector_r(a,b), pelvis_vector_r=vector_r(a-root,b-root) if i else np.nan,
            world_magnitude_r=vector_r(norm(a),norm(b)),
            pair_vector_mae_mm=norm(displacement).mean(), length_mae_mm=np.abs(length_delta).mean(),
            length_bias_mm=length_delta.mean()))


def excursion(x):
    return np.percentile(x,95)-np.percentile(x,5)


def flexion(shoulder, elbow, wrist):
    a, b = elbow-shoulder, wrist-elbow
    return np.degrees(np.arctan2(norm(np.cross(a,b)), (a*b).sum(axis=-1)))


def forward_tilt(segment, axis):
    return np.degrees(np.arctan2(segment@axis, -segment[:,2]))


def angles(meta, p, g, axis, ref_axis, mask):
    trace = {}
    for side, (elbow, wrist, knee, ankle, sh, hip) in enumerate(((1,3,5,7,9,13),(2,4,6,8,10,14))):
        side_label = ("L","R")[side]
        shin = forward_tilt(p[:,ankle]-p[:,knee],axis)
        knee_nova = forward_tilt(p[:,knee]-p[:,hip],axis)-shin
        knee_nova = (knee_nova+180)%360-180
        pairs = {
            "knee_flexion": (knee_nova, g[:,13+side,0]),
            "elbow_flexion": (flexion(p[:,sh],p[:,elbow],p[:,wrist]), g[:,15+side,0]),
            "shank_tilt": (shin, forward_tilt(g[:,ankle]-g[:,knee],ref_axis))}
        for key, (x,y) in pairs.items():
            good = mask & np.isfinite(x+y)
            trace[side_label,key] = (np.where(good,x,np.nan), np.where(good,y,np.nan))
            x, y = x[good], y[good]
            diff = x-y
            TABLES["angles"].append(dict(**meta, side=side_label, feature=key, n=len(diff),
                mae_deg=np.abs(diff).mean(), bias_deg=diff.mean(),
                centered_mae_deg=np.abs(diff-diff.mean()).mean(), waveform_r=vector_r(x,y),
                nova_excursion_deg=excursion(x), vicon_excursion_deg=excursion(y),
                excursion_error_deg=excursion(x)-excursion(y)))
    return trace


def coupling(meta, p, g, axis, ref_axis):
    for a,b in [(7,8),(3,8),(4,7),(3,4)]:
        def signals(x, direction):
            return ((x[:,[a,b]]-x[:,0:1])@direction).T
        x1,x2 = signals(p,axis)
        y1,y2 = signals(g,ref_axis)
        good = np.isfinite(x1+x2+y1+y2)
        x, y = vector_r(x1[good],x2[good]), vector_r(y1[good],y2[good])
        TABLES["coupling"].append(dict(**meta, a=NAMES[a], b=NAMES[b], n=int(good.sum()),
            nova_r=x, vicon_r=y, difference_r=x-y))


def bilateral_features(meta, trace, p, g, axis, ref_axis, mask):
    knee = [trace[side,"knee_flexion"] for side in ("L","R")]
    curves = np.array(knee)
    valid = mask & np.isfinite(curves).all(axis=(0,1))
    left, right = curves[:,:,valid]
    wrist = [(pose[:,[3,4]]-pose[:,0:1])@direction for pose,direction in ((p,axis),(g,ref_axis))]
    wrist_valid = mask & np.isfinite(wrist).all(axis=(0,2))
    # Positive signed differences mean more excursion or more flexion on the left.
    values = {
        "knee_excursion_L_minus_R_deg": [excursion(l)-excursion(r) for l,r in zip(left,right)],
        "knee_mean_L_minus_R_deg": (left-right).mean(axis=1),
    }
    spans = np.array([[excursion(side) for side in wave[wrist_valid].T] for wave in wrist])
    values["wrist_excursion_L_mm"] = spans[:,0]
    values["wrist_excursion_R_mm"] = spans[:,1]
    values["wrist_excursion_asymmetry_pct"] = 200*(spans[:,0]-spans[:,1])/spans.sum(axis=1)
    for name,(x,y) in values.items():
        TABLES["bilateral"].append(dict(**meta,feature=name,nova=x,vicon=y,difference=x-y))


def runs(mask):
    return zip(np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))==1),
               np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))==-1))


def peaks(signal, hz, start):
    # Process continuous observations only. The same durations and prominence apply at both native rates.
    events = []
    for foot, wave in zip(("L","R"), signal.T):
        smoothed = savgol_filter(wave, 2*round(.08*hz)+1, 2)
        loc, _ = find_peaks(smoothed, prominence=50., distance=round(.50*hz))
        for i in loc:
            if .16-1e-8 <= i/hz <= (len(wave)-1)/hz-.16+1e-8:
                events.append((round(start + i/hz, 4),foot))
    return sorted(events)


def match_events(pred, truth, tolerance):
    choices = sorted((abs(t-u),i,j) for i,(t,s) in enumerate(pred) for j,(u,v) in enumerate(truth)
                     if s==v and abs(t-u)<=tolerance+1e-8)
    matched, used = {}, set()
    for _,i,j in choices:
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched


def steps(events):
    return [(i,events[i][1],events[i][0]-events[i-1][0]) for i in range(1,len(events))
            if events[i][1] != events[i-1][1]]


def rhythm_metrics(values):
    duration = np.array([v for _,v in values])
    sides = [np.array([v for s,v in values if s==foot]) for foot in ("L","R")]
    return {
        "cadence_steps_min": 60/duration.mean() if len(duration) else np.nan,
        "step_time_cv_pct": 100*duration.std(ddof=1)/duration.mean() if len(duration)>=4 else np.nan,
        "step_asymmetry_pct": 200*(sides[0].mean()-sides[1].mean())/(sides[0].mean()+sides[1].mean())
        if min(map(len,sides))>=2 else np.nan}


def rhythm(meta, p, ref100, mask, axis, ref_axis):
    nova = (p[:,[7,8]]-p[:,0:1])@axis
    sacrum = ref100[:,19:21].mean(axis=1,keepdims=True)
    vicon = (ref100[:,17:19]-sacrum)@ref_axis
    ref_good = np.isfinite(vicon).all(axis=1)
    # Require every 100 Hz reference sample between adjacent 25 Hz frames.
    mask = mask & np.isfinite(nova).all(axis=1) & ref_good[::4]
    for i in np.flatnonzero(~ref_good):
        mask[i//4:min(i//4+2,len(mask))] = False
    pred_steps, ref_steps = [], []
    for seg,(a,b) in enumerate(runs(mask)):
        if (b-a-1)/25 < 1.25:
            continue
        pred = peaks(nova[a:b],25,a/25)
        ref = peaks(vicon[4*a:4*(b-1)+1],100,a/25)
        base = dict(**meta, segment=seg, first_frame=int(a), last_frame=int(b-1))
        for tol in (.04,.08,.12,.16):
            pairs = match_events(pred,ref,tol)
            TABLES["event_counts"].append(dict(**base, tolerance_ms=round(tol*1000),
                                                nova=len(pred), vicon=len(ref), matched=len(pairs)))
        pairs = match_events(pred,ref,.12)
        rev = {j:i for i,j in pairs.items()}
        for j,(t,foot) in enumerate(ref):
            i = rev.get(j)
            TABLES["events"].append(dict(**base, side=foot, status="matched" if i is not None else "miss",
                vicon_s=t, nova_s=pred[i][0] if i is not None else np.nan,
                error_ms=1000*(pred[i][0]-t) if i is not None else np.nan))
        for i,(t,foot) in enumerate(pred):
            if i not in pairs:
                TABLES["events"].append(dict(**base, side=foot,status="extra",vicon_s=np.nan,nova_s=t,error_ms=np.nan))
        pred_steps.extend((side,v) for _,side,v in steps(pred))
        ref_steps.extend((side,v) for _,side,v in steps(ref))
        for i,j in sorted(pairs.items()):
            for name,win,unit in (("step_time_ms",1,1000),("stride_time_ms",2,1000),("opposite_step_phase_pct",2,100)):
                if i<win or j<win or any(pairs.get(i-k)!=j-k for k in range(1,win+1)):
                    continue
                if any(pred[i-k][1]==pred[i-k-1][1] for k in range(win)):
                    continue
                def value(e,n):
                    span=e[n][0]-e[n-win][0]
                    return unit*(e[n-1][0]-e[n-2][0])/span if name=="opposite_step_phase_pct" else unit*span
                x,y=value(pred,i),value(ref,j)
                TABLES["intervals"].append(dict(**base, side=pred[i][1], vicon_end_s=ref[j][0],
                    feature=name, nova=x, vicon=y, difference=x-y))
    for k,x in rhythm_metrics(pred_steps).items():
        y = rhythm_metrics(ref_steps)[k]
        TABLES["rhythm"].append(dict(**meta,feature=k,nova_steps=len(pred_steps),vicon_steps=len(ref_steps),
                                     nova=x,vicon=y,difference=x-y))


def figure(trace):
    fig, axes = plt.subplots(1, 3, figsize=(14,4.5),layout="constrained",
                             gridspec_kw={"width_ratios":[1,1,1.4]})
    for ax,field,title in zip(axes,("world_vector_r","pelvis_vector_r"),("World coordinates","Pelvis-relative coordinates")):
        matrix=np.eye(8)
        rows=[r for r in TABLES["joint_pairs"] if r["condition"]=="calibrated"]
        for i,j in combinations(range(8),2):
            vals=[r[field] for r in rows if (r["a"],r["b"])==(NAMES[1+i],NAMES[1+j])]
            matrix[i,j]=matrix[j,i]=np.median(vals)
        im=ax.imshow(matrix,cmap="RdBu_r",vmin=-1,vmax=1)
        for i,j in np.ndindex(matrix.shape):
            if i!=j:
                ax.text(j,i,f"{matrix[i,j]:.1f}",ha="center",va="center",fontsize=7,
                        color="white" if abs(matrix[i,j])>.63 else "black")
        labels=["LE","RE","LW","RW","LK","RK","LA","RA"]
        ax.set(xticks=range(8),yticks=range(8),xticklabels=labels,yticklabels=labels,title=title)
    fig.colorbar(im,ax=axes[:2],shrink=.60,label="Error vector correlation")
    ax=axes[2]
    t=np.arange(len(trace[0]))/25
    ax.plot(t,trace[1],lw=2.2,c="#172c49",label="Vicon")
    ax.plot(t,trace[0],lw=1.6,c="#cb5434",label="Nova-77")
    ax.set(title="Left knee flexion | p1s1, camera 1",xlabel="Time (s)",ylabel="Degrees")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(OUT/"joint_errors_and_knee_v0_1.png",dpi=180)
    plt.close(fig)


def summarize_features():
    keys = ["subject","trial","camera","condition"]
    angles_df = pd.DataFrame(TABLES["angles"])
    rhythm_df = pd.DataFrame(TABLES["rhythm"])
    coupling_df = pd.DataFrame(TABLES["coupling"])
    bilateral_df = pd.DataFrame(TABLES["bilateral"])
    intervals_df = pd.DataFrame(TABLES["intervals"])
    # Each feature gets one error per trial/view, for like-for-like comparisons with absolute MPJPE.
    angles_df["difference"] = angles_df.mae_deg
    angles_df["feature"] = angles_df.feature + "_" + angles_df.side
    coupling_df["feature"] = coupling_df.a + "_" + coupling_df.b + "_coupling_r"
    coupling_df["difference"] = coupling_df.difference_r
    intervals_df["difference"] = intervals_df.difference.abs()
    intervals_df = intervals_df.groupby(keys+["feature"],as_index=False).difference.mean()
    features = pd.concat([d[keys+["feature","difference"]] for d in
                          (angles_df,rhythm_df,coupling_df,intervals_df,bilateral_df)])
    poses = pd.read_csv(REPORT/"gpjatk_per_view_v0_1.csv")
    features = features.merge(poses[["trial","camera","condition","mpjpe_mm"]],validate="many_to_one")
    features["abs_error"] = features.difference.abs()
    out = []
    for (cond,key), section in features.groupby(["condition","feature"]):
        section = section.dropna(subset=["abs_error","mpjpe_mm"])
        subject_means = section.groupby("subject").abs_error.mean()
        # Remove trial offsets using ranks inside each set of four simultaneous views.
        ranks = section.groupby("trial")[["abs_error","mpjpe_mm"]].rank()
        ranks -= ranks.groupby(section.trial).transform("mean")
        within = vector_r(ranks.mpjpe_mm.to_numpy(),ranks.abs_error.to_numpy())
        out.append(dict(condition=cond, feature=key, clips=len(section), subjects=len(subject_means),
            clip_error_mean=section.abs_error.mean(), clip_error_median=section.abs_error.median(),
            clip_error_p90=section.abs_error.quantile(.90), min_subject_mean=subject_means.min(),
            max_subject_mean=subject_means.max(), spearman_mpjpe_vs_error=spearmanr(section.mpjpe_mm,section.abs_error).statistic,
            within_trial_rank_r=within))
    write_csv(OUT/"feature_errors_v0_1.csv",out)

    spread = []
    ids = ["subject","trial","condition","feature"]
    # For angles, compare the excursion observed by each camera (one number per side per clip).
    angles_df["nova"] = angles_df.nova_excursion_deg
    angles_df["feature"] += "_excursion_deg"
    coupling_df["nova"] = coupling_df.nova_r
    for df in (angles_df,rhythm_df,coupling_df,bilateral_df):
        for group, section in df.groupby(ids):
            values = section.nova.dropna()
            differences = [abs(v-w) for v,w in combinations(values,2)]
            if differences:
                spread.append(dict(zip(ids,group), available_views=len(values), camera_pairs=len(differences),
                    median_camera_pair_abs_difference=np.median(differences), max_minus_min=values.max()-values.min()))
    write_csv(OUT/"view_spread_v0_1.csv",spread)

    fig, axes = plt.subplots(1, 3, figsize=(12.5,4), layout="constrained")
    panels = [(rhythm_df,"cadence_steps_min","Cadence (steps/min)"),
              (bilateral_df,"knee_mean_L_minus_R_deg","Mean knee flexion L - R (deg)"),
              (bilateral_df,"wrist_excursion_asymmetry_pct","Wrist excursion asymmetry (%)")]
    for ax,(df,feature,label) in zip(axes,panels):
        values = df[(df.condition=="calibrated") & (df.feature==feature)]
        limits = [min(values.vicon.min(),values.nova.min()),max(values.vicon.max(),values.nova.max())]
        pad = .08*(limits[1]-limits[0])
        limits = [limits[0]-pad,limits[1]+pad]
        ax.plot(limits,limits,color=".55",lw=1,ls="--",zorder=1)
        if limits[0]<0:
            ax.axhline(0,color=".84",lw=.8)
            ax.axvline(0,color=".84",lw=.8)
        for subject,group in values.groupby("subject",sort=False):
            ax.scatter(group.vicon,group.nova,s=27,alpha=.75,label=subject)
        ax.set(xlim=limits,ylim=limits,aspect="equal",xlabel="Vicon",ylabel="Nova-77",title=label)
    axes[0].legend(frameon=False,ncol=2,fontsize="small")
    fig.savefig(OUT/"gait_feature_agreement_v0_1.png",dpi=180)
    plt.close(fig)


def main():
    assert INDICES == EXPECTED
    OUT.mkdir(exist_ok=True)
    trace_example=None
    for seq in SEQUENCES:
        ref100=optical(seq)
        g=ref100[::4]
        count=len(g)
        axis=heading(g[:,0])
        common=np.isfinite(g[:,:9]).all(axis=(1,2))
        predictions={}
        for cam in CAMERAS:
            calib=camera(seq,cam)
            common &= visible(project(g[:,:9],calib)).all(axis=1)
            for cond in CONDITIONS:
                p,_=load_pose(PILOT/seq/cam/f"{cond}.jsonl",count,INDICES)
                common &= np.isfinite(p[:,:9]).all(axis=(1,2))
                predictions[cam,cond]=(p-calib[1])@calib[0]
        for (cam,cond),p in predictions.items():
            meta=dict(subject=seq.split("s")[0],trial=seq,camera=cam,condition=cond)
            pred_axis=heading(p[:,0])
            joint_errors(meta,p[common],g[common])
            trace=angles(meta,p,g,pred_axis,axis,common)
            if (seq,cam,cond)==("p1s1","c1","calibrated"):
                trace_example=trace["L","knee_flexion"]
            coupling(meta,p[common],g[common],pred_axis,axis)
            bilateral_features(meta,trace,p,g,pred_axis,axis,common)
            rhythm(meta,p,ref100,common,pred_axis,axis)
    for table,rows in TABLES.items():
        write_csv(OUT/f"{table}_v0_1.csv",rows)
    summarize_features()
    figure(trace_example)
    save_json(OUT/"settings_v0_1.json",dict(sequences=SEQUENCES,views=CAMERAS,conditions=CONDITIONS,
        timings_hz={"nova":25,"vicon_events":100,"paired_angles":25}, pairs=78,
        event_min_prominence_mm=50, same_foot_min_separation_s=.5, edge_margin_s=.16,
        savgol_half_window_s=.08, event_matching_s=.12, tables={k:len(v) for k,v in TABLES.items()}))
    print({k:len(v) for k,v in TABLES.items()})


if __name__=="__main__":
    main()
