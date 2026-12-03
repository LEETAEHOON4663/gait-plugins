"""Evaluate the GPJATK pilot against Vicon on identical valid frames."""
import csv
from itertools import combinations
import json

import numpy as np

from mocap_reference_v0_2 import (
    CAMERAS, PILOT, ordered_mapping, SEQUENCES, camera, project, read_json, reference, save_json, trial,
)

from paths_v0_1 import RUN
REPORT = RUN / "pilot"

CONDITIONS = ("calibrated", "default")
MAIN = slice(1, 9)


def mean_distance(left, right):
    return float(np.linalg.norm(left - right, axis=-1).mean())


def pa_distance(predicted, truth):
    predicted = predicted - predicted.mean(axis=1, keepdims=True)
    truth_center = truth.mean(axis=1, keepdims=True)
    centered = truth - truth_center
    u, singular, vt = np.linalg.svd(predicted.transpose(0, 2, 1) @ centered)
    signo = np.where(np.linalg.det(u @ vt) < 0, -1., 1.)
    u[:, :, -1] *= signo[:, None]
    rotation = u @ vt
    singular[:, -1] *= signo
    factor = singular.sum(axis=1) / np.square(predicted).sum(axis=(1, 2))
    aligned = (predicted @ rotation) * factor[:, None, None] + truth_center
    return mean_distance(aligned, truth)


def load_pose(path, count, indices):
    xyz = np.full((count, len(indices), 3), np.nan)
    xy = np.full((count, len(indices), 2), np.nan)
    with path.open() as stream:
        rows = [json.loads(s) for s in stream]
    if [r["frame_id"] for r in rows] != list(range(count)) or any(r["time_ms"] != 40*i for i,r in enumerate(rows)):
        raise ValueError(f"Missing timeline entries: {path}")
    for r in rows:
        if r["detections"]:
            pose, = r["detections"]
            if pose["tracking_id"] != 1:
                raise ValueError(f"Unexpected tracking ID in {path}")
            xyz[r["frame_id"]] = np.asarray(pose["keypoints_3d"])[indices] * 1000.
            xy[r["frame_id"]] = np.asarray(pose["keypoints_2d"])[indices]
    return xyz, xy


def visible(xy):
    return (np.isfinite(xy).all(axis=-1) & (xy[...,0] >= 0) & (xy[...,0] < 960)
            & (xy[...,1] >= 0) & (xy[...,1] < 540))


def scores(pred, ref):
    x, y = pred[:, MAIN], ref[:, MAIN]
    return {"mpjpe_mm": mean_distance(x, y),
            "pelvis_mpjpe_mm": mean_distance(x - pred[:, :1], y - ref[:, :1]),
            "pa_mpjpe_mm": pa_distance(x, y),
            "pelvis_position_error_mm": mean_distance(pred[:, 0], ref[:, 0])}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    mapping = ordered_mapping()
    labels = [item["c3d"] for item in mapping]
    indices = [item["nova"] for item in mapping]
    clip_rows, pair_rows, lag_rows, joints_rows = [], [], [], []
    coverage, directions = [], []
    totals = {cond: {"pred": [], "ref": []} for cond in CONDITIONS}
    for seq in SEQUENCES:
        start, count = trial(seq)
        gt = reference(seq, labels)
        lag_gt = {lag: reference(seq, labels, lag=lag) for lag in (-1, 0, 1)}
        trajectory = gt[:, 0, :2]
        direction = np.nanmedian(trajectory[-count//5:], axis=0) - np.nanmedian(trajectory[:count//5], axis=0)
        heading = float(np.degrees(np.arctan2(direction[1], direction[0])))
        off_axis = abs(abs(heading)-90)
        directions.append({"trial": seq, "heading_deg_from_world_x": heading,
                           "path": "straight" if off_axis <= 10 else "diagonal",
                           "video_start": start, "video_frames": count})
        world, pixel = {}, {}
        projected = {}
        common = np.isfinite(gt[:, :9]).all(axis=(1,2))
        for cam in CAMERAS:
            calib = camera(seq, cam)
            R, t, _, _ = calib
            projected[cam] = project(gt, calib)
            common &= visible(projected[cam][:, :9]).all(axis=1)
            for cond in CONDITIONS:
                root = PILOT / seq / cam
                source = root / f"{cond}.jsonl"
                pose_cam, pose_pix = load_pose(source, count, indices)
                world[cam, cond] = (pose_cam - t) @ R
                pixel[cam, cond] = pose_pix
                valid_pose = np.isfinite(pose_cam[:, :9]).all(axis=(1,2))
                common &= valid_pose
                coverage.append({"trial": seq, "camera": cam, "condition": cond,
                                 "video_frames": count, "pose_frames": int(valid_pose.sum())})
        if common.sum() < 10:
            raise ValueError(f"Insufficient matched observations in {seq}")
        common_lag = common & np.logical_and.reduce([np.isfinite(v[:, :9]).all(axis=(1,2))
                                                     for v in lag_gt.values()])
        for cam in CAMERAS:
            R, t, _, _ = camera(seq, cam)
            gt_cam = gt @ R.T + t
            for cond in CONDITIONS:
                pred = world[cam, cond]
                paired_pred = pred[common]
                paired_gt = gt[common]
                # The optional surface points are scored on their paired finite entries.
                values = scores(paired_pred[:, :9], paired_gt[:, :9])
                proxy_pred, proxy_gt = paired_pred[:, 9:], paired_gt[:, 9:]
                proxy_mask = np.isfinite(proxy_gt).all(axis=-1) & np.isfinite(proxy_pred).all(axis=-1)
                values["surface_proxy_error_mm"] = mean_distance(proxy_pred[proxy_mask], proxy_gt[proxy_mask]) if proxy_mask.any() else None
                depth = ((pred @ R.T + t) - gt_cam)[common, 0, 2]
                reprojection = mean_distance(pixel[cam,cond][common,MAIN], projected[cam][common,MAIN])
                clip_rows.append({"trial": seq, "camera": cam, "condition": cond,
                                  "matched_frames": int(common.sum()), **values,
                                  "pelvis_depth_bias_mm": float(depth.mean()),
                                  "vicon_projection_to_nova_2d_px": reprojection})
                totals[cond]["pred"].append(paired_pred[:, :9])
                totals[cond]["ref"].append(paired_gt[:, :9])
                for lag, shifted in lag_gt.items():
                    lag_rows.append({"trial": seq, "camera": cam, "condition": cond,
                                     "offset_video_frames": lag, "matched_frames": int(common_lag.sum()),
                                     "mpjpe_mm": mean_distance(pred[common_lag,MAIN], shifted[common_lag,MAIN])})
        for c1, c2 in combinations(CAMERAS, 2):
            for cond in CONDITIONS:
                a, b = (world[c, cond][common] for c in (c1,c2))
                pair_rows.append({"trial": seq, "camera_a": c1, "camera_b": c2, "condition": cond,
                                  "matched_frames": int(common.sum()),
                                  "world_mpjpe_mm": mean_distance(a[:, MAIN], b[:, MAIN]),
                                  "pelvis_mpjpe_mm": mean_distance(a[:, MAIN] - a[:, :1], b[:, MAIN] - b[:, :1])})
    result = {}
    for condition, arrays in totals.items():
        p, g = (np.concatenate(arrays[key]) for key in ("pred", "ref"))
        match = [row for row in clip_rows if row["condition"] == condition]
        pairs = [row for row in pair_rows if row["condition"] == condition]
        weights = [row["matched_frames"] for row in pairs]
        def weighted(rows, key):
            return float(np.average([r[key] for r in rows], weights=[r["matched_frames"] for r in rows]))
        result[condition] = {
            **scores(p, g),
            "pose_frames": sum(r["pose_frames"] for r in coverage if r["condition"] == condition),
            "video_frames": sum(r["video_frames"] for r in coverage if r["condition"] == condition),
            "matched_camera_frames": len(p),
            "unique_trial_frames": len(p)//4,
            "joint_comparisons": len(p)*8,
            "world_cross_view_mpjpe_mm": float(np.average([r["world_mpjpe_mm"] for r in pairs], weights=weights)),
            "pelvis_cross_view_mpjpe_mm": float(np.average([r["pelvis_mpjpe_mm"] for r in pairs], weights=weights)),
            "vicon_projection_to_nova_2d_px": weighted(match, "vicon_projection_to_nova_2d_px"),
            "lag_sensitivity_mm": {lag: weighted([r for r in lag_rows if r["condition"] == condition and r["offset_video_frames"] == lag], "mpjpe_mm")
                                   for lag in (-1, 0, 1)},
            "by_camera_mpjpe_mm": {cam: weighted([r for r in match if r["camera"] == cam], "mpjpe_mm") for cam in CAMERAS},
            "by_camera_pelvis_depth_bias_mm": {cam: weighted([r for r in match if r["camera"] == cam], "pelvis_depth_bias_mm") for cam in CAMERAS},
        }
        for i, item in enumerate(mapping[1:9], start=1):
            joints_rows.append({"condition": condition, "nova_index": item["nova"], "joint": item["name"],
                                "vicon": item["c3d"], "matched_camera_frames": len(p),
                                "mpjpe_mm": mean_distance(p[:,i], g[:,i]),
                                "pelvis_mpjpe_mm": mean_distance(p[:,i]-p[:,0], g[:,i]-g[:,0])})
    write_csv(REPORT/"gpjatk_per_view_v0_1.csv", clip_rows)
    write_csv(REPORT/"gpjatk_cross_view_v0_1.csv", pair_rows)
    write_csv(REPORT/"gpjatk_joints_v0_1.csv", joints_rows)
    write_csv(REPORT/"gpjatk_time_offset_v0_1.csv", lag_rows)
    write_csv(REPORT/"gpjatk_coverage_v0_1.csv", coverage)
    save_json(REPORT/"metrics_v0_1.json", {"conditions": result, "trials": directions})
    for condition,row in result.items():
        print(condition, row)


if __name__ == "__main__":
    main()
