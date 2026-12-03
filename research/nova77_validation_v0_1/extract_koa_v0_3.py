"""Batch local Nova-77 inference. MediaPipe supplies boxes only."""
import numpy as np
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import cv2
import mediapipe as mp

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from paths_v0_1 import ROOT

CLIENT = Path(os.environ.get("GAIT_NIM_CLIENT", ROOT / "nim-clients/body-pose")).resolve()
LANDMARKER = Path(os.environ.get("GAIT_LANDMARKER", ROOT / "mediapipe/pose_landmarker_full.task"))
CLIENT_PYTHON = Path(os.environ.get("GAIT_CLIENT_PYTHON", CLIENT / ".venv/bin/python")).expanduser().absolute()
FFMPEG = os.environ.get("CV_NOVA_FFMPEG", "ffmpeg")
SETS = ["KOA-PD-NM"]
JOINT_FIELDS = ("keypoints_2d", "keypoints_3d", "keypoints_confidence",
                "joint_rotations", "rest_pose")


def pose_box(pose, width, height):
    points = np.array([(p.x * width, p.y * height) for p in pose
                       if p.visibility >= 0.5 and p.presence >= 0.5])
    if len(points) < 6:
        return None
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = np.maximum((hi - lo) * 0.15, 12)
    lo = np.maximum(0, np.minimum([width, height], np.floor(lo - pad))).astype(int)
    hi = np.maximum(0, np.minimum([width, height], np.ceil(hi + pad))).astype(int)
    if np.any(hi - lo < 16):
        return None
    return np.r_[lo, hi]


def distance(previous, current):
    center_delta = (previous[:2] + previous[2:] - current[:2] - current[2:]) / 2
    scale = max(np.linalg.norm(previous[2:] - previous[:2]), 1)
    return np.linalg.norm(center_delta) / scale


def list_videos():
    records = []
    for dataset in SETS:
        base = ROOT / "datasets" / dataset / "extracted"
        for path in sorted(base.rglob("*")):
            if path.suffix.lower() not in {".avi", ".mov", ".mp4"} or not path.is_file():
                continue
            relative = path.relative_to(base)
            label = {"dataset": dataset, "source": str(relative),
                     "output": str(Path(dataset) / relative.with_suffix(".jsonl"))}
            match = re.match(r"^(\d+)_(KOA|PD|NM)_(\d+)(?:_([A-Z]+))?$", path.stem, re.I)
            if match:
                subject, group, sequence, severity = match.groups()
                group = group.upper()
                label.update(subject_id=f"{subject}_{group}", group=group,
                             condition={"KOA":"knee osteoarthritis", "PD":"Parkinson disease",
                                        "NM":"healthy control"}[group],
                             sequence=sequence, severity=severity or "",
                             direction={"01":"left to right", "02":"right to left"}.get(sequence, ""))
            records.append((label, path))
    if not all(any(label["dataset"] == ds for label, _ in records) for ds in SETS):
        raise RuntimeError("No KOA-PD-NM videos in datasets/KOA-PD-NM/extracted")
    return records


def prepare(path, work):
    video = work / "input.mp4"
    subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2",
                    "-i", str(path), "-vf", r"fps=30,scale=-2:trunc(min(ih\,720)/2)*2",
                    "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], check=True)
    cap = cv2.VideoCapture(str(video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open converted video")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=2)
    rows = []
    previous = None
    frame_id = 0
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                round(frame_id * 1000 / 30))
                boxes = [b for pose in result.pose_landmarks if (b := pose_box(pose, width, height)) is not None]
                if boxes:
                    if previous is None or frame_id - previous[0] > 15:
                        box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    else:
                        box = min(boxes, key=lambda b: distance(previous[1], b))
                    previous = frame_id, box
                    x, y, x2, y2 = map(int, box)
                    rows.append((frame_id, 1, x, y, x2-x, y2-y))
                frame_id += 1
    finally:
        cap.release()
    if not frame_id:
        raise RuntimeError("Zero decoded frames")
    bbox = work / "boxes.txt"
    bbox.write_text("1\n" + "".join(" ".join(map(str, row)) + "\n" for row in rows))
    return video, bbox, frame_id, {row[0] for row in rows}, width, height


def run_one(item):
    label, path = item
    target = ROOT / "frame" / label["output"]
    if target.exists():
        return {"status":"existing", **label}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nova77-") as name:
        work = Path(name)
        video, bbox, count, expected, width, height = prepare(path, work)
        raw = work / "poses.json"
        if expected:
            result = subprocess.run([str(CLIENT_PYTHON), "scripts/body_pose.py",
                                     "--target", "127.0.0.1:8001", "--timeout", "300",
                                     "--video-input", str(video), "--bbox-input", str(bbox),
                                     "--output", str(raw)], cwd=CLIENT, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError((result.stderr + result.stdout)[-2200:])
            with raw.open() as source:
                frames = {row["frame_id"]: row["detections"] for line in source if (row := json.loads(line))}
            if set(frames) != set(range(count)) or {i for i, poses in frames.items() if poses} != expected:
                raise RuntimeError("NIM frame or pose coverage mismatch")
        else:
            frames = {}
        for poses in frames.values():
            for pose in poses:
                if any(len(pose[field]) != 77 for field in JOINT_FIELDS):
                    raise RuntimeError("Unexpected Nova-77 joint count")
                if not all(math.isfinite(c) for joint in pose["keypoints_3d"] for c in joint):
                    raise RuntimeError("Non-finite Nova-77 3D coordinate")
                pose.pop("bbox", None)
        partial = target.with_suffix(".tmp")
        try:
            with partial.open("w") as output:
                for i in range(count):
                    output.write(json.dumps({"frame_id":i, "time_ms":round(i*1000/30),
                                             "detections":frames.get(i, [])},
                                            separators=(",", ":"), allow_nan=False) + "\n")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return {"status":"ok" if expected else "no_boxes", "frames":count, "pose_frames":len(expected),
            "width":width, "height":height, "fps":30, **label}


def update_metadata(path, records):
    fields = ["dataset","source","output","subject_id","group","condition","sequence","severity",
              "direction","session","session_meaning","trial"]
    inventory = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = list(dict.fromkeys([*(reader.fieldnames or []), *fields]))
            for row in reader:
                inventory[row["output"]] = row
    for label, _ in records:
        key = label["output"]
        inventory[key] = {**inventory.get(key, {}), **label}
    partial = path.with_suffix(".csv.tmp")
    with partial.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(inventory.values())
    partial.replace(path)


def main(report):
    cv2.setNumThreads(1)
    records = list_videos()
    update_metadata(report / "video_metadata_v0_1.csv", records)
    print(f"Inventory: {len(records)} videos", flush=True)
    failures = 0
    with (report / "batch_status_v0_1.jsonl").open("a") as output:
        for item in records:
            try:
                status = run_one(item)
            except Exception as exc:
                failures += 1
                status = {"status":"failed", **item[0], "error":str(exc)}
            output.write(json.dumps(status) + "\n")
            output.flush()
            print(status["status"], status["dataset"], status["source"], status.get("pose_frames", ""),
                  flush=True)

    if failures:
        raise SystemExit(f"{failures} videos failed; see batch_status_v0_1.jsonl")


if __name__ == "__main__":
    report = ROOT / "frame_reports"
    report.mkdir(parents=True, exist_ok=True)
    with (report / "koa_extraction.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(report)
