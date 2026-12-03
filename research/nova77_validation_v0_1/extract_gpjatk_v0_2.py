"""Create GPJATK pilot and holdout pose exports from the original RGB and a local NIM."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from paths_v0_1 import HOLDOUT, HOLDOUT_POSES, PILOT
from mocap_reference_v0_2 import CAMERAS, SEQUENCES, camera, read_json, save_json, trial, video

MAX_GAP = 15
JOINT_DIMS = {"keypoints_2d": 2, "keypoints_3d": 3, "keypoints_confidence": None,
              "joint_rotations": 4, "rest_pose": 3}


def make_tracker():
    import yaml
    import ultralytics
    from ultralytics.trackers.bot_sort import BOTSORT
    source = Path(ultralytics.__file__).parent / "cfg/trackers/botsort.yaml"
    cfg = yaml.safe_load(source.read_text())
    cfg.update(with_reid=False,gmc_method="none",track_buffer=60,track_high_thresh=.25,
               track_low_thresh=.10,new_track_thresh=.25)
    return BOTSORT(SimpleNamespace(**cfg)),cfg


def bouts(frames):
    groups = []
    for frame in frames:
        if not groups or frame - groups[-1][-1] - 1 > MAX_GAP:
            groups.append([])
        groups[-1].append(frame)
    return groups


def validate_pose(pose, box, location):
    if pose["tracking_id"] != 1 or pose["bbox"] != box:
        raise ValueError(f"Unexpected participant or output box at {location}")
    for field, dims in JOINT_DIMS.items():
        array = pose[field]
        if len(array) != 77:
            raise ValueError(f"Expected 77 {field} entries at {location}")
        if dims is None:
            valid = all(math.isfinite(v) for v in array)
        else:
            valid = all(len(v) == dims and all(math.isfinite(coord) for coord in v) for v in array)
        if not valid:
            raise ValueError(f"Invalid {field} at {location}")
    for field, dims in (("translation", 3), ("rotation", 4)):
        vector = pose["root_pose"][field]
        if len(vector) != dims or not all(math.isfinite(v) for v in vector):
            raise ValueError(f"Invalid root pose {field} at {location}")


def transcode(source, target, start, stop, ffmpeg):
    subprocess.run([
        str(ffmpeg), "-y", "-nostdin", "-loglevel", "error", "-i", str(source),
        "-vf", f"trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS",
        "-an", "-threads", "2", "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
        "-movflags", "+faststart", str(target),
    ], check=True)


def infer_bout(work, source, group, original, focal, args):
    start, stop = group[0], group[-1]+1
    video_path, annotation, result = (work / name for name in ("clip.mp4", "track.txt", "result.json"))
    if stop-start < 8:
        raise ValueError(f"Tracked bout too short for NIM: {source} {start}:{stop}")
    transcode(source, video_path, start, stop, args.ffmpeg)
    values = np.asarray([original[i] for i in group])
    indices = np.arange(start, stop)
    boxes = np.rint(np.column_stack([np.interp(indices, group, col) for col in values.T])).astype(int)
    annotation.write_text("1\n" + "".join(f"{i} 1 {' '.join(map(str, box))}\n"
                                              for i, box in enumerate(boxes)))
    result.unlink(missing_ok=True)
    run = subprocess.run([
        str(args.client_python), "scripts/body_pose.py", "--target", "127.0.0.1:8001",
        "--video-input", str(video_path), "--bbox-input", str(annotation), "--output", str(result),
        "--timeout", "240", "--focal-length", str(focal),
    ], cwd=args.client, capture_output=True, text=True, timeout=260)
    if run.returncode:
        raise RuntimeError(run.stdout[-800:] + run.stderr[-1600:])
    with result.open() as stream:
        rows = [json.loads(line) for line in stream]
    if [r["frame_id"] for r in rows] != list(range(stop-start)):
        raise ValueError(f"NIM timeline mismatch for {source}")
    selected = {}
    for i in group:
        poses = rows[i-start]["detections"]
        if len(poses) > 1:
            raise ValueError(f"Multiple NIM bodies for {source}/{i}")
        if poses:
            validate_pose(poses[0], original[i], f"{source.name}/{i}")
            selected[i] = poses[0]
    return selected


def track(args, cases):
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    model=YOLO(str(args.weights))
    for seq, cameras, data in cases:
        for cam in cameras:
            folder=data/seq/cam
            folder.mkdir(parents=True,exist_ok=True)
            target=folder/"boxes.json"
            if target.is_file():
                continue
            cap=cv2.VideoCapture(str(video(seq,cam)))
            tracker,_=make_tracker()
            tracks={}
            idx=0
            try:
                if (cap.get(cv2.CAP_PROP_FPS),cap.get(3),cap.get(4)) != (25.,960.,540.):
                    raise ValueError(f"Unexpected frame rate or image dimensions: {seq}/{cam}")
                while True:
                    images=[]
                    for _ in range(16):
                        ok,img=cap.read()
                        if not ok:
                            break
                        images.append(img)
                    if not images:
                        break
                    for img,p in zip(images,model.predict(images,imgsz=960,device=0,quantize=16,classes=[0],
                            conf=.10,nms=False,verbose=False),strict=True):
                        boxes=p.boxes.data.detach().cpu().numpy().astype(np.float32)
                        order=np.argsort(-boxes[:,4],kind="stable")
                        for tr in tracker.update(Boxes(boxes[order],img.shape[:2]),img):
                            x,y,r,b=map(round,tr[:4])
                            x,y,r,b=max(0,x),max(0,y),min(960,r),min(540,b)
                            if r>x and b>y:
                                tracks.setdefault(int(tr[4]),{})[idx]=[x,y,r-x,b-y]
                        idx+=1
            finally:
                cap.release()
            if idx != trial(seq)[1] or not tracks:
                raise ValueError(f"Timeline or tracker failure for {seq}/{cam}")
            selected=max(tracks,key=lambda tid:len(tracks[tid]))
            save_json(target,{"frames":idx,"id":selected,"boxes":tracks[selected]})
            print(f"tracked {seq}/{cam} {len(tracks[selected])}/{idx}",flush=True)
def infer(args, cases):
    with tempfile.TemporaryDirectory(prefix="gpjatk-nova77-") as tmp:
        for seq, cameras, data in cases:
            for cam in cameras:
                folder = data / seq / cam
                item = read_json(folder / "boxes.json")
                boxes = {int(k): value for k, value in item["boxes"].items()}
                _, _, intr, geo = camera(seq, cam)
                modes = {"calibrated": intr["focal"] / geo["dpy"]}
                if seq in SEQUENCES:
                    modes["default"] = 0.0
                for mode, focal in modes.items():
                    target = folder / f"{mode}.jsonl"
                    if target.exists():
                        continue
                    poses = {}
                    for group in bouts(sorted(boxes)):
                        poses.update(infer_bout(Path(tmp), video(seq, cam), group, boxes, focal, args))
                    partial = target.with_suffix(".tmp")
                    with partial.open("w") as out:
                        for i in range(item["frames"]):
                            row = dict(frame_id=i, time_ms=i*40, detections=[poses[i]] if i in poses else [])
                            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out)
                    partial.replace(target)
                    print(f"{seq}/{cam} {mode}: {len(poses)}/{item['frames']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["track", "infer"])
    parser.add_argument("--trial", choices=SEQUENCES + HOLDOUT)
    parser.add_argument("--camera", choices=CAMERAS)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--client-python", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    cameras = (args.camera,) if args.camera else CAMERAS
    cases = [(seq, cameras, PILOT if seq in SEQUENCES else HOLDOUT_POSES)
             for seq in SEQUENCES + HOLDOUT if args.trial in (None, seq)]
    cv2.setNumThreads(1)
    if args.stage == "track":
        if not args.weights or not args.weights.is_file():
            parser.error("--weights must point to yolo26s.pt")
        track(args, cases)
    else:
        if not args.client or not (args.client / "scripts/body_pose.py").is_file():
            parser.error("--client must point to the NVIDIA body-pose client checkout")
        args.client = args.client.resolve()
        # Preserve the virtual environment even when its interpreter is a symlink.
        args.client_python = (args.client_python or args.client / ".venv/bin/python").expanduser().absolute()
        infer(args, cases)


if __name__ == "__main__":
    main()
