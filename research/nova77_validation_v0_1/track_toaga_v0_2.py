"""Rebuild TOAGA participant box caches from source recordings with YOLO26s."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import cv2
import numpy as np

from extract_gpjatk_v0_2 import make_tracker
from paths_v0_1 import ROOT

FFMPEG = os.environ.get("CV_NOVA_FFMPEG", "ffmpeg")
WEIGHT = Path(os.environ.get("GAIT_YOLO_WEIGHTS", "yolo26s.pt"))
FPS = 30
GPU_FIELDS = ("timestamp,utilization.gpu,utilization.memory,memory.used,"
              "memory.total,power.draw,clocks.current.sm")
GPU_QUERY = ["nvidia-smi", "--query-gpu=" + GPU_FIELDS, "--format=csv,nounits"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def gpu_sample():
    line = subprocess.check_output(GPU_QUERY[:-1] + ["--format=csv,noheader,nounits"],
                                   text=True).strip()
    return next(csv.reader([line], skipinitialspace=True))

REPORT = ROOT / "frame_reports/TOAGA_c"
CACHE = ROOT / ".tools/toaga_c_v0_1/cfr"
DEST = ROOT / "frame/TOAGA_c"
SOURCE = ROOT / "datasets/TOAGA/extracted/Videos/Videos"
BOXES = REPORT / "tracked_boxes"
AUDIT = REPORT / "track_review"
SELECTION = Path(os.environ.get("GAIT_TOAGA_SELECTION", Path(__file__).with_name("toaga_tracks_v0_1.json")))
BATCH = 16
SIZE = (406, 720)


@contextmanager
def measure(phase):
    raw = REPORT / f"gpu_{phase}_v0_1.csv"
    baseline = int(gpu_sample()[3])
    start = time.monotonic()
    complete = False
    with raw.open("w") as stream:
        monitor = subprocess.Popen(GPU_QUERY + ["--loop-ms=100"], stdout=stream,
                                   stderr=subprocess.DEVNULL)
        try:
            yield
            complete = True
        finally:
            seconds = time.monotonic()-start
            monitor.terminate()
            monitor.wait(timeout=10)
            with raw.open() as rows:
                samples = [
                    tuple(map(float, row[1:6]))
                    for row in csv.reader(rows, skipinitialspace=True)
                    if len(row) >= 6 and row[1].strip().isdigit()
                ]
            values = np.asarray(samples)
            summary = {"completed": complete, "seconds": seconds, "samples": len(samples),
                       "baseline_vram_mib": baseline}
            if len(samples):
                summary.update({
                    "mean_gpu_busy_percent": float(values[:, 0].mean()),
                    "peak_gpu_busy_percent": int(values[:, 0].max()),
                    "peak_memory_activity_percent": int(values[:, 1].max()),
                    "peak_vram_mib": int(values[:, 2].max()),
                    "peak_vram_percent": float((values[:, 2]/values[:, 3]).max()*100),
                    "peak_power_w": float(values[:, 4].max()),
                })
            write(REPORT / f"gpu_{phase}_summary_v0_1.json", summary)
            print(phase, summary, flush=True)


def prepare_video(path):
    cfr = CACHE / path.name
    tmp = cfr.with_suffix(".tmp.mp4")
    subprocess.run([str(FFMPEG), "-nostdin", "-y", "-loglevel", "error", "-i", str(path),
                    "-vf", "fps=30,scale=406:720", "-an", "-c:v", "libx264",
                    "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(tmp)], check=True)
    cap = cv2.VideoCapture(str(tmp))
    width, height, frames = (int(cap.get(prop)) for prop in (
        cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not frames or (width, height) != SIZE or abs(fps-FPS) > .001:
        raise ValueError(f"bad CFR output {path.name}")
    tmp.replace(cfr)
    print(f"Prepared {path.stem} ({frames} frames)", flush=True)
    return path.stem, {"source": str(path.relative_to(ROOT)), "source_sha256": sha(path),
                       "cfr": str(cfr.relative_to(ROOT)), "cfr_sha256": sha(cfr),
                       "frames": frames, "fps": FPS, "width": width, "height": height}


def prepare():
    expected = {f"OAW{i:02d}-{angle}.mp4" for i in range(1, 15) for angle in ("top", "bottom")}
    paths = sorted(SOURCE.glob("*.mp4"))
    if {path.name for path in paths} != expected:
        raise ValueError("Unexpected TOAGA source inventory")
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        manifest = dict(workers.map(prepare_video, paths))
    write(REPORT / "input_manifest_v0_1.json", manifest)


def paths():
    return load(REPORT / "input_manifest_v0_1.json")


def read_boxes(stem, count):
    with (BOXES / f"{stem}.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if [row["frame_id"] for row in rows] != list(range(count)):
        raise ValueError(f"Invalid box timeline for {stem}")
    return rows


def audit(path, stem, rows):
    tracks = defaultdict(list)
    for row in rows:
        for track in row["tracks"]:
            tracks[track["id"]].append((row["frame_id"], track["box"]))
    samples = set(np.linspace(0, len(rows)-1, 12, dtype=int))
    details = {}
    for tid, sequence in sorted(tracks.items()):
        frames, boxes = zip(*sequence)
        xyxy = np.array(boxes)
        heights = xyxy[:, 3]-xyxy[:, 1]
        indices = (0, len(frames)//2, int(heights.argmax()), len(frames)-1)
        size_samples = [int(frames[i]) for i in indices]
        if len(sequence) >= 30:
            samples.update(size_samples)
        details[tid] = {"frames": len(frames), "samples": size_samples,
                        "median_xyxy": np.median(xyxy, axis=0).round(1).tolist(),
                        "height_p10_p90_max": np.percentile(heights, (10, 90, 100)).round(1).tolist()}
    write(AUDIT / f"{stem}_tracks.json", details)
    palette = [(90, 230, 40), (20, 195, 255), (255, 150, 60),
               (200, 110, 255), (255, 225, 80), (100, 75, 255)]
    cap = cv2.VideoCapture(str(path))
    tiles = []
    for index in sorted(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot render review for {stem} frame {index}")
        for t in rows[index]["tracks"]:
            x, y, r, b = map(round, t["box"])
            color = palette[t["id"] % len(palette)]
            cv2.rectangle(image, (x, y), (r, b), color, 2)
            cv2.putText(image, str(t["id"]), (x, max(47, y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .85, color, 2)
        cv2.putText(image, str(index), (9, 27), cv2.FONT_HERSHEY_SIMPLEX, .75,
                    (255, 255, 255), 2)
        tiles.append(cv2.resize(image, (132, 234)))
    cap.release()
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    for start in range(0, len(tiles), 24):
        page_tiles = tiles[start:start+24]
        page = np.vstack([np.hstack(page_tiles[i:i+8]) for i in range(0, len(page_tiles), 8)])
        if not cv2.imwrite(str(AUDIT / f"{stem}_{start//24+1:02d}.jpg"), page):
            raise OSError(f"Cannot save review of {stem}")


def detector_boxes():
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes

    weight = WEIGHT
    if not weight.is_file():
        raise FileNotFoundError(weight)
    _, config = make_tracker()
    options = {"imgsz": 960, "device": 0, "quantize": 16, "classes": [0],
               "conf": .10, "nms": False, "verbose": False}
    BOXES.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    with measure("yolo26s"):
        model = YOLO(str(weight))
        for stem, meta in paths().items():
            output = BOXES / f"{stem}.jsonl"
            if output.exists():
                continue
            tracker, config = make_tracker()
            cfr = ROOT / meta["cfr"]
            cap = cv2.VideoCapture(str(cfr))
            partial = output.with_suffix(".tmp")
            index = 0
            start = time.monotonic()
            with partial.open("w") as stream:
                while True:
                    images = []
                    for _ in range(BATCH):
                        ok, image = cap.read()
                        if not ok:
                            break
                        images.append(image)
                    if not images:
                        break
                    if len(images) == 1:
                        prediction = model.predict(images[0], **options)
                    else:
                        prediction = model.predict(images, **options)
                    if len(prediction) != len(images):
                        raise RuntimeError(f"Unexpected inference batch size for {stem}")
                    for image, result in zip(images, prediction):
                        raw = result.boxes.data.detach().cpu().numpy().astype(np.float32)
                        raw = raw[np.argsort(-raw[:, 4], kind="stable")]
                        track = tracker.update(Boxes(raw, image.shape[:2]), image)
                        rows = [{"id": int(t[4]), "box": t[:4].tolist(), "confidence": float(t[5])}
                                for t in track]
                        stream.write(json.dumps({"frame_id": index, "raw": raw[:, :5].tolist(),
                                                 "tracks": rows}, separators=(",", ":"),
                                                allow_nan=False) + "\n")
                        index += 1
            cap.release()
            if index != meta["frames"] or not model.predictor.model.end2end:
                raise RuntimeError(f"Incorrect count or inference mode for {stem}")
            partial.replace(output)
            print(f"Detected {stem} ({index} frames, {time.monotonic()-start:.1f}s)", flush=True)
        write(REPORT / "detection_settings_v0_1.json",
              {"version": ultralytics.__version__, "checkpoint_sha256": sha(weight),
               "options": options, "batch_size": BATCH, "tracker": config})


def review():
    for stem, meta in paths().items():
        audit(ROOT/meta["cfr"], stem, read_boxes(stem, meta["frames"]))
        print(f"Review generated {stem}", flush=True)


def video_boxes(stem, count, rules):
    tracklist = read_boxes(stem, count)
    by_id = defaultdict(list)
    for priority, rule in enumerate(rules):
        tid, first, stop = rule
        if not 0 <= first < stop <= count:
            raise ValueError(f"Invalid selection {stem}: {rule}")
        by_id[tid].append((priority, first, stop))
    selected = {}
    contributors = defaultdict(int)
    seen = set()
    width, height = SIZE
    for row in tracklist:
        index = row["frame_id"]
        matches = [(priority, track) for track in row["tracks"]
                   for priority, first, stop in by_id.get(track["id"], ()) if first <= index < stop]
        if matches:
            seen.update(track["id"] for _, track in matches)
            _, best = min(matches, key=lambda entry: entry[0])
            x, y, right, bottom = map(round, best["box"])
            x, y = max(0, x), max(0, y)
            right, bottom = min(width, right), min(height, bottom)
            if right > x and bottom > y:
                selected[index] = [x, y, right-x, bottom-y]
                contributors[best["id"]] += 1
    if not selected or seen != set(by_id):
        raise ValueError(f"Unmatched reviewed tracks for {stem}: {set(by_id)-seen}")
    return selected, dict(contributors)


def stop_at_signal(signum, frame):
    raise SystemExit(128+signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "detect", "review"))
    cv2.setNumThreads(1)
    signal.signal(signal.SIGTERM, stop_at_signal)
    REPORT.mkdir(parents=True, exist_ok=True)
    command = {"prepare": prepare, "detect": detector_boxes, "review": review}
    command[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
